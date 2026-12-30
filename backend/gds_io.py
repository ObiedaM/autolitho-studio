"""Custom User Data Importer — Binary GDSII (.gds), Mask Images (.png/.jpg/.bmp), and Canvas Rects.

Automatically parses uploaded chip layouts or bitmap masks, normalizes them into
wafer-scale nanometers, detects outer corners, inner concave corners, line-end tips,
and SRAF slots so EVERY optimizer (Agentic OPC, Mirjalili GWO, Gradient ILT, and
Synopsys S-Litho) works natively on custom user data.
"""

from __future__ import annotations

import io
import math
import re
import struct
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .layouts.library import LayoutSpec, RectFeature, rasterize_rects, rects_from_binary_mask


def _decode_gds_real8(buf: bytes) -> float:
    """Decode 8-byte GDSII excess-64 base-16 floating point into IEEE float."""
    if len(buf) != 8 or buf == b"\x00" * 8:
        return 0.0
    sign = -1.0 if (buf[0] & 0x80) else 1.0
    exp = (buf[0] & 0x7F) - 64
    mant = int.from_bytes(buf[1:8], "big") / float(1 << 56)
    return sign * mant * (16.0 ** exp)


def _trace_orthogonal_boundary_loops(bw_bool: np.ndarray) -> List[List[Tuple[int, int]]]:
    """Trace all directed unit boundary loops around foreground pixels (chrome on right, clear on left)."""
    h, w = bw_bool.shape
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    ys, xs = np.where(bw_bool)
    for r, c in zip(ys.tolist(), xs.tolist()):
        if r == 0 or not bw_bool[r - 1, c]:
            adj.setdefault((r, c), []).append((r, c + 1))          # top edge: right (+X)
        if c == w - 1 or not bw_bool[r, c + 1]:
            adj.setdefault((r, c + 1), []).append((r + 1, c + 1))  # right edge: down (-Y)
        if r == h - 1 or not bw_bool[r + 1, c]:
            adj.setdefault((r + 1, c + 1), []).append((r + 1, c))  # bottom edge: left (-X)
        if c == 0 or not bw_bool[r, c - 1]:
            adj.setdefault((r + 1, c), []).append((r, c))          # left edge: up (+Y)

    loops: List[List[Tuple[int, int]]] = []
    used = set()
    for start, nbrs in adj.items():
        for nxt0 in nbrs:
            if (start, nxt0) in used:
                continue
            pts: List[Tuple[int, int]] = [start]
            prev, curr = start, nxt0
            used.add((prev, curr))
            while curr != start:
                pts.append(curr)
                cands = [n for n in adj[curr] if (curr, n) not in used]
                if not cands:
                    break
                if len(cands) == 1:
                    nxt = cands[0]
                else:
                    # At 2-way checkerboard saddle vertex, take the right turn (keeps 4-connected islands disjoint)
                    dx1 = curr[1] - prev[1]
                    dy1 = -(curr[0] - prev[0])
                    nxt = cands[0]
                    for cand in cands:
                        dx2 = cand[1] - curr[1]
                        dy2 = -(cand[0] - curr[0])
                        if dx1 * dy2 - dy1 * dx2 < 0:
                            nxt = cand
                            break
                used.add((curr, nxt))
                prev, curr = curr, nxt
            if len(pts) >= 4:
                loops.append(pts)
    return loops


def _heal_1px_chamfers(
    verts: List[Tuple[int, int]],
) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], Tuple[int, int]]]:
    """Collapse isolated 1-pixel corner chamfers (e.g. bilinear PNG resize bevels) back to crisp 90-deg corners.

    Returns (healed_vertices, chamfer_anchor_map) where chamfer_anchor_map maps each extrapolated
    90-deg corner vertex to its actual chrome-touching inner-bevel vertex so serifs on legacy
    chamfered masks remain 100% attached to parent chrome under MRC parent-attachment checks.
    """
    def _udir(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        dr, dc = b[0] - a[0], b[1] - a[1]
        length = abs(dr) + abs(dc)
        return (dr // length, dc // length) if length > 0 else (0, 0)

    v = list(verts)
    chamfer_anchor: Dict[Tuple[int, int], Tuple[int, int]] = {}
    changed = True
    while changed and len(v) >= 6:
        changed = False
        m = len(v)
        for i in range(m):
            p_prev = v[(i - 1) % m]
            p0 = v[i]
            p1 = v[(i + 1) % m]
            p2 = v[(i + 2) % m]
            p_next = v[(i + 3) % m]
            l0 = abs(p0[0] - p_prev[0]) + abs(p0[1] - p_prev[1])
            l1 = abs(p1[0] - p0[0]) + abs(p1[1] - p0[1])
            l2 = abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])
            l3 = abs(p_next[0] - p2[0]) + abs(p_next[1] - p2[1])
            if l1 == 1 and l2 == 1 and l0 >= 2 and l3 >= 2 and (l0 + l3) >= 5:
                if _udir(p_prev, p0) == _udir(p1, p2) and _udir(p0, p1) == _udir(p2, p_next):
                    p_ext = (p0[0] + (p2[0] - p1[0]), p0[1] + (p2[1] - p1[1]))
                    chamfer_anchor[p_ext] = p1
                    skip = {i, (i + 1) % m, (i + 2) % m}
                    merged: List[Tuple[int, int]] = []
                    for k in range(m):
                        if k == i:
                            merged.append(p_ext)
                        elif k not in skip:
                            merged.append(v[k])
                    v_clean: List[Tuple[int, int]] = []
                    nm = len(merged)
                    for k in range(nm):
                        a, b, c = merged[(k - 1) % nm], merged[k], merged[(k + 1) % nm]
                        if b != a and _udir(a, b) != _udir(b, c):
                            v_clean.append(b)
                    v = v_clean
                    changed = True
                    break
    return v, chamfer_anchor


def detect_opc_anchors(
    target_bin: np.ndarray,
    window_nm: float,
    max_corners: int = 64,
    max_line_ends: int = 32,
) -> Tuple[
    List[Tuple[float, float, int, int]],
    List[Tuple[float, float, int, int]],
    List[Tuple[float, float, str, float]],
    List[Tuple[float, float, float, float]],
]:
    """Automatically detect outer corners, inner concave corners, line-end caps, and SRAF slots from any 2D binary target.

    Uses exact orthogonal boundary-contour extraction (with 1px chamfer healing) on Manhattan shapes so thin
    50-75 nm 193i bars and dense ICCAD-2013 Metal-1 clips keep 100% of their convex/concave corners and
    exposed N/S/E/W hammerhead line-ends, while falling back cleanly to local fill+Sobel corner detection
    on diagonal (45-deg) or curvilinear shapes.
    """
    h, w = target_bin.shape
    bw_bool = (target_bin >= 0.5)
    if not np.any(bw_bool) or np.all(bw_bool):
        return [], [], [], []

    bw = bw_bool.astype(np.float32)
    px_x = float(window_nm) / float(w)
    px_y = float(window_nm) / float(h)
    px_min = min(px_x, px_y)
    half = float(window_nm) / 2.0
    max_inner = max(48, max_corners) if max_corners > 64 else min(48, max(24, max_corners))

    loops = _trace_orthogonal_boundary_loops(bw_bool)
    manh_outer_cands: List[Tuple[float, float, float, float, int, int]] = []
    manh_inner_cands: List[Tuple[float, float, float, float, int, int]] = []
    line_end_cands: List[Tuple[float, float, float, float, str]] = []
    non_manh_loops: List[List[Tuple[int, int]]] = []

    dir_map = {(0, 1): "N", (0, -1): "S", (1, 0): "E", (-1, 0): "W"}

    for pts in loops:
        n_pts = len(pts)
        verts_raw: List[Tuple[int, int]] = []
        for i in range(n_pts):
            p0, p1, p2 = pts[(i - 1) % n_pts], pts[i], pts[(i + 1) % n_pts]
            if (p1[0] - p0[0], p1[1] - p0[1]) != (p2[0] - p1[0], p2[1] - p1[1]):
                verts_raw.append(p1)
        if len(verts_raw) < 4:
            continue

        verts, chamfer_anchor = _heal_1px_chamfers(verts_raw)
        m = len(verts)
        if m < 4:
            continue

        edges: List[Tuple[Tuple[int, int], Tuple[int, int], int, int, int]] = []
        tot_perim = 0
        ge2_perim = 0
        for i in range(m):
            a, b = verts[i], verts[(i + 1) % m]
            dr, dc = b[0] - a[0], b[1] - a[1]
            seg_len = abs(dr) + abs(dc)
            if seg_len <= 0:
                continue
            tot_perim += seg_len
            if seg_len >= 2:
                ge2_perim += seg_len
            edges.append((a, b, dc // seg_len, -dr // seg_len, seg_len))

        if len(edges) < 4 or tot_perim < 6:
            continue

        # Classify loop: >= 85% perimeter in axis-aligned segments >= 2px -> exact Manhattan geometry;
        # otherwise (45-deg diagonals, circles, stars, bowties) -> raster fill+Sobel fallback.
        if (ge2_perim / float(tot_perim)) < 0.85:
            non_manh_loops.append(pts)
            continue

        m = len(edges)
        lcx = -half + (sum(e[0][1] for e in edges) / float(m)) * px_x
        lcy = half - (sum(e[0][0] for e in edges) / float(m)) * px_y
        loop_r2 = lcx * lcx + lcy * lcy

        # Cross product of consecutive math-coord edge vectors (chrome is on the right):
        #   cross < 0 -> right turn -> OUTER (convex) corner
        #   cross > 0 -> left turn  -> INNER (concave) corner
        turns = [
            edges[(i - 1) % m][2] * edges[i][3] - edges[(i - 1) % m][3] * edges[i][2]
            for i in range(m)
        ]

        for i in range(m):
            cross = turns[i]
            if cross == 0:
                continue
            _, _, dx1, dy1, l_prev = edges[(i - 1) % m]
            vtx, _, dx2, dy2, l_curr = edges[i]
            # Ignore isolated 1px R-L aliasing jog on a wall, while keeping 1px thin bar ends (R-R)
            if l_curr == 1 and turns[i] != turns[(i + 1) % m]:
                continue
            if l_prev == 1 and turns[i] != turns[(i - 1) % m]:
                continue
            # Left normal of edge (dx, dy) is (-dy, dx), pointing strictly from chrome into clear space.
            # Summing adjacent left normals gives exact outward (sx, sy) for outer corners and exact
            # open-quadrant (sx, sy) for inner corners (matching opc_recipe.py serifs & mousebites!).
            sx = int((-dy1) + (-dy2))
            sy = int(dx1 + dx2)
            if sx == 0 or sy == 0:
                continue
            vr, vc = chamfer_anchor.get(vtx, vtx)
            x_nm = round(float(-half + vc * px_x), 1)
            y_nm = round(float(half - vr * px_y), 1)
            pt_r2 = x_nm * x_nm + y_nm * y_nm
            if cross < 0:
                manh_outer_cands.append((loop_r2, pt_r2, y_nm, x_nm, sx, sy))
            else:
                manh_inner_cands.append((loop_r2, pt_r2, y_nm, x_nm, sx, sy))

        # Exposed rectangular line-ends: boundary edges bracketed by two consecutive OUTER corners
        # (guaranteed to face clear space and never an interior seam between touching rectangles).
        for i in range(m):
            if turns[i] < 0 and turns[(i + 1) % m] < 0:
                a, b, dx, dy, seg_len = edges[i]
                # Skip artificial wire truncations flush with the metrology clip frame border
                if (
                    (a[0] == 0 and b[0] == 0)
                    or (a[0] == h and b[0] == h)
                    or (a[1] == 0 and b[1] == 0)
                    or (a[1] == w and b[1] == w)
                ):
                    continue
                l_prev = edges[(i - 1) % m][4]
                l_next = edges[(i + 1) % m][4]
                dstr = dir_map.get((-dy, dx))
                if dstr is None:
                    continue
                if dstr in ("N", "S"):
                    span_nm = seg_len * px_x
                    leg_prev_nm = l_prev * px_y
                    leg_next_nm = l_next * px_y
                else:
                    span_nm = seg_len * px_y
                    leg_prev_nm = l_prev * px_x
                    leg_next_nm = l_next * px_x
                leg_min_nm = min(leg_prev_nm, leg_next_nm)
                leg_avg_nm = 0.5 * (leg_prev_nm + leg_next_nm)
                if span_nm < 10.0 or leg_min_nm <= 1e-6:
                    continue
                # Reject square / near-square contact vias (0.85 <= W/H <= 1.15) and long side walls
                if span_nm >= 0.85 * leg_min_nm:
                    continue
                # Require genuine narrow end-cap (<= 220 nm or aspect <= 0.52 of average segment length)
                if not (span_nm <= 220.0 or span_nm <= 0.52 * leg_avg_nm):
                    continue
                ex = round(float(-half + 0.5 * (a[1] + b[1]) * px_x), 1)
                ey = round(float(half - 0.5 * (a[0] + b[0]) * px_y), 1)
                span_r = round(float(span_nm), 1)
                line_end_cands.append((span_r, ex * ex + ey * ey, ey, ex, dstr))

    def _dedup_manhattan(
        cands: List[Tuple[float, float, float, float, int, int]],
        limit: int,
        md_nm: float,
    ) -> List[Tuple[float, float, int, int]]:
        # Sort by loop proximity to center first so capping keeps complete bars symmetrically
        cands.sort(key=lambda t: (round(t[0], 1), round(t[1], 1), -t[2], t[3]))
        out: List[Tuple[float, float, int, int]] = []
        md2 = md_nm * md_nm
        for _, _, y_nm, x_nm, sx, sy in cands:
            if len(out) >= limit:
                break
            if any((ex - x_nm) ** 2 + (ey - y_nm) ** 2 < md2 for ex, ey, _, _ in out):
                continue
            out.append((float(x_nm), float(y_nm), int(sx), int(sy)))
        return out

    # Tiny 0.75px dedup prevents saddle duplicates while preserving all 4 corners on thin 50-75nm (2-6px) bars
    outer_corners = _dedup_manhattan(manh_outer_cands, max_corners, 0.75 * px_min)
    inner_corners = _dedup_manhattan(manh_inner_cands, max_inner, 0.75 * px_min)

    # Clean raster fallback ONLY for non-Manhattan loops (45-deg diagonals, stars, curvilinear shapes)
    if non_manh_loops:
        nm_mask = np.zeros((h, w), dtype=bool)
        for pts in non_manh_loops:
            for vr, vc in pts:
                nm_mask[max(0, vr - 2) : min(h, vr + 2), max(0, vc - 2) : min(w, vc + 2)] = True
        # 4-connected erosion marks true boundary pixels without flagging interior diagonal staircase pixels on circles
        cross3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        eroded = ndimage.binary_erosion(bw_bool, structure=cross3)
        edge = bw_bool & (~eroded) & nm_mask
        fill7 = ndimage.uniform_filter(bw, size=7)
        gx = ndimage.sobel(bw, axis=1)
        gy = ndimage.sobel(bw, axis=0)
        min_dist_raster_nm = max(2.0, min(3.5, w * 0.025)) * px_min
        md2_r = min_dist_raster_nm * min_dist_raster_nm

        edge_pts = np.argwhere(edge)
        convex_pts = [(float(fill7[r, c]), int(r), int(c)) for r, c in edge_pts if fill7[r, c] <= 0.43]
        convex_pts.sort(key=lambda t: t[0])
        for _, r, c in convex_pts:
            if len(outer_corners) >= max_corners:
                break
            x_nm = round(float(-half + (c + 0.5) * px_x), 1)
            y_nm = round(float(half - (r + 0.5) * px_y), 1)
            if any((ex - x_nm) ** 2 + (ey - y_nm) ** 2 < md2_r for ex, ey, _, _ in outer_corners):
                continue
            sx = -1 if gx[r, c] > 0 else 1
            sy = 1 if gy[r, c] > 0 else -1
            outer_corners.append((float(x_nm), float(y_nm), int(sx), int(sy)))

        concave_pts = [(float(fill7[r, c]), int(r), int(c)) for r, c in edge_pts if fill7[r, c] >= 0.70]
        concave_pts.sort(key=lambda t: -t[0])
        for _, r, c in concave_pts:
            if len(inner_corners) >= max_inner:
                break
            x_nm = round(float(-half + (c + 0.5) * px_x), 1)
            y_nm = round(float(half - (r + 0.5) * px_y), 1)
            if any((ex - x_nm) ** 2 + (ey - y_nm) ** 2 < md2_r for ex, ey, _, _ in inner_corners):
                continue
            sx = -1 if gx[r, c] > 0 else 1
            sy = 1 if gy[r, c] > 0 else -1
            inner_corners.append((float(x_nm), float(y_nm), int(sx), int(sy)))

    # Deduplicate and cap line-ends (prioritize narrowest / most pullback-prone tips symmetrically)
    line_end_cands.sort(key=lambda t: (t[0], round(t[1], 1), -t[2], t[3]))
    line_ends: List[Tuple[float, float, str, float]] = []
    le_md2 = (1.5 * px_min) ** 2
    for span_r, _, ey, ex, dstr in line_end_cands:
        if len(line_ends) >= max_line_ends:
            break
        if any(d == dstr and (lx - ex) ** 2 + (ly - ey) ** 2 < le_md2 for lx, ly, d, _ in line_ends):
            continue
        line_ends.append((float(ex), float(ey), str(dstr), float(span_r)))

    # Auto-propose symmetric perimeter SRAF slots outside the pattern bounding box
    ys_nz, xs_nz = np.where(bw_bool)
    sraf_slots: List[Tuple[float, float, float, float]] = []
    if len(xs_nz) > 0:
        x0 = -half + float(xs_nz.min()) * px_x
        x1 = -half + float(xs_nz.max() + 1) * px_x
        y1 = half - float(ys_nz.min()) * px_y
        y0 = half - float(ys_nz.max() + 1) * px_y
        span_y = max(200.0, (y1 - y0) * 0.85)
        span_x = max(200.0, (x1 - x0) * 0.85)
        pad = min(340.0, float(window_nm) * 0.11)
        if x0 - pad > -half + 100.0:
            sraf_slots.append((round(float(x0 - pad), 1), round(float((y0 + y1) / 2.0), 1), 120.0, round(float(span_y), 1)))
        if x1 + pad < half - 100.0:
            sraf_slots.append((round(float(x1 + pad), 1), round(float((y0 + y1) / 2.0), 1), 120.0, round(float(span_y), 1)))
        if y1 + pad < half - 100.0:
            sraf_slots.append((round(float((x0 + x1) / 2.0), 1), round(float(y1 + pad), 1), round(float(span_x), 1), 120.0))
        if y0 - pad > -half + 100.0:
            sraf_slots.append((round(float((x0 + x1) / 2.0), 1), round(float(y0 - pad), 1), round(float(span_x), 1), 120.0))

    return outer_corners, inner_corners, line_ends, sraf_slots


def _is_nondegenerate_poly(pts: List[Tuple[float, float]]) -> bool:
    """Return True if polygon has >= 3 points and non-zero 2D extent (not all collinear).

    Unlike signed shoelace area (which cancels to 0 on symmetric self-crossing bowties),
    testing perpendicular spread from the chord reliably rejects points/lines while
    preserving arbitrary self-crossing GDSII polygons.
    """
    if len(pts) < 3:
        return False
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if (max(xs) - min(xs)) <= 1e-3 or (max(ys) - min(ys)) <= 1e-3:
        return False
    p0 = pts[0]
    p_far = max(pts, key=lambda p: (p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2)
    dx, dy = p_far[0] - p0[0], p_far[1] - p0[1]
    chord = math.hypot(dx, dy)
    if chord <= 1e-3:
        return False
    max_perp = max(abs((p[0] - p0[0]) * dy - (p[1] - p0[1]) * dx) / chord for p in pts)
    return max_perp > 1e-3


def _path_to_polygon(
    pts: List[Tuple[float, float]],
    width_nm: float,
    pathtype: int = 0,
    bgnextn_nm: float = 0.0,
    endextn_nm: float = 0.0,
) -> List[Tuple[float, float]]:
    """Expand a GDSII PATH centerline (0x09) into a closed boundary polygon.

    Supports orthogonal, 45-degree, and arbitrary multi-segment paths with miter-limited
    joins and PATHTYPE 0 (flush), 1 (round cap), 2 (half-width extension), and 4 (custom ext).
    """
    hw = abs(float(width_nm)) * 0.5
    if hw <= 1e-3 or len(pts) < 2:
        return []
    # Deduplicate consecutive identical vertices
    clean: List[Tuple[float, float]] = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-6:
            clean.append(p)
    if len(clean) < 2:
        return []

    # Segment unit tangents (tx, ty) and left normals (-ty, tx)
    segs: List[Tuple[float, float, float, float]] = []
    for i in range(len(clean) - 1):
        dx = clean[i + 1][0] - clean[i][0]
        dy = clean[i + 1][1] - clean[i][1]
        L = math.hypot(dx, dy)
        tx, ty = dx / L, dy / L
        segs.append((tx, ty, -ty, tx))

    ext0 = hw if pathtype == 2 else (bgnextn_nm if pathtype == 4 else 0.0)
    ext1 = hw if pathtype == 2 else (endextn_nm if pathtype == 4 else 0.0)

    left_pts: List[Tuple[float, float]] = []
    right_pts: List[Tuple[float, float]] = []

    # Start vertex
    tx0, ty0, nx0, ny0 = segs[0]
    sx, sy = clean[0][0] - tx0 * ext0, clean[0][1] - ty0 * ext0
    left_pts.append((sx + nx0 * hw, sy + ny0 * hw))
    right_pts.append((sx - nx0 * hw, sy - ny0 * hw))

    # Interior joins (miter-clamped at 2.5 * hw to prevent spikes on sharp hairpins)
    for i in range(1, len(clean) - 1):
        _, _, n1x, n1y = segs[i - 1]
        _, _, n2x, n2y = segs[i]
        mx, my = n1x + n2x, n1y + n2y
        mlen = math.hypot(mx, my)
        px, py = clean[i]
        if mlen < 1e-6:
            left_pts.append((px + n1x * hw, py + n1y * hw))
            right_pts.append((px - n1x * hw, py - n1y * hw))
        else:
            ux, uy = mx / mlen, my / mlen
            denom = max(0.4, ux * n1x + uy * n1y)
            scale = min(hw / denom, 2.5 * hw)
            left_pts.append((px + ux * scale, py + uy * scale))
            right_pts.append((px - ux * scale, py - uy * scale))

    # End vertex
    txe, tye, nxe, nye = segs[-1]
    ex, ey = clean[-1][0] + txe * ext1, clean[-1][1] + tye * ext1
    left_pts.append((ex + nxe * hw, ey + nye * hw))
    right_pts.append((ex - nxe * hw, ey - nye * hw))

    poly: List[Tuple[float, float]] = list(left_pts)
    if pathtype == 1:
        # Semicircular end cap around clean[-1]
        ang0 = math.atan2(nye, nxe)
        for k in range(1, 5):
            a = ang0 - math.pi * k / 5.0
            poly.append((ex + hw * math.cos(a), ey + hw * math.sin(a)))
    poly.extend(reversed(right_pts))
    if pathtype == 1:
        # Semicircular start cap around clean[0]
        ang0 = math.atan2(-ny0, -nx0)
        for k in range(1, 5):
            a = ang0 - math.pi * k / 5.0
            poly.append((sx + hw * math.cos(a), sy + hw * math.sin(a)))
    return poly


def _transform_pts(
    pts: List[Tuple[float, float]],
    tx: float,
    ty: float,
    reflect_x: bool = False,
    mag: float = 1.0,
    angle_deg: float = 0.0,
) -> List[Tuple[float, float]]:
    """Apply exact GDSII SREF/AREF transform order: mirror-X -> scale -> rotate -> translate."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    out: List[Tuple[float, float]] = []
    for x, y in pts:
        if reflect_x:
            y = -y
        x *= mag
        y *= mag
        if angle_deg:
            xr = x * c - y * s
            yr = x * s + y * c
            x, y = xr, yr
        out.append((x + tx, y + ty))
    return out


def parse_gds_bytes(
    raw: bytes,
    name: str = "Imported GDS Layout",
    target_layer: Optional[int] = None,
    window_nm_override: Optional[float] = None,
    wavelength_nm: float = 405.0,
    na: float = 0.40,
    dose_nominal: float = 45.0,
    immersion_index: float = 1.0,
    source_type: str = "conventional",
    grid_size: int = 128,
) -> Tuple[LayoutSpec, Dict[str, Any]]:
    """Parse binary GDSII stream in pure Python (BOUNDARY, BOX, PATH, SREF & AREF hierarchy)."""
    pos = 0
    n = len(raw)
    db_unit_m = 1e-9  # default 1 nm per db unit
    lib_name = ""
    cur_cell = "TOP"
    cells_found: List[str] = []
    cell_shapes: Dict[str, List[Tuple[int, List[Tuple[float, float]]]]] = {}
    cell_refs: Dict[str, List[Dict[str, Any]]] = {}

    elem_kind: Optional[str] = None
    cur_layer = 0
    cur_width = 0.0
    cur_pathtype = 0
    cur_bgnextn = 0.0
    cur_endextn = 0.0
    cur_sname = ""
    cur_strans = 0
    cur_mag = 1.0
    cur_angle = 0.0
    cur_colrow = (1, 1)
    cur_xy: List[Tuple[float, float]] = []

    def _reset_elem() -> None:
        nonlocal elem_kind, cur_layer, cur_width, cur_pathtype, cur_bgnextn, cur_endextn
        nonlocal cur_sname, cur_strans, cur_mag, cur_angle, cur_colrow, cur_xy
        elem_kind = None
        cur_layer = 0
        cur_width = 0.0
        cur_pathtype = 0
        cur_bgnextn = 0.0
        cur_endextn = 0.0
        cur_sname = ""
        cur_strans = 0
        cur_mag = 1.0
        cur_angle = 0.0
        cur_colrow = (1, 1)
        cur_xy = []

    while pos + 4 <= n:
        rec_len, rec_type, data_type = struct.unpack(">HBB", raw[pos : pos + 4])
        if rec_len < 4 or pos + rec_len > n:
            break
        payload = raw[pos + 4 : pos + rec_len]
        pos += rec_len

        if rec_type == 0x02:  # LIBNAME
            lib_name = payload.rstrip(b"\x00").decode("ascii", errors="ignore").strip()
        elif rec_type == 0x03 and len(payload) == 16:  # UNITS
            _user_u = _decode_gds_real8(payload[0:8])
            m_u = _decode_gds_real8(payload[8:16])
            if math.isfinite(m_u) and 1e-18 < m_u < 1.0:
                db_unit_m = m_u
        elif rec_type == 0x06:  # STRNAME
            cur_cell = payload.rstrip(b"\x00").decode("ascii", errors="ignore").strip() or f"CELL_{len(cells_found)}"
            if cur_cell not in cells_found:
                cells_found.append(cur_cell)
            cell_shapes.setdefault(cur_cell, [])
            cell_refs.setdefault(cur_cell, [])
        elif rec_type in (0x08, 0x2D):  # BOUNDARY or BOX
            _reset_elem()
            elem_kind = "poly"
        elif rec_type == 0x09:  # PATH
            _reset_elem()
            elem_kind = "path"
        elif rec_type == 0x0A:  # SREF
            _reset_elem()
            elem_kind = "sref"
        elif rec_type == 0x0B:  # AREF
            _reset_elem()
            elem_kind = "aref"
        elif rec_type == 0x0D and elem_kind in ("poly", "path") and len(payload) >= 2:  # LAYER
            cur_layer = max(0, struct.unpack(">h", payload[:2])[0])
        elif rec_type == 0x0F and elem_kind == "path" and len(payload) >= 4:  # WIDTH
            cur_width = abs(struct.unpack(">i", payload[:4])[0]) * (db_unit_m * 1e9)
        elif rec_type == 0x21 and elem_kind == "path" and len(payload) >= 2:  # PATHTYPE
            cur_pathtype = struct.unpack(">h", payload[:2])[0]
        elif rec_type == 0x30 and elem_kind == "path" and len(payload) >= 4:  # BGNEXTN
            cur_bgnextn = struct.unpack(">i", payload[:4])[0] * (db_unit_m * 1e9)
        elif rec_type == 0x31 and elem_kind == "path" and len(payload) >= 4:  # ENDEXTN
            cur_endextn = struct.unpack(">i", payload[:4])[0] * (db_unit_m * 1e9)
        elif rec_type == 0x12 and elem_kind in ("sref", "aref"):  # SNAME
            cur_sname = payload.rstrip(b"\x00").decode("ascii", errors="ignore").strip()
        elif rec_type == 0x1A and elem_kind in ("sref", "aref") and len(payload) >= 2:  # STRANS
            cur_strans = struct.unpack(">H", payload[:2])[0]
        elif rec_type == 0x1B and elem_kind in ("sref", "aref") and len(payload) == 8:  # MAG
            val = _decode_gds_real8(payload)
            if math.isfinite(val) and 1e-4 < val < 1e4:
                cur_mag = val
        elif rec_type == 0x1C and elem_kind in ("sref", "aref") and len(payload) == 8:  # ANGLE
            val = _decode_gds_real8(payload)
            if math.isfinite(val):
                cur_angle = val
        elif rec_type == 0x13 and elem_kind == "aref" and len(payload) >= 4:  # COLROW
            cols, rows = struct.unpack(">hh", payload[:4])
            cur_colrow = (max(1, min(cols, 500)), max(1, min(rows, 500)))
        elif rec_type == 0x10 and elem_kind is not None and len(payload) >= 8:  # XY
            cnt = len(payload) // 8
            scale_nm = db_unit_m * 1e9
            for i in range(cnt):
                x_i, y_i = struct.unpack(">ii", payload[i * 8 : i * 8 + 8])
                cur_xy.append((x_i * scale_nm, y_i * scale_nm))
        elif rec_type == 0x11:  # ENDEL
            if elem_kind == "poly" and len(cur_xy) >= 3:
                if _is_nondegenerate_poly(cur_xy):
                    cell_shapes.setdefault(cur_cell, []).append((cur_layer, list(cur_xy)))
            elif elem_kind == "path" and len(cur_xy) >= 2 and cur_width > 1e-3:
                expanded = _path_to_polygon(cur_xy, cur_width, cur_pathtype, cur_bgnextn, cur_endextn)
                if len(expanded) >= 3 and _is_nondegenerate_poly(expanded):
                    cell_shapes.setdefault(cur_cell, []).append((cur_layer, expanded))
            elif elem_kind == "sref" and cur_sname and len(cur_xy) >= 1:
                cell_refs.setdefault(cur_cell, []).append({
                    "kind": "sref", "sname": cur_sname, "xy": list(cur_xy),
                    "reflect_x": bool(cur_strans & 0x8000), "mag": cur_mag, "angle": cur_angle,
                })
            elif elem_kind == "aref" and cur_sname and len(cur_xy) >= 3:
                cell_refs.setdefault(cur_cell, []).append({
                    "kind": "aref", "sname": cur_sname, "xy": list(cur_xy[:3]),
                    "cols": cur_colrow[0], "rows": cur_colrow[1],
                    "reflect_x": bool(cur_strans & 0x8000), "mag": cur_mag, "angle": cur_angle,
                })
            _reset_elem()

    # Flatten GDSII cell hierarchy starting from top-level unreferenced cell(s)
    referenced_cells = {r["sname"] for refs in cell_refs.values() for r in refs}
    root_cells = [c for c in cells_found if c not in referenced_cells]
    if not root_cells:
        root_cells = cells_found[-1:] if cells_found else list(cell_shapes.keys())

    polys_by_layer: Dict[int, List[List[Tuple[float, float]]]] = {}
    total_emitted = 0
    max_flat_polys = 10_000

    def _flatten_cell(cname: str, depth: int = 0) -> List[Tuple[int, List[Tuple[float, float]]]]:
        nonlocal total_emitted
        if depth > 16 or total_emitted >= max_flat_polys:
            return []
        out: List[Tuple[int, List[Tuple[float, float]]]] = []
        for lyr, pts in cell_shapes.get(cname, []):
            out.append((lyr, pts))
            total_emitted += 1
            if total_emitted >= max_flat_polys:
                return out
        for ref in cell_refs.get(cname, []):
            if total_emitted >= max_flat_polys:
                break
            child_shapes = _flatten_cell(ref["sname"], depth + 1)
            if not child_shapes:
                continue
            rx = ref["reflect_x"]
            mg = ref["mag"]
            ang = ref["angle"]
            if ref["kind"] == "sref":
                tx, ty = ref["xy"][0]
                for lyr, pts in child_shapes:
                    out.append((lyr, _transform_pts(pts, tx, ty, rx, mg, ang)))
                    total_emitted += 1
                    if total_emitted >= max_flat_polys:
                        break
            else:
                p0, p_col, p_row = ref["xy"][0], ref["xy"][1], ref["xy"][2]
                cols, rows = ref["cols"], ref["rows"]
                dcx = (p_col[0] - p0[0]) / float(cols)
                dcy = (p_col[1] - p0[1]) / float(cols)
                drx = (p_row[0] - p0[0]) / float(rows)
                dry = (p_row[1] - p0[1]) / float(rows)
                for ci in range(cols):
                    for ri in range(rows):
                        if total_emitted >= max_flat_polys:
                            break
                        tx = p0[0] + ci * dcx + ri * drx
                        ty = p0[1] + ci * dcy + ri * dry
                        for lyr, pts in child_shapes:
                            out.append((lyr, _transform_pts(pts, tx, ty, rx, mg, ang)))
                            total_emitted += 1
                            if total_emitted >= max_flat_polys:
                                break
        return out

    for rc in root_cells:
        for lyr, pts in _flatten_cell(rc, 0):
            polys_by_layer.setdefault(lyr, []).append(pts)

    if not polys_by_layer:
        raise ValueError("No valid BOUNDARY, BOX, or PATH polygons found in this .gds file.")

    available_layers = sorted(polys_by_layer.keys())
    chosen_layer = target_layer if (target_layer in polys_by_layer) else available_layers[0]
    polys = polys_by_layer[chosen_layer]
    # Only treat Layer 2 as negative-polarity cutouts on AutoLitho-exported GDS files
    # (prevents carving real Layer-2 user geometry out of Layer 0 in multi-layer PDK GDS files!)
    is_autolitho_gds = lib_name.upper().startswith("AUTOLITHO") or any(
        c.upper().startswith("AUTOLITHO") for c in cells_found
    )
    cutout_polys = polys_by_layer.get(2, []) if (is_autolitho_gds and chosen_layer == 0 and 2 in polys_by_layer) else []

    # Compute bounding box in nm and center at (0, 0)
    all_x = [pt[0] for poly in polys for pt in poly]
    all_y = [pt[1] for poly in polys for pt in poly]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    cx0 = (min_x + max_x) / 2.0
    cy0 = (min_y + max_y) / 2.0
    span = max(max_x - min_x, max_y - min_y, 100.0)

    # Default window = 1.55x layout span (capped at 12,000 nm clip scale so huge full-die GDS files auto-fit cleanly!)
    natural_win = round(max(span * 1.55, 600.0), 1)
    if window_nm_override and window_nm_override > 0:
        window_nm = float(min(max(window_nm_override, 400.0), 12000.0))
    elif natural_win > 12000.0:
        window_nm = 3200.0
    else:
        window_nm = natural_win
    # Rescale polygon coordinates smoothly whenever raw span exceeds the optical clip window
    coord_scale = (window_nm / natural_win) if (span > window_nm * 0.92 or natural_win > 12000.0) else 1.0

    centered_polys = [
        [((x - cx0) * coord_scale, (y - cy0) * coord_scale) for x, y in poly]
        for poly in polys
    ]
    centered_cutouts = [
        [((x - cx0) * coord_scale, (y - cy0) * coord_scale) for x, y in poly]
        for poly in cutout_polys
    ]

    # Rasterize polygons with 4x supersampling (eliminates Pillow's +0.5px inclusive-edge area bias on
    # rotated/diagonal/curvilinear polygons: shrinks 13.8% area bias down to ~2% in <1 ms)
    ss = 4
    ss_size = grid_size * ss
    half = window_nm / 2.0
    px_scale = ss_size / window_nm
    img = Image.new("L", (ss_size, ss_size), 0)
    draw = ImageDraw.Draw(img)
    for poly in centered_polys:
        px_pts = [((x + half) * px_scale, (half - y) * px_scale) for x, y in poly]
        if len(px_pts) >= 3:
            draw.polygon(px_pts, fill=1)
    for poly in centered_cutouts:
        px_pts = [((x + half) * px_scale, (half - y) * px_scale) for x, y in poly]
        if len(px_pts) >= 3:
            draw.polygon(px_pts, fill=0)

    ss_arr = np.array(img, dtype=np.float32).reshape(grid_size, ss, grid_size, ss)
    target_bin = (ss_arr.mean(axis=(1, 3)) >= 0.5).astype(np.float32)

    # Preserve exact axis-aligned rectangles directly when GDS shapes are clean rectangles!
    direct_rects: List[RectFeature] = []
    all_axis_rects = True

    def _try_append_axis_rect(poly: List[Tuple[float, float]], name_str: str, polarity: int, role: str) -> bool:
        # Remove consecutive duplicate vertices & closing repeat
        pts_clean: List[Tuple[float, float]] = []
        for x, y in poly:
            pt = (round(x, 2), round(y, 2))
            if not pts_clean or pt != pts_clean[-1]:
                pts_clean.append(pt)
        if len(pts_clean) > 1 and pts_clean[0] == pts_clean[-1]:
            pts_clean.pop()
        if len(pts_clean) < 4:
            return False
        # Require EVERY edge to be strictly axis-aligned (rejects diagonal/self-crossing bowties!)
        n_v = len(pts_clean)
        corners: List[Tuple[float, float]] = []
        for i in range(n_v):
            x0, y0 = pts_clean[i]
            x1, y1 = pts_clean[(i + 1) % n_v]
            if abs(x1 - x0) > 1e-2 and abs(y1 - y0) > 1e-2:
                return False
            # Keep only true turning corners (collapses collinear mid-edge vertices cleanly!)
            xp, yp = pts_clean[(i - 1) % n_v]
            is_h_prev = abs(y0 - yp) <= 1e-2
            is_h_next = abs(y1 - y0) <= 1e-2
            if is_h_prev != is_h_next:
                corners.append((x0, y0))
        if len(corners) == 4:
            xs = sorted({p[0] for p in corners})
            ys = sorted({p[1] for p in corners})
            if len(xs) == 2 and len(ys) == 2 and (xs[1] - xs[0]) > 2.0 and (ys[1] - ys[0]) > 2.0:
                direct_rects.append(RectFeature(
                    name=name_str,
                    cx=round((xs[0] + xs[1]) / 2.0, 2),
                    cy=round((ys[0] + ys[1]) / 2.0, 2),
                    width=round(xs[1] - xs[0], 2),
                    height=round(ys[1] - ys[0], 2),
                    polarity=polarity,
                    role=role,
                ))
                return True
        return False

    for idx, poly in enumerate(centered_polys):
        if not _try_append_axis_rect(poly, f"gdsR{idx}", 1, "main"):
            all_axis_rects = False
            break
    if all_axis_rects and centered_cutouts:
        for idx, poly in enumerate(centered_cutouts):
            if not _try_append_axis_rect(poly, f"gdsCut{idx}", -1, "mousebite"):
                all_axis_rects = False
                break

    rects = direct_rects if (all_axis_rects and 0 < len(direct_rects) <= 2000) else rects_from_binary_mask(target_bin, window_nm, max_rects=2000)
    outer_c, inner_c, line_ends, sraf_slots = detect_opc_anchors(target_bin, window_nm)

    layout_id = f"custom_gds_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    eff_imm = max(1.0, float(immersion_index or (1.44 if na > 0.95 else 1.0)))
    spec = LayoutSpec(
        id=layout_id,
        name=name,
        category=f"Imported GDSII (Layer {chosen_layer})",
        description=f"Imported from GDSII cell '{cells_found[0] if cells_found else 'TOP'}' ({len(polys)} polygons on layer {chosen_layer}" + (f" + {len(cutout_polys)} cutouts on layer 2" if cutout_polys else "") + f", window {window_nm:.0f} nm).",
        window_nm=window_nm,
        wavelength_nm=wavelength_nm,
        na=na,
        dose_nominal=dose_nominal,
        defocus_delta_nm=round(window_nm * 0.078, 1),
        dose_delta_pct=8.0,
        epe_spec_nm=round(max(12.0, window_nm * 0.015), 1),
        source_type=source_type or "conventional",
        immersion_index=eff_imm,
        rects=rects,
        tags=["custom-gds", f"layer-{chosen_layer}"],
        outer_corners=outer_c,
        inner_corners=inner_c,
        line_ends=line_ends,
        sraf_slots=sraf_slots,
    )
    meta = {
        "cells": cells_found[:10],
        "available_layers": available_layers,
        "chosen_layer": chosen_layer,
        "raw_polygon_count": len(polys),
        "cutout_count": len(cutout_polys),
        "rect_count": len(rects),
        "window_nm": window_nm,
        "detected_outer_corners": len(outer_c),
        "detected_inner_corners": len(inner_c),
        "detected_line_ends": len(line_ends),
    }
    return spec, meta


def parse_image_bytes(
    raw: bytes,
    name: str = "Imported Mask Image",
    window_nm: float = 3200.0,
    threshold: float = 0.5,
    invert: bool = False,
    wavelength_nm: float = 405.0,
    na: float = 0.40,
    dose_nominal: float = 45.0,
    immersion_index: float = 1.0,
    source_type: str = "conventional",
    grid_size: int = 128,
) -> Tuple[LayoutSpec, Dict[str, Any]]:
    """Convert any uploaded .png/.jpg/.bmp target or mask tile (e.g. LithoBench/MaskOpt) into a LayoutSpec."""
    img_raw = Image.open(io.BytesIO(raw))
    if img_raw.width * img_raw.height > 16_000_000:
        raise ValueError(f"Image dimensions ({img_raw.width}x{img_raw.height}) exceed 16 MP safety limit.")
    # Handle transparent-background RGBA/LA/PA PNGs properly instead of discarding alpha
    has_alpha = (img_raw.mode in ("RGBA", "LA", "PA")) or ("transparency" in img_raw.info)
    if has_alpha:
        rgba = img_raw.convert("RGBA")
        alpha_arr = np.array(rgba.getchannel("A"), dtype=np.uint8)
        if int(alpha_arr.min()) < 250 and int(alpha_arr.max()) > 5:
            # Genuine transparent background: opaque region IS the drawn mask shape
            img = rgba.getchannel("A")
        else:
            img = rgba.convert("L")
    else:
        img = img_raw.convert("L")
    resample_mode = (
        Image.Resampling.BOX
        if (img.width > grid_size or img.height > grid_size)
        else Image.Resampling.BILINEAR
    )
    img = img.resize((grid_size, grid_size), resample=resample_mode)
    arr = np.array(img, dtype=np.float32) / 255.0
    bw = (arr < threshold) if invert else (arr >= threshold)
    target_bin = bw.astype(np.float32)

    if target_bin.sum() < 4:
        raise ValueError("Image appears empty after thresholding. Try toggling 'Invert Polarity' or adjusting threshold.")
    if target_bin.sum() > (grid_size * grid_size * 0.96):
        raise ValueError("Image is almost completely solid chrome. Try toggling 'Invert Polarity'.")

    rects = rects_from_binary_mask(target_bin, window_nm, threshold=0.5, max_rects=2000)
    outer_c, inner_c, line_ends, sraf_slots = detect_opc_anchors(target_bin, window_nm)

    layout_id = f"custom_img_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    eff_imm = max(1.0, float(immersion_index or (1.44 if na > 0.95 else 1.0)))
    spec = LayoutSpec(
        id=layout_id,
        name=name,
        category="Imported Image / Tile",
        description=f"Imported bitmap target ({window_nm:.0f} nm window, {len(rects)} decomposed rectangles, {len(outer_c)} detected outer corners).",
        window_nm=window_nm,
        wavelength_nm=wavelength_nm,
        na=na,
        dose_nominal=dose_nominal,
        defocus_delta_nm=round(window_nm * 0.078, 1),
        dose_delta_pct=8.0,
        epe_spec_nm=round(max(12.0, window_nm * 0.015), 1),
        source_type=source_type or "conventional",
        immersion_index=eff_imm,
        rects=rects,
        tags=["custom-image", "lithobench-compatible"],
        outer_corners=outer_c,
        inner_corners=inner_c,
        line_ends=line_ends,
        sraf_slots=sraf_slots,
    )
    meta = {
        "rect_count": len(rects),
        "window_nm": window_nm,
        "fill_ratio_pct": round(100.0 * float(target_bin.mean()), 2),
        "detected_outer_corners": len(outer_c),
        "detected_inner_corners": len(inner_c),
        "detected_line_ends": len(line_ends),
    }
    return spec, meta


def layout_from_custom_rects(
    name: str,
    rects_raw: List[Dict[str, Any]],
    window_nm: float = 3200.0,
    wavelength_nm: float = 405.0,
    na: float = 0.40,
    dose_nominal: float = 45.0,
    defocus_delta_nm: float = 250.0,
    dose_delta_pct: float = 8.0,
    epe_spec_nm: float = 45.0,
    immersion_index: float = 1.0,
    source_type: str = "conventional",
    grid_size: int = 128,
) -> LayoutSpec:
    """Create a full LayoutSpec from rectangles drawn in the Interactive Mask Studio."""
    rects = [
        RectFeature(
            name=str(r.get("name") or f"draw{i}"),
            cx=round(float(r["cx"]), 2),
            cy=round(float(r["cy"]), 2),
            width=max(5.0, round(float(r["width"]), 2)),
            height=max(5.0, round(float(r["height"]), 2)),
            polarity=int(r.get("polarity", 1)),
            role=str(r.get("role", "main")),
        )
        for i, r in enumerate(rects_raw)
    ]
    if not rects:
        raise ValueError("Draw at least one chrome rectangle before saving or simulating.")

    target_bin = rasterize_rects(rects, window_nm, grid_size)
    outer_c, inner_c, line_ends, sraf_slots = detect_opc_anchors(target_bin, window_nm)

    layout_id = f"drawn_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    eff_imm = max(1.0, float(immersion_index or (1.44 if na > 0.95 else 1.0)))
    return LayoutSpec(
        id=layout_id,
        name=name.strip() or "Custom Drawn Layout",
        category="Custom Drawn Mask",
        description=f"User-drawn mask layout ({len(rects)} shapes, {window_nm:.0f} nm window, λ={wavelength_nm:.0f} nm, NA={na:.2f}).",
        window_nm=window_nm,
        wavelength_nm=wavelength_nm,
        na=na,
        dose_nominal=dose_nominal,
        defocus_delta_nm=defocus_delta_nm,
        dose_delta_pct=dose_delta_pct,
        epe_spec_nm=epe_spec_nm,
        source_type=source_type or "conventional",
        immersion_index=eff_imm,
        rects=rects,
        tags=["custom-drawn"],
        outer_corners=outer_c,
        inner_corners=inner_c,
        line_ends=line_ends,
        sraf_slots=sraf_slots,
    )


def parse_glp_text(
    text: str,
    name: str = "ICCAD2013 Benchmark",
    window_nm: float = 3200.0,
    wavelength_nm: float = 405.0,
    na: float = 0.40,
    dose_nominal: float = 45.0,
    grid_size: int = 128,
) -> Tuple[LayoutSpec, Dict[str, Any]]:
    """Parse real ICCAD 2013 .glp Metal-1 benchmark layout (RECT / PGON primitives)."""
    polys: List[List[Tuple[float, float]]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("BEGIN", "EQUIV", "CNAME", "LEVEL", "CELL", "ENDMSG")):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        kind = parts[0].upper()
        try:
            nums = [float(x) for x in parts[3:]]
        except ValueError:
            continue
        if kind == "RECT" and len(nums) >= 4:
            x0, y0, w_r, h_r = nums[0], nums[1], nums[2], nums[3]
            cand = [(x0, y0), (x0 + w_r, y0), (x0 + w_r, y0 + h_r), (x0, y0 + h_r)]
            if _is_nondegenerate_poly(cand):
                polys.append(cand)
        elif kind == "PGON" and len(nums) >= 6:
            pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
            if _is_nondegenerate_poly(pts):
                polys.append(pts)

    if not polys:
        raise ValueError("No valid RECT or PGON primitives found in .glp file.")

    all_x = [p[0] for poly in polys for p in poly]
    all_y = [p[1] for poly in polys for p in poly]
    cx0 = (min(all_x) + max(all_x)) / 2.0
    cy0 = (min(all_y) + max(all_y)) / 2.0
    span = max(max(all_x) - min(all_x), max(all_y) - min(all_y), 100.0)
    # Scale comfortably into 68% of metrology window so optical surround margin is preserved
    scale_to_nm = (window_nm * 0.68) / span

    half = window_nm / 2.0
    px_scale = grid_size / window_nm
    img = Image.new("L", (grid_size, grid_size), 0)
    draw = ImageDraw.Draw(img)
    for poly in polys:
        px_pts = [
            (((x - cx0) * scale_to_nm + half) * px_scale, (half - (y - cy0) * scale_to_nm) * px_scale)
            for x, y in poly
        ]
        if len(px_pts) >= 3:
            draw.polygon(px_pts, fill=1)

    target_bin = np.array(img, dtype=np.float32)
    rects = rects_from_binary_mask(target_bin, window_nm, threshold=0.5, max_rects=2000)
    outer_c, inner_c, line_ends, sraf_slots = detect_opc_anchors(target_bin, window_nm)

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()[:48] or f"glp_{uuid.uuid4().hex[:6]}"
    spec = LayoutSpec(
        id=f"iccad_{slug}",
        name=f"ICCAD2013 · {name}",
        category="ICCAD 2013 Metal-1 Benchmark",
        description=f"Published ICCAD 2013 M1 layout ({len(polys)} source polygons decomposed to {len(rects)} rects, {len(outer_c)} outer / {len(inner_c)} inner corners).",
        window_nm=window_nm,
        wavelength_nm=wavelength_nm,
        na=na,
        dose_nominal=dose_nominal,
        defocus_delta_nm=round(window_nm * 0.078, 1),
        dose_delta_pct=8.0,
        epe_spec_nm=round(max(15.0, window_nm * 0.015), 1),
        rects=rects,
        tags=["iccad2013", "m1-metal", "published-benchmark"],
        outer_corners=outer_c,
        inner_corners=inner_c,
        line_ends=line_ends,
        sraf_slots=sraf_slots,
    )
    meta = {
        "source_polygons": len(polys),
        "rect_count": len(rects),
        "detected_outer_corners": len(outer_c),
        "detected_inner_corners": len(inner_c),
        "detected_line_ends": len(line_ends),
    }
    return spec, meta
