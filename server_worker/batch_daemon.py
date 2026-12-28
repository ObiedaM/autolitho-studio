#!/usr/bin/env python3
"""Detached Server-Side Overnight Daemon for Remote Linux Synopsys Servers (Close Laptop & Run All Night!).

Runs completely detached on the campus Linux server via:
    nohup /opt/synopsys/slitho/Y-2026.06/bin/slitho_python3 ~/autolitho/batches/<id>/batch_daemon.py \
          ~/autolitho/batches/<id>/batch_spec.json > ~/autolitho/batches/<id>/daemon.log 2>&1 < /dev/null &

Hardened v6.5.0 Features:
- Symmetric bidirectional contour EPE + area-coverage scoring (eliminates wire-vanishing reward hacking)
- Per-mask Rayleigh Auto-Match Exposure (automatically selects 193i NA 1.35 Dipole-Y/Quasar, 193 Dry, 248 KrF, or 405 h-Line)
- Plateau early-stopping (exits cleanly once converged instead of wasting hours on flatlines)
- Inner-loop max_hours hard time cutoff + mid-mask checkpointing + polite inter-wave license yield pause
- Guaranteed floating-license safety via slitho_worker.py flock + --adapt-omp <= 8 + sl.appTerminateAll()
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

WORKER_PATH = os.path.expanduser("~/autolitho/worker/slitho_worker.py")
SLITHO_PY = sys.executable if "slitho" in sys.executable.lower() else "/opt/synopsys/slitho/Y-2026.06/bin/slitho_python3"
BEGIN_TAG = "__AUTOLITHO_JSON_BEGIN__"
END_TAG = "__AUTOLITHO_JSON_END__"


def _safe_pct_reduction(base: float, opt: float) -> float:
    b = float(base)
    o = float(opt)
    if b <= 1e-6:
        return 0.0
    return round(100.0 * (b - o) / b, 2)


def _box_gap_d(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    gx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    gy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(gx, gy)


def _max_safe_bias_d(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], req_space: float) -> float:
    gx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    gy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    if math.hypot(gx, gy) <= req_space:
        return 0.0
    g_max, g_min = max(gx, gy), min(gx, gy)
    if g_max - g_min >= req_space:
        return max(0.0, 0.5 * (g_max - req_space))
    disc = max(0.0, 2.0 * req_space * req_space - (gx - gy) * (gx - gy))
    return max(0.0, 0.25 * ((gx + gy) - math.sqrt(disc)))


def _group_pos_dicts(pos_rects: List[Dict[str, Any]]) -> Tuple[List[int], Dict[Tuple[int, int], float], float]:
    n = len(pos_rects)
    if n == 0:
        return [], {}, 1e9
    boxes = [
        (float(r["cx"]) - 0.5 * float(r["width"]), float(r["cy"]) - 0.5 * float(r["height"]),
         float(r["cx"]) + 0.5 * float(r["width"]), float(r["cy"]) + 0.5 * float(r["height"]))
        for r in pos_rects
    ]
    groups = [-1] * n
    gid = 0
    for i in range(n):
        if groups[i] != -1:
            continue
        q = [i]
        groups[i] = gid
        while q:
            u = q.pop()
            for v in range(n):
                if groups[v] == -1 and _box_gap_d(boxes[u], boxes[v]) <= 1.0:
                    groups[v] = gid
                    q.append(v)
        gid += 1
    pair_gap: Dict[Tuple[int, int], float] = {}
    gmin = 1e9
    for i in range(n):
        for j in range(i + 1, n):
            gi, gj = groups[i], groups[j]
            if gi == gj:
                continue
            d = _box_gap_d(boxes[i], boxes[j])
            k = (min(gi, gj), max(gi, gj))
            if d < pair_gap.get(k, 1e9):
                pair_gap[k] = d
            if d < gmin:
                gmin = d
    return groups, pair_gap, gmin


def _clip_box_d(
    box: Tuple[float, float, float, float],
    obs: Tuple[float, float, float, float],
    req_space: float,
    anchor_x: float,
    anchor_y: float,
):
    if _box_gap_d(box, obs) >= req_space - 1e-6:
        return box
    ax0, ay0, ax1, ay1 = box
    bx0, by0, bx1, by1 = obs
    fx0, fy0, fx1, fy1 = bx0 - req_space, by0 - req_space, bx1 + req_space, by1 + req_space
    cands = []
    if ax0 < fx0 and anchor_x <= 0.5 * (bx0 + bx1):
        c = (ax0, ay0, min(ax1, fx0), ay1)
        if c[2] - c[0] >= 12.0 and c[3] - c[1] >= 12.0:
            cands.append(((c[2] - c[0]) * (c[3] - c[1]), c))
    if ax1 > fx1 and anchor_x >= 0.5 * (bx0 + bx1):
        c = (max(ax0, fx1), ay0, ax1, ay1)
        if c[2] - c[0] >= 12.0 and c[3] - c[1] >= 12.0:
            cands.append(((c[2] - c[0]) * (c[3] - c[1]), c))
    if ay0 < fy0 and anchor_y <= 0.5 * (by0 + by1):
        c = (ax0, ay0, ax1, min(ay1, fy0))
        if c[2] - c[0] >= 12.0 and c[3] - c[1] >= 12.0:
            cands.append(((c[2] - c[0]) * (c[3] - c[1]), c))
    if ay1 > fy1 and anchor_y >= 0.5 * (by0 + by1):
        c = (ax0, max(ay0, fy1), ax1, ay1)
        if c[2] - c[0] >= 12.0 and c[3] - c[1] >= 12.0:
            cands.append(((c[2] - c[0]) * (c[3] - c[1]), c))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0], reverse=True)
    return cands[0][1]


def _apply_simple_opc(layout: Dict[str, Any], rec: Dict[str, float], optics: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    bias = float(rec.get("edge_bias_nm", 0.0))
    s_sz = float(rec.get("serif_size_nm", 0.0))
    s_off = float(rec.get("serif_offset_nm", 0.0))
    mb_sz = float(rec.get("mousebite_size_nm", 0.0))
    mb_off = float(rec.get("mousebite_offset_nm", 0.0))

    raw_rects = layout.get("rects", [])
    pos_rects = [r for r in raw_rects if int(r.get("polarity", 1)) > 0]
    pos_boxes = [
        (float(r["cx"]) - 0.5 * float(r["width"]), float(r["cy"]) - 0.5 * float(r["height"]),
         float(r["cx"]) + 0.5 * float(r["width"]), float(r["cy"]) + 0.5 * float(r["height"]))
        for r in pos_rects
    ]
    groups, pair_gap, global_min_gap = _group_pos_dicts(pos_rects)
    lam = float((optics or {}).get("wavelength_nm") or layout.get("wavelength_nm") or 193.0)
    na = max(float((optics or {}).get("na") or layout.get("na") or 1.35), 0.05)
    rayleigh_nm = 0.5 * lam / na

    # MRC Rule 1: Cap positive bias to preserve exact Euclidean inter-wire spacing (axis & diagonal)
    if global_min_gap < 1e8 and bias > 0.0:
        max_b = bias
        for i in range(len(pos_boxes)):
            for j in range(i + 1, len(pos_boxes)):
                gi, gj = groups[i], groups[j]
                if gi == gj:
                    continue
                pgap = pair_gap.get((min(gi, gj), max(gi, gj)), global_min_gap)
                req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                bl = _max_safe_bias_d(pos_boxes[i], pos_boxes[j], req)
                if bl < max_b:
                    max_b = bl
        bias = min(bias, round(max_b, 2))

    out: List[Dict[str, Any]] = []
    main_pos_entries: List[Tuple[int, Tuple[float, float, float, float]]] = []
    pos_i = 0
    for idx, r in enumerate(raw_rects):
        rw = float(r["width"])
        rh = float(r["height"])
        w = max(min(24.0, rw), rw + 2.0 * bias)
        h = max(min(24.0, rh), rh + 2.0 * bias)
        cx, cy = float(r["cx"]), float(r["cy"])
        pol = int(r.get("polarity", 1))
        out.append({
            "name": f"m{idx}", "cx": cx, "cy": cy,
            "width": w, "height": h, "polarity": pol, "role": "main",
        })
        if pol > 0:
            main_pos_entries.append((groups[pos_i], (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)))
            pos_i += 1

    # MRC Rule 2: Clip/suppress serifs that intrude into inter-wire gaps
    placed_assists: List[Tuple[int, Tuple[float, float, float, float]]] = []
    if s_sz >= 12.0:
        for idx, c in enumerate(layout.get("outer_corners", [])):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            ogid = groups[min(range(len(pos_boxes)), key=lambda i_: _box_gap_d((x, y, x, y), pos_boxes[i_]))] if pos_boxes else -1
            scx = x + sx * (bias + s_off)
            scy = y + sy * (bias + s_off)
            box = (scx - 0.5 * s_sz, scy - 0.5 * s_sz, scx + 0.5 * s_sz, scy + 0.5 * s_sz)
            if ogid >= 0 and global_min_gap < 1e8:
                for other_gid, ob in main_pos_entries:
                    if other_gid == ogid or box is None:
                        continue
                    pgap = pair_gap.get((min(ogid, other_gid), max(ogid, other_gid)), global_min_gap)
                    req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                    box = _clip_box_d(box, ob, req, x, y)
                for other_gid, ab in placed_assists:
                    if other_gid == ogid or box is None:
                        continue
                    pgap = pair_gap.get((min(ogid, other_gid), max(ogid, other_gid)), global_min_gap)
                    req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                    box = _clip_box_d(box, ab, req, x, y)
            if box is not None and ogid >= 0:
                if not any(_box_gap_d(box, ob) <= 0.5 for og, ob in main_pos_entries if og == ogid):
                    box = None
            if box is None:
                continue
            out.append({
                "name": f"s{idx}",
                "cx": round(0.5 * (box[0] + box[2]), 2),
                "cy": round(0.5 * (box[1] + box[3]), 2),
                "width": round(box[2] - box[0], 2),
                "height": round(box[3] - box[1], 2),
                "polarity": 1, "role": "serif",
            })
            placed_assists.append((ogid, box))
    if mb_sz >= 12.0:
        eff_mb_off = min(mb_off + 0.1 * mb_sz, 0.30 * mb_sz)
        for idx, c in enumerate(layout.get("inner_corners", [])):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            out.append({
                "name": f"b{idx}",
                "cx": x + sx * (bias - eff_mb_off),
                "cy": y + sy * (bias - eff_mb_off),
                "width": mb_sz, "height": mb_sz, "polarity": -1, "role": "mousebite",
            })
    return out


def _recommend_mask_optics(layout: Dict[str, Any], base_optics: Dict[str, Any]) -> Dict[str, Any]:
    """Per-mask Rayleigh Auto-Match Exposure (mirrors backend/layouts/library.py::recommend_exposure_for_layout)."""
    rects = [r for r in layout.get("rects", []) if int(r.get("polarity", 1)) > 0]
    win = float(layout.get("window_nm") or base_optics.get("window_nm") or 3200.0)
    if not rects:
        return dict(base_optics)

    min_cd = min(min(float(r["width"]), float(r["height"])) for r in rects)
    square_cnt = sum(1 for r in rects if 0.72 <= (float(r["width"]) / max(float(r["height"]), 1.0)) <= 1.38)
    n_feats = len(rects)

    # Pure-stdlib 64x64 unified edge-gradient orientation (immune to horizontal-strip polygon slicing!)
    g_n = 64
    half = win / 2.0
    grid = [[0] * g_n for _ in range(g_n)]
    for r in rects:
        rx0 = float(r["cx"]) - float(r["width"]) / 2.0
        rx1 = float(r["cx"]) + float(r["width"]) / 2.0
        ry0 = float(r["cy"]) - float(r["height"]) / 2.0
        ry1 = float(r["cy"]) + float(r["height"]) / 2.0
        c0 = max(0, min(g_n - 1, int(((rx0 + half) / win) * g_n)))
        c1 = max(0, min(g_n, int(((rx1 + half) / win) * g_n) + 1))
        r0 = max(0, min(g_n - 1, int(((half - ry1) / win) * g_n)))
        r1 = max(0, min(g_n, int(((half - ry0) / win) * g_n) + 1))
        for rr in range(r0, r1):
            row = grid[rr]
            for cc in range(c0, c1):
                row[cc] = 1
    ve = sum(abs(grid[rr][cc] - grid[rr][cc - 1]) for rr in range(g_n) for cc in range(1, g_n))
    he = sum(abs(grid[rr][cc] - grid[rr - 1][cc]) for rr in range(1, g_n) for cc in range(g_n))
    vh_ratio = ve / max(float(he), 1e-6)

    min_gap = win
    lim = min(n_feats, 40)
    for i in range(lim):
        ri = rects[i]
        ax0, ax1 = float(ri["cx"]) - float(ri["width"]) / 2.0, float(ri["cx"]) + float(ri["width"]) / 2.0
        ay0, ay1 = float(ri["cy"]) - float(ri["height"]) / 2.0, float(ri["cy"]) + float(ri["height"]) / 2.0
        for j in range(i + 1, lim):
            rj = rects[j]
            bx0, bx1 = float(rj["cx"]) - float(rj["width"]) / 2.0, float(rj["cx"]) + float(rj["width"]) / 2.0
            by0, by1 = float(rj["cy"]) - float(rj["height"]) / 2.0, float(rj["cy"]) + float(rj["height"]) / 2.0
            gx = max(0.0, max(bx0 - ax1, ax0 - bx1))
            gy = max(0.0, max(by0 - ay1, ay0 - by1))
            if gx > 5.0 and gy == 0.0:
                min_gap = min(min_gap, gx)
            elif gy > 5.0 and gx == 0.0:
                min_gap = min(min_gap, gy)
    eff_cd = min(min_cd, min_gap) if min_gap < win * 0.9 else min_cd

    if eff_cd < 200.0 or (n_feats >= 6 and min_cd < 260.0):
        lam, na, imm, defoc = 193.0, 1.35, 1.44, 80.0
    elif eff_cd < 340.0:
        lam, na, imm, defoc = 193.0, 0.85, 1.00, 120.0
    elif eff_cd < 420.0:
        lam, na, imm, defoc = 248.0, 0.70, 1.00, 180.0
    else:
        lam, na, imm, defoc = 405.0, 0.45, 1.00, 220.0

    if square_cnt == n_feats and n_feats >= 2:
        stype, si, so, pol, ang = "quasar", 0.55, 0.88, "azimuthal", 40.0
    elif n_feats == 1:
        stype, si, so, pol, ang = "annular", 0.48, 0.82, "unpolarized", 45.0
    elif vh_ratio > 2.8:
        stype, si, so, pol, ang = "dipole_x", 0.52, 0.88, "te", 48.0
    elif vh_ratio < (1.0 / 2.8):
        stype, si, so, pol, ang = "dipole_y", 0.52, 0.88, "te", 48.0
    else:
        stype = "quasar" if lam <= 193.0 else "quadrupole"
        si, so, pol, ang = (0.58, 0.90, "azimuthal" if imm > 1.0 else "te", 40.0)

    out = dict(base_optics)
    out.update({
        "window_nm": win,
        "resolution_xy_nm": round(max(12.0, min(40.0, win / 80.0)), 1),
        "wavelength_nm": lam,
        "na": na,
        "immersion_index": imm,
        "source_type": stype,
        "sigma_outer": so,
        "sigma_inner": si,
        "pole_angle_deg": ang,
        "source_rotation_deg": 0.0,
        "polarization": pol,
        "dose_nominal": float(base_optics.get("dose_nominal") or 45.0),
        "defocus_delta_nm": defoc,
        "dose_delta_pct": float(base_optics.get("dose_delta_pct") or 8.0),
        "template_slo": "",  # let slitho_worker auto-select matching 193i / 248 / 405 .slo stack
    })
    return out


def _merge_intervals(ivs: List[Tuple[float, float]], tol: float = 1e-6) -> List[Tuple[float, float]]:
    if not ivs:
        return []
    ivs_sorted = sorted(ivs)
    merged: List[Tuple[float, float]] = [ivs_sorted[0]]
    for a, b in ivs_sorted[1:]:
        if b <= a + tol:
            continue
        la, lb = merged[-1]
        if a <= lb + tol:
            if b > lb:
                merged[-1] = (la, b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if b > a + tol]


def _xor_intervals(
    a: List[Tuple[float, float]],
    b: List[Tuple[float, float]],
    tol: float = 1e-6,
) -> List[Tuple[float, float]]:
    """Exact symmetric difference of two sorted merged interval lists (cancels touching/overlapped seams)."""
    if not a and not b:
        return []
    raw_pts = sorted({p for iv in a for p in iv} | {p for iv in b for p in iv})
    pts: List[float] = []
    for p in raw_pts:
        if not pts or (p - pts[-1]) > tol:
            pts.append(p)
    out: List[Tuple[float, float]] = []
    ia = 0
    ib = 0
    na, nb = len(a), len(b)
    for k in range(len(pts) - 1):
        p0, p1 = pts[k], pts[k + 1]
        if (p1 - p0) <= tol:
            continue
        mid = 0.5 * (p0 + p1)
        while ia < na and a[ia][1] < mid - tol:
            ia += 1
        while ib < nb and b[ib][1] < mid - tol:
            ib += 1
        in_a = (ia < na and a[ia][0] - tol <= mid <= a[ia][1] + tol)
        in_b = (ib < nb and b[ib][0] - tol <= mid <= b[ib][1] + tol)
        if in_a != in_b:
            if out and abs(p0 - out[-1][1]) <= tol:
                out[-1] = (out[-1][0], p1)
            else:
                out.append((p0, p1))
    return out


def _extract_target_union_boundary(
    rects: List[Dict[str, Any]],
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]], float]:
    """Extract exact seam-free union boundary segments and exact union area of positive rects (pure stdlib).

    Returns:
      h_segs: list of (y, x0, x1) exact exterior horizontal boundary segments
      v_segs: list of (x, y0, y1) exact exterior vertical boundary segments
      union_area: exact area of the union of positive rectangles (no overlap double-counting)
    """
    pos_rects = [r for r in rects if int(r.get("polarity", 1)) > 0]
    if not pos_rects:
        return [], [], 0.0

    bounds: List[Tuple[float, float, float, float]] = []
    raw_xs: List[float] = []
    raw_ys: List[float] = []
    for r in pos_rects:
        w = float(r["width"])
        h = float(r["height"])
        if w <= 1e-6 or h <= 1e-6:
            continue
        cx, cy = float(r["cx"]), float(r["cy"])
        x0, x1 = cx - w * 0.5, cx + w * 0.5
        y0, y1 = cy - h * 0.5, cy + h * 0.5
        bounds.append((x0, y0, x1, y1))
        raw_xs.extend((x0, x1))
        raw_ys.extend((y0, y1))
    if not bounds:
        return [], [], 0.0

    tol = 1e-6
    xs: List[float] = []
    for v in sorted(raw_xs):
        if not xs or (v - xs[-1]) > tol:
            xs.append(v)
    ys: List[float] = []
    for v in sorted(raw_ys):
        if not ys or (v - ys[-1]) > tol:
            ys.append(v)

    # Sweep y-slabs -> exact union area + exact seam-free horizontal exterior segments
    y_slabs: List[List[Tuple[float, float]]] = []
    union_area = 0.0
    for i in range(len(ys) - 1):
        dy = ys[i + 1] - ys[i]
        y_mid = 0.5 * (ys[i] + ys[i + 1])
        ivs = _merge_intervals([(x0, x1) for (x0, y0, x1, y1) in bounds if y0 <= y_mid <= y1], tol=tol)
        y_slabs.append(ivs)
        union_area += dy * sum(b - a for a, b in ivs)

    h_segs: List[Tuple[float, float, float]] = []
    n_ys = len(y_slabs)
    for k, yv in enumerate(ys):
        below = y_slabs[k - 1] if k > 0 else []
        above = y_slabs[k] if k < n_ys else []
        for xa, xb in _xor_intervals(below, above, tol=tol):
            h_segs.append((yv, xa, xb))

    # Sweep x-slabs -> exact seam-free vertical exterior segments
    x_slabs: List[List[Tuple[float, float]]] = []
    for i in range(len(xs) - 1):
        x_mid = 0.5 * (xs[i] + xs[i + 1])
        ivs = _merge_intervals([(y0, y1) for (x0, y0, x1, y1) in bounds if x0 <= x_mid <= x1], tol=tol)
        x_slabs.append(ivs)

    v_segs: List[Tuple[float, float, float]] = []
    n_xs = len(x_slabs)
    for k, xv in enumerate(xs):
        left = x_slabs[k - 1] if k > 0 else []
        right = x_slabs[k] if k < n_xs else []
        for ya, yb in _xor_intervals(left, right, tol=tol):
            v_segs.append((xv, ya, yb))

    return h_segs, v_segs, union_area


def _sample_target_boundary(rects: List[Dict[str, Any]], max_pts: int = 160) -> Tuple[List[Tuple[float, float]], float]:
    """Sample boundary points along the exact seam-free union perimeter of target rectangles + exact union area."""
    h_segs, v_segs, union_area = _extract_target_union_boundary(rects)
    if not h_segs and not v_segs:
        return [], 0.0

    tot_perim = sum(xb - xa for _, xa, xb in h_segs) + sum(yb - ya for _, ya, yb in v_segs)
    step = max(20.0, tot_perim / max(max_pts, 40))

    pts: List[Tuple[float, float]] = []
    for yv, xa, xb in h_segs:
        seg_len = xb - xa
        n_s = max(1, int(round(seg_len / step)))
        for k in range(n_s):
            t = (k + 0.5) / n_s
            pts.append((xa + t * seg_len, yv))
    for xv, ya, yb in v_segs:
        seg_len = yb - ya
        n_s = max(1, int(round(seg_len / step)))
        for k in range(n_s):
            t = (k + 0.5) / n_s
            pts.append((xv, ya + t * seg_len))

    if len(pts) > max_pts * 2:
        stride = max(1, len(pts) // (max_pts * 2))
        pts = pts[::stride]
    return pts, max(union_area, 1.0)


def _poly_area(poly: List[List[float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = float(poly[i][0]), float(poly[i][1])
        x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def _point_in_poly(px: float, py: float, poly: List[List[float]]) -> bool:
    """Standard even-odd ray-casting point-in-polygon test (pure stdlib)."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _pt_to_union_boundary_dist(
    px: float,
    py: float,
    h_segs: List[Tuple[float, float, float]],
    v_segs: List[Tuple[float, float, float]],
) -> float:
    """Exact Euclidean distance from (px, py) to the seam-free target union boundary."""
    best_d2 = 1e18
    for yv, xa, xb in h_segs:
        dy = py - yv
        dx = (xa - px) if px < xa else ((px - xb) if px > xb else 0.0)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
    for xv, ya, yb in v_segs:
        dx = px - xv
        dy = (ya - py) if py < ya else ((py - yb) if py > yb else 0.0)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
    return math.sqrt(best_d2)


def _score_contours_symmetric(layout: Dict[str, Any], contours: List[List[List[float]]]) -> float:
    """Symmetric bidirectional contour EPE + exact net area-coverage score (pure stdlib).

    Combines:
      1. Forward EPE (printed resist contours -> exact seam-free target union boundary)
      2. Reverse EPE (seam-free target boundary samples -> exact point-to-segment distance on full contours)
      3. Net area-coverage guard (exact union target area vs parity-nested printed resist area, subtracting holes)
    """
    rects = [r for r in layout.get("rects", []) if int(r.get("polarity", 1)) > 0]
    if not rects:
        return 999.0

    h_segs, v_segs, tgt_area = _extract_target_union_boundary(rects)
    if (not h_segs and not v_segs) or tgt_area <= 1e-6:
        return 999.0

    # Collect valid contours, exact edge segments (un-downsampled), and sampled forward points
    valid_polys: List[Tuple[List[List[float]], float]] = []
    contour_segs: List[Tuple[float, float, float, float, float]] = []  # (x1, y1, dx, dy, inv_l2)
    printed_pts: List[Tuple[float, float]] = []

    for poly in (contours or []):
        n = len(poly)
        if n < 3:
            continue
        area = _poly_area(poly)
        if area <= 1e-6:
            continue
        valid_polys.append((poly, area))
        pts_xy = [(float(pt[0]), float(pt[1])) for pt in poly]
        for i in range(n):
            x1, y1 = pts_xy[i]
            x2, y2 = pts_xy[(i + 1) % n]
            dx = x2 - x1
            dy = y2 - y1
            l2 = dx * dx + dy * dy
            if l2 > 1e-9:
                contour_segs.append((x1, y1, dx, dy, 1.0 / l2))
        stride = 1 if n <= 120 else max(1, n // 120)
        for i in range(0, n, stride):
            x1, y1 = pts_xy[i]
            printed_pts.append((x1, y1))
            if stride == 1:
                x2, y2 = pts_xy[(i + 1) % n]
                seg_len = math.hypot(x2 - x1, y2 - y1)
                if seg_len > 60.0:
                    sub_n = min(16, max(2, int(round(seg_len / 50.0))))
                    for k in range(1, sub_n):
                        t = k / sub_n
                        printed_pts.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))

    if len(printed_pts) < 3 or not contour_segs:
        return 999.0

    # Compute net printed resist area with point-in-polygon nesting parity (subtract odd-depth holes)
    printed_area = 0.0
    outer_polys: List[Tuple[int, List[List[float]], List[List[List[float]]]]] = []
    poly_depths: List[int] = []
    for i, (poly_i, area_i) in enumerate(valid_polys):
        tx, ty = float(poly_i[0][0]), float(poly_i[0][1])
        depth = 0
        for j, (poly_j, area_j) in enumerate(valid_polys):
            if i != j and area_j > area_i and _point_in_poly(tx, ty, poly_j):
                depth += 1
        poly_depths.append(depth)
        printed_area += (-area_i if (depth % 2 == 1) else area_i)
    printed_area = max(0.0, printed_area)

    for i, (poly_i, area_i) in enumerate(valid_polys):
        if poly_depths[i] % 2 == 0:
            holes_i = [
                poly_j for j, (poly_j, area_j) in enumerate(valid_polys)
                if poly_depths[j] % 2 == 1 and area_j < area_i
                and _point_in_poly(float(poly_j[0][0]), float(poly_j[0][1]), poly_i)
            ]
            outer_polys.append((i, poly_i, holes_i))

    # 1. Forward EPE: printed contour samples -> exact seam-free target union boundary
    fwd_errs = [_pt_to_union_boundary_dist(px, py, h_segs, v_segs) for px, py in printed_pts]

    # 2. Reverse EPE: seam-free target boundary samples -> exact point-to-segment distance on full contours
    tgt_pts, _ = _sample_target_boundary(rects, max_pts=140)
    rev_errs: List[float] = []
    for tx, ty in tgt_pts:
        best_d2 = 1e18
        for x1, y1, dx, dy, inv_l2 in contour_segs:
            t = ((tx - x1) * dx + (ty - y1) * dy) * inv_l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            rx = tx - (x1 + t * dx)
            ry = ty - (y1 + t * dy)
            d2 = rx * rx + ry * ry
            if d2 < best_d2:
                best_d2 = d2
        rev_errs.append(math.sqrt(best_d2))

    fwd_mean = sum(fwd_errs) / max(len(fwd_errs), 1)
    rev_mean = sum(rev_errs) / max(len(rev_errs), 1)
    sym_mean = 0.45 * fwd_mean + 0.55 * rev_mean
    sym_max = max(max(fwd_errs, default=0.0), max(rev_errs, default=0.0))

    # 3. Area coverage guard (prevents vanishing/pinched features from gaming contour distance!)
    area_ratio = printed_area / max(tgt_area, 1.0)
    area_pen = 0.0
    if area_ratio < 0.85 or area_ratio > 1.25:
        area_pen = 160.0 * abs(1.0 - area_ratio)
    if area_ratio < 0.35:
        area_pen += 250.0 * (0.35 - area_ratio)

    # 4. Pure-stdlib LRC Topology Guard (Bridging Shorts & Pinching Opens across separate electrical nets)
    groups, _, _ = _group_pos_dicts(rects)
    net_samples: Dict[int, List[Tuple[float, float]]] = {}
    for r, gid in zip(rects, groups):
        cx, cy = float(r["cx"]), float(r["cy"])
        w, h = float(r["width"]), float(r["height"])
        pts_r = [(cx, cy)]
        if w >= 20.0 and h >= 20.0:
            pts_r.extend([
                (cx - 0.25 * w, cy), (cx + 0.25 * w, cy),
                (cx, cy - 0.25 * h), (cx, cy + 0.25 * h),
            ])
        net_samples.setdefault(gid, []).extend(pts_r)

    poly_hits_nets: Dict[int, set] = {}
    net_hits_polys: Dict[int, set] = {gid: set() for gid in net_samples}
    for p_idx, poly_i, holes_i in outer_polys:
        hit_gids = set()
        for gid, spts in net_samples.items():
            for sx, sy in spts:
                if _point_in_poly(sx, sy, poly_i) and not any(_point_in_poly(sx, sy, hp) for hp in holes_i):
                    hit_gids.add(gid)
                    net_hits_polys[gid].add(p_idx)
                    break
        poly_hits_nets[p_idx] = hit_gids

    bridges = sum(max(0, len(gset) - 1) for gset in poly_hits_nets.values())
    opens = sum(1 if len(pset) == 0 else max(0, len(pset) - 1) for pset in net_hits_polys.values())
    topo_pen = 180.0 * float(bridges + opens)

    return round(sym_mean + 0.12 * sym_max + area_pen + topo_pen, 2)


# Backward-compatible alias
_score_contours_approx = _score_contours_symmetric


def _run_slitho_batch(
    layout: Dict[str, Any],
    optics: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    omp_threads: int = 8,
) -> Dict[str, Any]:
    payload = {
        "template_slo": optics.get("template_slo") or "",
        "omp_threads": max(1, min(int(omp_threads), 8)),
        "optics": optics,
        "candidates": candidates,
    }
    proc = subprocess.Popen(
        [SLITHO_PY, WORKER_PATH],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(input=json.dumps(payload), timeout=300)
    except subprocess.TimeoutExpired:
        # Send SIGTERM first so slitho_worker.py releases floating Synopsys licenses cleanly before SIGKILL
        proc.terminate()
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
        raise RuntimeError("slitho_worker timed out after 300s (cleanly terminated to protect floating licenses)")
    out = out or ""
    if BEGIN_TAG not in out or END_TAG not in out:
        raise RuntimeError(f"slitho_worker failed (rc={proc.returncode}): {(err or out)[-240:]}")
    raw = out.split(BEGIN_TAG, 1)[1].split(END_TAG, 1)[0].strip()
    resp = json.loads(raw)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "S-Litho error"))
    return resp


def _write_outputs(bdir: Path, state: Dict[str, Any]) -> None:
    tmp = bdir / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(bdir / "state.json")
    with (bdir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = [
            "index", "layout_id", "layout_name", "status",
            "base_epe_score", "opt_epe_score", "gain_pct",
            "total_evals", "runtime_sec", "gds_path", "error",
        ]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for idx, it in enumerate(state.get("items", []), 1):
            w.writerow({k: it.get(k, "") for k in fields} | {"index": idx})


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(2)
    spec_path = Path(sys.argv[1]).resolve()
    bdir = spec_path.parent
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    stop_flag = bdir / "stop.flag"

    layouts = spec.get("layouts", [])
    base_optics = spec.get("optics", {})
    auto_match = bool(spec.get("auto_exposure_per_mask", True))
    iterations = max(1, min(int(spec.get("iterations", 4)), 5000))
    omp_threads = max(1, min(int(spec.get("omp_threads", 8)), 8))
    early_stop_patience = max(5, int(spec.get("early_stop_patience", 25)))
    yield_pause_sec = max(0.0, min(float(spec.get("yield_pause_sec", 0.8)), 5.0))
    max_sec = float(spec.get("max_hours", 8.0)) * 3600.0
    t0 = time.time()

    state: Dict[str, Any] = {
        "batch_id": spec["batch_id"],
        "name": spec.get("name", spec["batch_id"]),
        "mode": "REMOTE_DETACHED_LINUX",
        "daemon_version": "6.5-hardened",
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "status": "running",
        "auto_exposure_per_mask": auto_match,
        "early_stop_patience": early_stop_patience,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": 0.0,
        "items": [
            {
                "layout_id": lay["id"], "layout_name": lay["name"], "status": "pending",
                "base_epe_score": "", "opt_epe_score": "", "gain_pct": "",
                "best_recipe": {}, "optics_used": {}, "total_evals": 0,
                "early_stopped": False, "runtime_sec": "", "gds_path": "", "error": "",
            }
            for lay in layouts
        ],
    }
    _write_outputs(bdir, state)

    rng = random.Random(42)
    budget_hit = False
    stopped_by_user = False

    for idx, lay in enumerate(layouts):
        if stop_flag.exists():
            stopped_by_user = True
            state["status"] = "stopped"
            break
        if (time.time() - t0) >= max_sec:
            budget_hit = True
            state["status"] = "budget_reached"
            break

        mask_optics = _recommend_mask_optics(lay, base_optics) if auto_match else dict(base_optics)
        item = state["items"][idx]
        item["status"] = "running"
        item["optics_used"] = {
            k: mask_optics.get(k)
            for k in ("wavelength_nm", "na", "immersion_index", "source_type", "sigma_inner", "sigma_outer", "pole_angle_deg", "polarization", "defocus_delta_nm", "dose_nominal", "window_nm")
            if k in mask_optics
        }
        state["elapsed_sec"] = round(time.time() - t0, 1)
        _write_outputs(bdir, state)
        tm0 = time.time()

        try:
            # Scale exploration bounds proportionally to min feature CD so 100nm 193i clips aren't hit by 250nm 405nm serifs!
            pos_rects = [r for r in lay.get("rects", []) if int(r.get("polarity", 1)) > 0]
            min_cd = min((min(float(r["width"]), float(r["height"])) for r in pos_rects), default=400.0)
            cd_scale = max(0.25, min(1.0, min_cd / 400.0))

            best_rec = {"edge_bias_nm": 0.0, "serif_size_nm": 0.0, "serif_offset_nm": 0.0, "mousebite_size_nm": 0.0, "mousebite_offset_nm": 0.0}
            base_score = 999.0
            best_score = 999.0
            stale_waves = 0
            evals_done = 0
            early_stopped = False

            max_bias = round(60.0 * cd_scale, 1)
            max_serif = round(240.0 * cd_scale, 1)
            max_mb = round(200.0 * cd_scale, 1)

            for wave in range(iterations):
                if stop_flag.exists():
                    stopped_by_user = True
                    break
                if (time.time() - t0) >= max_sec:
                    budget_hit = True
                    break

                cands_rec = []
                if wave == 0:
                    cands_rec.append(dict(best_rec))
                    cands_rec.append({
                        "edge_bias_nm": round(12.0 * cd_scale, 1),
                        "serif_size_nm": round(130.0 * cd_scale, 1),
                        "serif_offset_nm": round(24.0 * cd_scale, 1),
                        "mousebite_size_nm": round(90.0 * cd_scale, 1),
                        "mousebite_offset_nm": round(12.0 * cd_scale, 1),
                    })
                    cands_rec.append({
                        "edge_bias_nm": round(22.0 * cd_scale, 1),
                        "serif_size_nm": round(170.0 * cd_scale, 1),
                        "serif_offset_nm": round(32.0 * cd_scale, 1),
                        "mousebite_size_nm": round(120.0 * cd_scale, 1),
                        "mousebite_offset_nm": round(18.0 * cd_scale, 1),
                    })
                    cands_rec.append({
                        "edge_bias_nm": round(-8.0 * cd_scale, 1),
                        "serif_size_nm": round(100.0 * cd_scale, 1),
                        "serif_offset_nm": round(16.0 * cd_scale, 1),
                        "mousebite_size_nm": round(70.0 * cd_scale, 1),
                        "mousebite_offset_nm": round(8.0 * cd_scale, 1),
                    })
                else:
                    scale = max(0.18, 1.0 - wave / max(min(iterations, 80), 1)) * cd_scale
                    for _ in range(4):
                        cands_rec.append({
                            "edge_bias_nm": round(max(-max_bias, min(max_bias, best_rec["edge_bias_nm"] + rng.uniform(-18, 18) * scale)), 1),
                            "serif_size_nm": round(max(0.0, min(max_serif, best_rec["serif_size_nm"] + rng.uniform(-42, 42) * scale)), 1),
                            "serif_offset_nm": round(max(-20.0 * cd_scale, min(85.0 * cd_scale, best_rec["serif_offset_nm"] + rng.uniform(-18, 18) * scale)), 1),
                            "mousebite_size_nm": round(max(0.0, min(max_mb, best_rec["mousebite_size_nm"] + rng.uniform(-34, 34) * scale)), 1),
                            "mousebite_offset_nm": round(max(-15.0 * cd_scale, min(65.0 * cd_scale, best_rec["mousebite_offset_nm"] + rng.uniform(-14, 14) * scale)), 1),
                        })

                cand_payload = [
                    {"id": f"w{wave}_c{ci}", "rects": _apply_simple_opc(lay, rc, mask_optics), "evaluate_corners": False}
                    for ci, rc in enumerate(cands_rec)
                ]
                resp = _run_slitho_batch(lay, mask_optics, cand_payload, omp_threads=omp_threads)
                evals_done += len(resp.get("results", []))
                improved_this_wave = False
                for ci, res in enumerate(resp["results"]):
                    sc = _score_contours_symmetric(lay, res.get("contours_nom_nm") or [])
                    if wave == 0 and ci == 0:
                        base_score = sc
                    if sc < best_score - 0.05:
                        best_score = sc
                        best_rec = dict(cands_rec[ci])
                        improved_this_wave = True

                if improved_this_wave:
                    stale_waves = 0
                else:
                    stale_waves += 1

                # Mid-mask live checkpoint every 10 waves so UI sees progress on long sweeps
                if (wave + 1) % 10 == 0:
                    item.update({
                        "base_epe_score": base_score,
                        "opt_epe_score": best_score,
                        "gain_pct": _safe_pct_reduction(base_score, best_score),
                        "best_recipe": best_rec,
                        "total_evals": evals_done,
                        "runtime_sec": round(time.time() - tm0, 2),
                    })
                    state["elapsed_sec"] = round(time.time() - t0, 1)
                    _write_outputs(bdir, state)

                if wave >= 4 and stale_waves >= early_stop_patience:
                    early_stopped = True
                    break

                # Polite inter-wave yield so other lab members can acquire shared floating licenses smoothly
                if yield_pause_sec > 0 and wave + 1 < iterations:
                    time.sleep(yield_pause_sec)

            if evals_done == 0:
                item["status"] = "stopped" if stopped_by_user else "pending"
                item["runtime_sec"] = round(time.time() - tm0, 2)
            else:
                # Final S-Litho verification + GDS export on the server (even if stopped/budgeted mid-mask, saves best found!)
                safe_lid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(lay.get("id", f"mask_{idx}"))).strip("_")[:64] or f"mask_{idx}"
                gds_out = str(bdir / f"{safe_lid}_opt.gds")
                _run_slitho_batch(
                    lay,
                    mask_optics,
                    [{"id": "final", "rects": _apply_simple_opc(lay, best_rec, mask_optics), "evaluate_corners": True, "export_gds_path": gds_out}],
                    omp_threads=omp_threads,
                )
                evals_done += 1
                gain = _safe_pct_reduction(base_score, best_score)
                item.update({
                    "status": "done",
                    "base_epe_score": base_score,
                    "opt_epe_score": best_score,
                    "gain_pct": gain,
                    "best_recipe": best_rec,
                    "total_evals": evals_done,
                    "early_stopped": early_stopped,
                    "runtime_sec": round(time.time() - tm0, 2),
                    "gds_path": gds_out,
                    "error": "",
                })
        except Exception as exc:
            item["status"] = "failed"
            item["error"] = str(exc)[:240]
            item["runtime_sec"] = round(time.time() - tm0, 2)

        state["elapsed_sec"] = round(time.time() - t0, 1)
        _write_outputs(bdir, state)

        if stopped_by_user:
            state["status"] = "stopped"
            break
        if budget_hit:
            state["status"] = "budget_reached"
            break

    if state["status"] == "running":
        state["status"] = "completed"
    state["elapsed_sec"] = round(time.time() - t0, 1)
    _write_outputs(bdir, state)


if __name__ == "__main__":
    main()
