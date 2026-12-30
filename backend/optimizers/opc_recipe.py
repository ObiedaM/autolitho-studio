"""Parametric OPC Mask Synthesizer (Serifs, Hammerheads, Mousebites, Edge Bias, SRAFs).

Maps a compact, physically interpretable 9-parameter OPC recipe directly onto
manufacturable Manhattan rectangles compatible with both Synopsys S-Litho and
the local Fourier optical engine.
"""

from __future__ import annotations

from bisect import bisect_right
import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..layouts.library import LayoutSpec, RectFeature


# (min_val, max_val) physical MRC-safe bounds in nm
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "edge_bias_nm": (-90.0, 120.0),          # Global uniform edge growth/shrink per side
    "serif_size_nm": (0.0, 280.0),           # Outer corner serif square width/height
    "serif_offset_nm": (-40.0, 130.0),       # Outward diagonal shift of outer serifs
    "hammerhead_ext_nm": (0.0, 220.0),       # Line-end pullback extension
    "hammerhead_flare_nm": (0.0, 160.0),     # Extra lateral flare width on each side of line-end cap
    "mousebite_size_nm": (0.0, 240.0),       # Inner concave corner cutout (clear polarity=-1)
    "mousebite_offset_nm": (-60.0, 100.0),   # Shift of mousebite into inner corner
    "sraf_width_nm": (0.0, 145.0),           # Sub-resolution assist feature bar width (0 = disabled)
    "sraf_shift_nm": (-120.0, 160.0),        # Outward spacing shift for SRAFs
}

PARAM_NAMES: List[str] = list(PARAM_BOUNDS.keys())


@dataclass
class OPCRecipe:
    edge_bias_nm: float = 0.0
    serif_size_nm: float = 0.0
    serif_offset_nm: float = 20.0
    hammerhead_ext_nm: float = 0.0
    hammerhead_flare_nm: float = 0.0
    mousebite_size_nm: float = 0.0
    mousebite_offset_nm: float = 0.0
    sraf_width_nm: float = 0.0
    sraf_shift_nm: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {k: round(float(v), 2) for k, v in asdict(self).items()}

    def to_vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in PARAM_NAMES], dtype=np.float64)

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "OPCRecipe":
        kwargs: Dict[str, float] = {}
        for i, name in enumerate(PARAM_NAMES):
            lo, hi = PARAM_BOUNDS[name]
            raw_v = float(vec[i])
            if not math.isfinite(raw_v):
                raw_v = 0.0
            val = float(np.clip(raw_v, lo, hi))
            # Snap tiny sub-MRC features cleanly to 0 (prevents unprintable slivers while supporting 193i & 405nm scales)
            if name in ("serif_size_nm", "mousebite_size_nm", "sraf_width_nm") and val < 12.0:
                val = 0.0
            if name == "hammerhead_ext_nm" and val < 8.0:
                val = 0.0
            kwargs[name] = round(val, 2)
        return cls(**kwargs)

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "OPCRecipe":
        vals: List[float] = []
        for k in PARAM_NAMES:
            try:
                fv = float(d.get(k, 0.0))
            except (TypeError, ValueError):
                fv = 0.0
            vals.append(fv if math.isfinite(fv) else 0.0)
        vec = np.array(vals, dtype=np.float64)
        return cls.from_vector(vec)


def _rect_box(r: RectFeature) -> Tuple[float, float, float, float]:
    hw = 0.5 * r.width
    hh = 0.5 * r.height
    return (r.cx - hw, r.cy - hh, r.cx + hw, r.cy + hh)


def _box_gap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    gx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    gy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(gx, gy)


def _max_safe_bias_for_pair(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    req_space: float,
) -> float:
    """Exact closed-form maximum uniform per-side bias b >= 0 preserving Euclidean gap(a+b, b+b) >= req_space.

    Handles both axis-aligned gaps (shrink rate 2b) and diagonal corner-to-corner gaps (shrink rate up to 2*sqrt(2)*b).
    """
    gx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    gy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    d0 = math.hypot(gx, gy)
    if d0 <= req_space:
        return 0.0
    g_max = max(gx, gy)
    g_min = min(gx, gy)
    # Case 1: One axis collapses to 0 before gap hits req_space -> remaining axis alone sustains req_space
    if g_max - g_min >= req_space:
        return max(0.0, 0.5 * (g_max - req_space))
    # Case 2: Both axes remain positive at gap == req_space -> solve (gx - s)^2 + (gy - s)^2 = req_space^2
    disc = max(0.0, 2.0 * req_space * req_space - (gx - gy) * (gx - gy))
    s = 0.5 * ((gx + gy) - math.sqrt(disc))
    return max(0.0, 0.5 * s)


def _choose_sweep_axis(boxes: List[Tuple[float, float, float, float]]) -> Tuple[int, int, int, int]:
    """Choose X or Y sweep axis with smaller normalized box extent for tight interval pruning."""
    n = len(boxes)
    if n <= 1:
        return (0, 2, 1, 3)
    min_x = min(b[0] for b in boxes)
    max_x = max(b[2] for b in boxes)
    min_y = min(b[1] for b in boxes)
    max_y = max(b[3] for b in boxes)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    mean_wx = sum(b[2] - b[0] for b in boxes) / (n * span_x)
    mean_wy = sum(b[3] - b[1] for b in boxes) / (n * span_y)
    return (0, 2, 1, 3) if mean_wx <= mean_wy else (1, 3, 0, 2)


class _SpatialBoxGrid:
    """Exact 2D uniform spatial hash index for O(1)-amortized axis-aligned box proximity queries."""

    __slots__ = ("inv_cell", "cells", "entries")

    def __init__(self, cell_size: float):
        self.inv_cell = 1.0 / max(float(cell_size), 1.0)
        self.cells: Dict[Tuple[int, int], List[int]] = {}
        self.entries: List[Tuple[int, Tuple[float, float, float, float]]] = []

    def add(self, gid: int, box: Tuple[float, float, float, float]) -> int:
        idx = len(self.entries)
        self.entries.append((gid, box))
        inv = self.inv_cell
        ix0 = math.floor(box[0] * inv)
        iy0 = math.floor(box[1] * inv)
        ix1 = math.floor(box[2] * inv)
        iy1 = math.floor(box[3] * inv)
        cells = self.cells
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                key = (ix, iy)
                bucket = cells.get(key)
                if bucket is None:
                    cells[key] = [idx]
                else:
                    bucket.append(idx)
        return idx

    def query_indices(self, box: Tuple[float, float, float, float], radius: float) -> List[int]:
        """Return sorted original indices of all boxes within `radius` of `box` (exact superset)."""
        if not self.entries:
            return []
        inv = self.inv_cell
        ix0 = math.floor((box[0] - radius) * inv)
        iy0 = math.floor((box[1] - radius) * inv)
        ix1 = math.floor((box[2] + radius) * inv)
        iy1 = math.floor((box[3] + radius) * inv)
        cells = self.cells
        if ix0 == ix1 and iy0 == iy1:
            bucket = cells.get((ix0, iy0))
            return list(bucket) if bucket else []
        seen = set()
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                bucket = cells.get((ix, iy))
                if bucket:
                    seen.update(bucket)
        if len(seen) <= 1:
            return list(seen)
        return sorted(seen)


def _group_main_rects(
    pos_rects: List[RectFeature],
    max_gap: Optional[float] = None,
) -> Tuple[List[int], Dict[Tuple[int, int], float], float]:
    """Partition positive main target rectangles into electrical connectivity nets (8-touching sweep + DSU).

    Uses O(M log M) sorted sweep-line pruning instead of O(M^2) brute-force scanning while preserving
    100% exact Euclidean connectivity and inter-net gap geometry.
    When `max_gap` is given, only pairs within `max_gap` are recorded in `pair_gap` (sufficient whenever
    MRC clamps `req_space <= max_req_space` with `max_gap >= 1.25 * max_req_space`).

    Returns (group_id_per_rect, pair_min_gap_nm, global_min_inter_gap_nm).
    """
    n = len(pos_rects)
    if n == 0:
        return [], {}, 1e9
    boxes = [_rect_box(r) for r in pos_rects]
    if n == 1:
        return [0], {}, 1e9

    lo_i, hi_i, olo_i, ohi_i = _choose_sweep_axis(boxes)
    order = sorted(range(n), key=lambda idx: boxes[idx][lo_i])

    # 1. Exact 8-touching connectivity (Euclidean gap <= 1.0 nm) via sweep-line + Disjoint Set Union
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a_idx in range(n):
        i = order[a_idx]
        bi = boxes[i]
        a_hi = bi[hi_i]
        a_olo = bi[olo_i]
        a_ohi = bi[ohi_i]
        lim = a_hi + 1.0
        for b_idx in range(a_idx + 1, n):
            j = order[b_idx]
            bj = boxes[j]
            b_lo = bj[lo_i]
            if b_lo > lim:
                break
            b_olo = bj[olo_i]
            b_ohi = bj[ohi_i]
            if b_olo > a_ohi + 1.0 or a_olo > b_ohi + 1.0:
                continue
            g1 = b_lo - a_hi if b_lo > a_hi else 0.0
            g2 = (b_olo - a_ohi) if b_olo > a_ohi else ((a_olo - b_ohi) if a_olo > b_ohi else 0.0)
            if g1 * g1 + g2 * g2 <= 1.0:
                ri = _find(i)
                rj = _find(j)
                if ri != rj:
                    parent[rj] = ri

    # Relabel DSU roots in ascending index order (matches original BFS group IDs 0..G-1)
    root_map: Dict[int, int] = {}
    groups = [0] * n
    gid = 0
    for i in range(n):
        r = _find(i)
        mg = root_map.get(r)
        if mg is None:
            mg = gid
            root_map[r] = mg
            gid += 1
        groups[i] = mg

    if gid <= 1:
        return groups, {}, 1e9

    # 2. Inter-net pairwise minimum Euclidean gaps
    pair_gap: Dict[Tuple[int, int], float] = {}
    global_min_gap = 1e9

    if max_gap is not None:
        cutoff = float(max_gap)
        for a_idx in range(n):
            i = order[a_idx]
            bi = boxes[i]
            gi = groups[i]
            a_hi = bi[hi_i]
            a_olo = bi[olo_i]
            a_ohi = bi[ohi_i]
            lim = a_hi + cutoff
            for b_idx in range(a_idx + 1, n):
                j = order[b_idx]
                bj = boxes[j]
                b_lo = bj[lo_i]
                if b_lo > lim:
                    break
                gj = groups[j]
                if gi == gj:
                    continue
                b_olo = bj[olo_i]
                b_ohi = bj[ohi_i]
                if b_olo > a_ohi + cutoff or a_olo > b_ohi + cutoff:
                    continue
                g1 = b_lo - a_hi if b_lo > a_hi else 0.0
                g2 = (b_olo - a_ohi) if b_olo > a_ohi else ((a_olo - b_ohi) if a_olo > b_ohi else 0.0)
                d = math.hypot(g1, g2)
                if d <= cutoff:
                    key = (gi, gj) if gi < gj else (gj, gi)
                    prev = pair_gap.get(key)
                    if prev is None or d < prev:
                        pair_gap[key] = d
                    if d < global_min_gap:
                        global_min_gap = d
        return groups, pair_gap, global_min_gap

    # Full pairwise inter-net gaps (backward-compatible API when max_gap is None)
    if n <= 32:
        for i in range(n):
            bi = boxes[i]
            gi = groups[i]
            for j in range(i + 1, n):
                gj = groups[j]
                if gi == gj:
                    continue
                d = _box_gap(bi, boxes[j])
                key = (gi, gj) if gi < gj else (gj, gi)
                prev = pair_gap.get(key)
                if prev is None or d < prev:
                    pair_gap[key] = d
                if d < global_min_gap:
                    global_min_gap = d
    else:
        arr = np.asarray(boxes, dtype=np.float64)
        gx = np.maximum(0.0, np.maximum(arr[:, None, 0] - arr[None, :, 2], arr[None, :, 0] - arr[:, None, 2]))
        gy = np.maximum(0.0, np.maximum(arr[:, None, 1] - arr[None, :, 3], arr[None, :, 1] - arr[:, None, 3]))
        dist = np.hypot(gx, gy)
        grp_arr = np.asarray(groups, dtype=np.int32)
        diff_mask = grp_arr[:, None] != grp_arr[None, :]
        tri = np.triu(diff_mask, k=1)
        ii, jj = np.nonzero(tri)
        if ii.size > 0:
            ds = dist[ii, jj]
            global_min_gap = float(np.min(ds))
            for idx_k in range(ii.size):
                gi = groups[int(ii[idx_k])]
                gj = groups[int(jj[idx_k])]
                d = float(ds[idx_k])
                key = (gi, gj) if gi < gj else (gj, gi)
                prev = pair_gap.get(key)
                if prev is None or d < prev:
                    pair_gap[key] = d
    return groups, pair_gap, global_min_gap


def _clip_box_away_from_obstacle(
    box: Tuple[float, float, float, float],
    obs: Tuple[float, float, float, float],
    req_space: float,
    anchor_x: float,
    anchor_y: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Trim candidate assist box along the smallest intrusion axis so Euclidean gap to obs >= req_space.

    Returns clipped (x0, y0, x1, y1) or None if remaining width/height violates MRC min feature size (12 nm).
    """
    if _box_gap(box, obs) >= req_space - 1e-6:
        return box
    ax0, ay0, ax1, ay1 = box
    bx0, by0, bx1, by1 = obs

    # Compute forbidden inflation zone around obstacle
    fx0, fy0, fx1, fy1 = bx0 - req_space, by0 - req_space, bx1 + req_space, by1 + req_space

    # Evaluate the 4 axis-aligned push-out trims and keep the valid trim that retains the most area
    # while staying on the owner-anchor side of the obstacle.
    candidates: List[Tuple[float, Tuple[float, float, float, float]]] = []
    # Keep left of obstacle (ax1 <= fx0)
    if ax0 < fx0 and anchor_x <= 0.5 * (bx0 + bx1):
        cand = (ax0, ay0, min(ax1, fx0), ay1)
        if cand[2] - cand[0] >= 12.0 and cand[3] - cand[1] >= 12.0:
            candidates.append(((cand[2] - cand[0]) * (cand[3] - cand[1]), cand))
    # Keep right of obstacle (ax0 >= fx1)
    if ax1 > fx1 and anchor_x >= 0.5 * (bx0 + bx1):
        cand = (max(ax0, fx1), ay0, ax1, ay1)
        if cand[2] - cand[0] >= 12.0 and cand[3] - cand[1] >= 12.0:
            candidates.append(((cand[2] - cand[0]) * (cand[3] - cand[1]), cand))
    # Keep below obstacle (ay1 <= fy0)
    if ay0 < fy0 and anchor_y <= 0.5 * (by0 + by1):
        cand = (ax0, ay0, ax1, min(ay1, fy0))
        if cand[2] - cand[0] >= 12.0 and cand[3] - cand[1] >= 12.0:
            candidates.append(((cand[2] - cand[0]) * (cand[3] - cand[1]), cand))
    # Keep above obstacle (ay0 >= fy1)
    if ay1 > fy1 and anchor_y >= 0.5 * (by0 + by1):
        cand = (ax0, max(ay0, fy1), ax1, ay1)
        if cand[2] - cand[0] >= 12.0 and cand[3] - cand[1] >= 12.0:
            candidates.append(((cand[2] - cand[0]) * (cand[3] - cand[1]), cand))

    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    return candidates[0][1]


def apply_opc_recipe(layout: LayoutSpec, recipe: OPCRecipe, enforce_mrc: bool = True) -> List[RectFeature]:
    """Generate an MRC-compliant OPC-corrected mask rectangle list from a target LayoutSpec + OPCRecipe.

    Enforces industrial Mask Rule Check (MRC) safety guards (SPIE Photomask / ICCAD 2013):
      1. Inter-net edge bias cap: prevents uniform positive bias from collapsing inter-wire gaps.
      2. Inter-net serif & hammerhead clearance: clips or suppresses outer assist features that
         intrude within minimum MRC mask space of an adjacent separate electrical net (stops
         line-end-to-wire short-circuit bridging such as ICCAD M1_test4).
      3. SRAF printability & clearance guard: caps SRAF width <= 0.58 * Rayleigh half-pitch so
         assist bars stay strictly sub-resolution and never bridge onto main wires.
      4. Minimum chrome width floor (min(24 nm, target CD) main — EUV-safe; 12 nm assist) & bias-tracked open mousebites.
    """
    rects: List[RectFeature] = []
    pos_targets = [r for r in layout.rects if r.polarity > 0]
    pos_boxes = [_rect_box(r) for r in pos_targets]
    n_pos = len(pos_boxes)

    rayleigh_nm = 0.5 * float(layout.wavelength_nm) / max(float(layout.na), 0.05)
    max_req_space = max(28.0, 0.65 * rayleigh_nm)
    sraf_clear = max(28.0, 0.55 * rayleigh_nm)

    # Pairs with gap > 1.25 * max_req_space satisfy pgap * 0.80 > max_req_space, so req_space clamps to max_req_space.
    groups, pair_gap, _ = _group_main_rects(pos_targets, max_gap=1.25 * max_req_space + 1e-6)
    num_groups = (max(groups) + 1) if groups else 0
    has_multi_nets = num_groups >= 2

    def _req_space(g1: int, g2: int) -> float:
        key = (g1, g2) if g1 < g2 else (g2, g1)
        pgap = pair_gap.get(key)
        return min(pgap * 0.80, max_req_space) if pgap is not None else max_req_space

    lo_i, hi_i, olo_i, ohi_i = _choose_sweep_axis(pos_boxes)
    order = sorted(range(n_pos), key=lambda idx: pos_boxes[idx][lo_i]) if n_pos > 0 else []

    # MRC Rule 1: Cap positive uniform bias so distinct electrical nets keep exact Euclidean chrome-to-chrome spacing
    # (solves both axis-aligned and diagonal corner-to-corner shrinkage exactly via O(M log M) sweep-line pruning!)
    bias = recipe.edge_bias_nm
    if enforce_mrc and has_multi_nets and bias > 0.0:
        max_safe_bias = bias
        for a_idx in range(n_pos):
            i = order[a_idx]
            bi = pos_boxes[i]
            gi = groups[i]
            a_hi = bi[hi_i]
            a_olo = bi[olo_i]
            a_ohi = bi[ohi_i]
            reach = max_req_space + 2.0 * max_safe_bias
            lim = a_hi + reach
            for b_idx in range(a_idx + 1, n_pos):
                j = order[b_idx]
                bj = pos_boxes[j]
                if bj[lo_i] > lim:
                    break
                gj = groups[j]
                if gi == gj:
                    continue
                if bj[olo_i] > a_ohi + reach or a_olo > bj[ohi_i] + reach:
                    continue
                b_lim = _max_safe_bias_for_pair(bi, bj, _req_space(gi, gj))
                if b_lim < max_safe_bias:
                    max_safe_bias = b_lim
                    reach = max_req_space + 2.0 * max_safe_bias
                    lim = a_hi + reach
                    if max_safe_bias <= 0.0:
                        break
            if max_safe_bias <= 0.0:
                break
        bias = min(bias, round(max_safe_bias, 2))

    # 1. Biased main features (24 nm floor for DUV/193i; min(24 nm, target CD) preserves sub-24 nm EUV features at bias=0)
    has_serifs = recipe.serif_size_nm >= 12.0 and bool(layout.outer_corners)
    has_hammers = (recipe.hammerhead_ext_nm >= 8.0 or recipe.hammerhead_flare_nm >= 10.0) and bool(layout.line_ends)
    has_srafs = recipe.sraf_width_nm >= 12.0 and bool(layout.sraf_slots)
    has_any_assists = has_serifs or has_hammers or has_srafs

    main_entries: List[Tuple[int, Tuple[float, float, float, float]]] = []
    main_by_group: Dict[int, List[Tuple[float, float, float, float]]] = {}
    pos_i = 0
    for idx, r in enumerate(layout.rects):
        w = round(max(min(24.0, r.width), r.width + 2.0 * bias), 2)
        h = round(max(min(24.0, r.height), r.height + 2.0 * bias), 2)
        feat = RectFeature(
            name=f"main{idx}",
            cx=r.cx,
            cy=r.cy,
            width=w,
            height=h,
            polarity=r.polarity,
            role="main",
        )
        rects.append(feat)
        if r.polarity > 0:
            if has_any_assists and enforce_mrc:
                gid_i = groups[pos_i]
                hw = 0.5 * w
                hh = 0.5 * h
                fbox = (r.cx - hw, r.cy - hh, r.cx + hw, r.cy + hh)
                main_entries.append((gid_i, fbox))
                if has_multi_nets:
                    main_by_group.setdefault(gid_i, []).append(fbox)
            pos_i += 1

    # Build lightweight sorted-interval index on biased main boxes (zero grid-cell allocation overhead!)
    # and dynamic assist grid ONLY when assists/SRAFs are actually active.
    main_order: List[int] = []
    main_sorted_lo: List[float] = []
    main_prefix_max_hi: List[float] = []
    assist_grid: Optional[_SpatialBoxGrid] = None
    placed_assists: List[Tuple[int, Tuple[float, float, float, float]]] = []

    if has_any_assists and enforce_mrc and main_entries:
        main_order = sorted(range(len(main_entries)), key=lambda idx: main_entries[idx][1][lo_i])
        main_sorted_lo = [main_entries[idx][1][lo_i] for idx in main_order]
        cur_mhi = -1e18
        for idx in main_order:
            hv = main_entries[idx][1][hi_i]
            if hv > cur_mhi:
                cur_mhi = hv
            main_prefix_max_hi.append(cur_mhi)
        if len(layout.outer_corners) + len(layout.line_ends) > 24:
            span_x = max(b[2] for b in pos_boxes) - min(b[0] for b in pos_boxes)
            span_y = max(b[3] for b in pos_boxes) - min(b[1] for b in pos_boxes)
            cell_size = max(128.0, 2.0 * max(max_req_space, sraf_clear), max(span_x, span_y, 1.0) / 20.0)
            assist_grid = _SpatialBoxGrid(cell_size)

    def _query_main_indices(qbox: Tuple[float, float, float, float], radius: float) -> List[int]:
        """Return sorted original indices of biased main boxes within `radius` of `qbox` along both axes."""
        if not main_order:
            return []
        q_lo = qbox[lo_i] - radius
        q_hi = qbox[hi_i] + radius
        q_olo = qbox[olo_i] - radius
        q_ohi = qbox[ohi_i] + radius
        end_pos = bisect_right(main_sorted_lo, q_hi)
        hits: List[int] = []
        k = end_pos - 1
        while k >= 0:
            if main_prefix_max_hi[k] < q_lo:
                break
            orig_i = main_order[k]
            b = main_entries[orig_i][1]
            if b[hi_i] >= q_lo and b[ohi_i] >= q_olo and b[olo_i] <= q_ohi:
                hits.append(orig_i)
            k -= 1
        if len(hits) > 1:
            hits.sort()
        return hits

    # Sorted-axis + prefix-max index for exact O(log M) _owner_group lookup (built only when serifs/hammerheads exist)
    sorted_lo: List[float] = []
    prefix_max_hi: List[float] = []
    if (has_serifs or has_hammers) and n_pos > 0:
        sorted_lo = [pos_boxes[i][lo_i] for i in order]
        cur_max_hi = -1e18
        for i in order:
            hi_v = pos_boxes[i][hi_i]
            if hi_v > cur_max_hi:
                cur_max_hi = hi_v
            prefix_max_hi.append(cur_max_hi)

    def _owner_group(px: float, py: float) -> int:
        if n_pos == 0:
            return -1
        p_main = px if lo_i == 0 else py
        pos = bisect_right(sorted_lo, p_main)
        best_d = 1e18
        best_i = 0
        k = pos - 1
        while k >= 0:
            if prefix_max_hi[k] < p_main - best_d - 1e-12:
                break
            orig_i = order[k]
            b = pos_boxes[orig_i]
            if b[hi_i] >= p_main - best_d - 1e-12:
                gx = (b[0] - px) if px < b[0] else ((px - b[2]) if px > b[2] else 0.0)
                gy = (b[1] - py) if py < b[1] else ((py - b[3]) if py > b[3] else 0.0)
                d = math.hypot(gx, gy)
                if d < best_d - 1e-12 or (abs(d - best_d) <= 1e-12 and orig_i < best_i):
                    best_d = d
                    best_i = orig_i
            k -= 1
        k = pos
        while k < n_pos:
            if sorted_lo[k] > p_main + best_d + 1e-12:
                break
            orig_i = order[k]
            b = pos_boxes[orig_i]
            gx = (b[0] - px) if px < b[0] else ((px - b[2]) if px > b[2] else 0.0)
            gy = (b[1] - py) if py < b[1] else ((py - b[3]) if py > b[3] else 0.0)
            d = math.hypot(gx, gy)
            if d < best_d - 1e-12 or (abs(d - best_d) <= 1e-12 and orig_i < best_i):
                best_d = d
                best_i = orig_i
            k += 1
        return groups[best_i]

    def _mrc_safe_assist(
        cx: float, cy: float, w: float, h: float,
        owner_gid: int, anchor_x: float, anchor_y: float,
    ) -> Optional[Tuple[float, float, float, float]]:
        box: Optional[Tuple[float, float, float, float]] = (
            cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h
        )
        if not enforce_mrc or owner_gid < 0 or not has_multi_nets:
            return box
        query_radius = max_req_space + 1e-4
        # Check clearance against biased main features of OTHER electrical nets (in exact index order)
        for m_idx in _query_main_indices(box, query_radius):
            other_gid, obox = main_entries[m_idx]
            if other_gid == owner_gid:
                continue
            box = _clip_box_away_from_obstacle(box, obox, _req_space(owner_gid, other_gid), anchor_x, anchor_y)
            if box is None:
                return None
        # Check clearance against already-placed assist features of OTHER electrical nets (no serif-to-serif kiss!)
        if assist_grid is not None:
            assist_entries = assist_grid.entries
            for a_idx in assist_grid.query_indices(box, query_radius):
                other_gid, abox = assist_entries[a_idx]
                if other_gid == owner_gid:
                    continue
                box = _clip_box_away_from_obstacle(box, abox, _req_space(owner_gid, other_gid), anchor_x, anchor_y)
                if box is None:
                    return None
        else:
            for other_gid, abox in placed_assists:
                if other_gid == owner_gid:
                    continue
                if (
                    abox[0] > box[2] + query_radius or box[0] > abox[2] + query_radius
                    or abox[1] > box[3] + query_radius or box[1] > abox[3] + query_radius
                ):
                    continue
                box = _clip_box_away_from_obstacle(box, abox, _req_space(owner_gid, other_gid), anchor_x, anchor_y)
                if box is None:
                    return None
        # MRC Rule 2b (Parent Attachment): serifs & hammerheads MUST remain physically connected to their own
        # parent main net (never detach into floating chrome islands that could print as rogue defects!)
        owner_boxes = main_by_group.get(owner_gid, ())
        if not any(_box_gap(box, obox) <= 0.5 for obox in owner_boxes):
            return None
        return box

    # 2. Outer corner serifs (compensate corner rounding; MRC-clipped away from neighboring nets)
    if has_serifs:
        s = recipe.serif_size_nm
        off = recipe.serif_offset_nm
        for idx, (cx, cy, sx, sy) in enumerate(layout.outer_corners):
            ogid = _owner_group(cx, cy)
            scx = cx + sx * (bias + off)
            scy = cy + sy * (bias + off)
            safe_box = _mrc_safe_assist(scx, scy, s, s, ogid, cx, cy)
            if safe_box is None:
                continue
            bx0, by0, bx1, by1 = safe_box
            rects.append(RectFeature(
                name=f"serif{idx}",
                cx=round(0.5 * (bx0 + bx1), 2),
                cy=round(0.5 * (by0 + by1), 2),
                width=round(bx1 - bx0, 2),
                height=round(by1 - by0, 2),
                polarity=1,
                role="serif",
            ))
            if enforce_mrc:
                if assist_grid is not None:
                    assist_grid.add(ogid, safe_box)
                else:
                    placed_assists.append((ogid, safe_box))

    # 3. Line-end hammerheads (compensate line-end pullback; MRC-clipped away from neighboring nets)
    if has_hammers:
        ext = max(0.0, recipe.hammerhead_ext_nm)
        flare = recipe.hammerhead_flare_nm
        for idx, (ex, ey, direction, span_w) in enumerate(layout.line_ends):
            ogid = _owner_group(ex, ey)
            cap_w = span_w + 2.0 * (bias + flare)
            cap_depth = ext + max(24.0, min(70.0, span_w * 0.25))
            if direction == "N":
                cx, cy, w, h = ex, ey + bias + ext - cap_depth / 2.0, cap_w, cap_depth
            elif direction == "S":
                cx, cy, w, h = ex, ey - bias - ext + cap_depth / 2.0, cap_w, cap_depth
            elif direction == "E":
                cx, cy, w, h = ex + bias + ext - cap_depth / 2.0, ey, cap_depth, cap_w
            else:  # "W"
                cx, cy, w, h = ex - bias - ext + cap_depth / 2.0, ey, cap_depth, cap_w
            safe_box = _mrc_safe_assist(cx, cy, max(24.0, w), max(24.0, h), ogid, ex, ey)
            if safe_box is None:
                continue
            bx0, by0, bx1, by1 = safe_box
            rects.append(RectFeature(
                name=f"hammer{idx}",
                cx=round(0.5 * (bx0 + bx1), 2),
                cy=round(0.5 * (by0 + by1), 2),
                width=round(bx1 - bx0, 2),
                height=round(by1 - by0, 2),
                polarity=1,
                role="hammerhead",
            ))
            if enforce_mrc:
                if assist_grid is not None:
                    assist_grid.add(ogid, safe_box)
                else:
                    placed_assists.append((ogid, safe_box))

    # 4. Sub-resolution Assist Features (SRAFs / scattering bars -> reduce PVBand!)
    # MRC Rule 3: Cap SRAF width <= 0.58 * Rayleigh half-pitch (prevents false SRAF printing!)
    # and maintain >= max(28nm, 0.55 * Rayleigh) clearance from all main & serif chrome.
    if has_srafs:
        sw = min(recipe.sraf_width_nm, max(24.0, 0.58 * rayleigh_nm)) if enforce_mrc else recipe.sraf_width_nm
        shift = recipe.sraf_shift_nm
        sraf_query_r = sraf_clear + 1e-4
        for idx, (sx, sy, slot_w, slot_h) in enumerate(layout.sraf_slots):
            if slot_h >= slot_w:
                sign_x = 1.0 if sx >= 0 else -1.0
                scx, scy, cw, ch = sx + sign_x * shift, sy, sw, slot_h
            else:
                sign_y = 1.0 if sy >= 0 else -1.0
                scx, scy, cw, ch = sx, sy + sign_y * shift, slot_w, sw
            sbox: Tuple[float, float, float, float] = (
                scx - 0.5 * cw, scy - 0.5 * ch, scx + 0.5 * cw, scy + 0.5 * ch
            )
            if enforce_mrc:
                # Reject SRAF if it intrudes within sraf_clear of ANY main or assist polygon
                too_close = any(
                    _box_gap(sbox, main_entries[m_idx][1]) < sraf_clear
                    for m_idx in _query_main_indices(sbox, sraf_query_r)
                )
                if not too_close:
                    if assist_grid is not None:
                        assist_entries = assist_grid.entries
                        too_close = any(
                            _box_gap(sbox, assist_entries[a_idx][1]) < sraf_clear
                            for a_idx in assist_grid.query_indices(sbox, sraf_query_r)
                        )
                    else:
                        too_close = any(_box_gap(sbox, ab) < sraf_clear for _, ab in placed_assists)
                if too_close:
                    continue
            rects.append(RectFeature(
                name=f"sraf{idx}",
                cx=round(scx, 2),
                cy=round(scy, 2),
                width=round(cw, 2),
                height=round(ch, 2),
                polarity=1,
                role="sraf",
            ))

    # 5. Inner concave corner mousebites (polarity = -1 clear cutout -> prevents inner corner fill-in)
    if recipe.mousebite_size_nm >= 12.0 and layout.inner_corners:
        mb = recipe.mousebite_size_nm
        # Clamp inward offset <= 0.30 * mb so mousebite always carves a wide open inner-corner notch
        # (opening >= 20% of mb -> never snaps into an enclosed chrome hole on mask or raster grid!)
        eff_moff = min(recipe.mousebite_offset_nm, 0.30 * mb)
        for idx, (ix, iy, sx, sy) in enumerate(layout.inner_corners):
            # Track edge_bias_nm so the cutout stays anchored to the biased inner corner vertex (ix + sx*bias, iy + sy*bias)
            rects.append(RectFeature(
                name=f"mbite{idx}",
                cx=round(ix + sx * (bias - eff_moff), 2),
                cy=round(iy + sy * (bias - eff_moff), 2),
                width=round(mb, 2),
                height=round(mb, 2),
                polarity=-1,
                role="mousebite",
            ))

    return rects
