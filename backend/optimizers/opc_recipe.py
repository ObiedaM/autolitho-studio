"""Parametric OPC Mask Synthesizer (Serifs, Hammerheads, Mousebites, Edge Bias, SRAFs).

Maps a compact, physically interpretable 9-parameter OPC recipe directly onto
manufacturable Manhattan rectangles compatible with both Synopsys S-Litho and
the local Fourier optical engine.
"""

from __future__ import annotations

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


def _group_main_rects(pos_rects: List[RectFeature]) -> Tuple[List[int], Dict[Tuple[int, int], float], float]:
    """Partition positive main target rectangles into electrical connectivity nets (8-touching BFS).

    Returns (group_id_per_rect, pair_min_gap_nm, global_min_inter_gap_nm).
    """
    n = len(pos_rects)
    if n == 0:
        return [], {}, 1e9
    boxes = [_rect_box(r) for r in pos_rects]
    groups = [-1] * n
    gid = 0
    for i in range(n):
        if groups[i] != -1:
            continue
        queue = [i]
        groups[i] = gid
        while queue:
            u = queue.pop()
            bu = boxes[u]
            for v in range(n):
                if groups[v] != -1:
                    continue
                if _box_gap(bu, boxes[v]) <= 1.0:
                    groups[v] = gid
                    queue.append(v)
        gid += 1

    pair_gap: Dict[Tuple[int, int], float] = {}
    global_min_gap = 1e9
    for i in range(n):
        for j in range(i + 1, n):
            gi, gj = groups[i], groups[j]
            if gi == gj:
                continue
            d = _box_gap(boxes[i], boxes[j])
            key = (min(gi, gj), max(gi, gj))
            if d < pair_gap.get(key, 1e9):
                pair_gap[key] = d
            if d < global_min_gap:
                global_min_gap = d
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
    groups, pair_gap, global_min_gap = _group_main_rects(pos_targets)

    rayleigh_nm = 0.5 * float(layout.wavelength_nm) / max(float(layout.na), 0.05)

    # MRC Rule 1: Cap positive uniform bias so distinct electrical nets keep exact Euclidean chrome-to-chrome spacing
    # (solves both axis-aligned and diagonal corner-to-corner shrinkage exactly!)
    bias = recipe.edge_bias_nm
    if enforce_mrc and global_min_gap < 1e8 and bias > 0.0:
        max_safe_bias = bias
        for i in range(len(pos_boxes)):
            for j in range(i + 1, len(pos_boxes)):
                gi, gj = groups[i], groups[j]
                if gi == gj:
                    continue
                pgap = pair_gap.get((min(gi, gj), max(gi, gj)), global_min_gap)
                req_space = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                b_lim = _max_safe_bias_for_pair(pos_boxes[i], pos_boxes[j], req_space)
                if b_lim < max_safe_bias:
                    max_safe_bias = b_lim
        bias = min(bias, round(max_safe_bias, 2))

    # 1. Biased main features (24 nm floor for DUV/193i; min(24 nm, target CD) preserves sub-24 nm EUV features at bias=0)
    main_pos_entries: List[Tuple[int, Tuple[float, float, float, float]]] = []
    pos_i = 0
    for idx, r in enumerate(layout.rects):
        w = max(min(24.0, r.width), r.width + 2.0 * bias)
        h = max(min(24.0, r.height), r.height + 2.0 * bias)
        feat = RectFeature(
            name=f"main{idx}",
            cx=r.cx,
            cy=r.cy,
            width=round(w, 2),
            height=round(h, 2),
            polarity=r.polarity,
            role="main",
        )
        rects.append(feat)
        if r.polarity > 0:
            main_pos_entries.append((groups[pos_i], _rect_box(feat)))
            pos_i += 1

    def _owner_group(px: float, py: float) -> int:
        if not pos_boxes:
            return -1
        pbox = (px, py, px, py)
        best_i = min(range(len(pos_boxes)), key=lambda i_: _box_gap(pbox, pos_boxes[i_]))
        return groups[best_i]

    placed_assists: List[Tuple[int, Tuple[float, float, float, float]]] = []

    def _mrc_safe_assist(
        cx: float, cy: float, w: float, h: float,
        owner_gid: int, anchor_x: float, anchor_y: float,
    ) -> Optional[Tuple[float, float, float, float]]:
        box: Optional[Tuple[float, float, float, float]] = (
            cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h
        )
        if not enforce_mrc or owner_gid < 0 or global_min_gap >= 1e8:
            return box
        # Check clearance against all biased main features of OTHER electrical nets
        for other_gid, obox in main_pos_entries:
            if other_gid == owner_gid or box is None:
                continue
            pgap = pair_gap.get((min(owner_gid, other_gid), max(owner_gid, other_gid)), global_min_gap)
            req_space = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
            box = _clip_box_away_from_obstacle(box, obox, req_space, anchor_x, anchor_y)
        # Check clearance against already-placed assist features of OTHER electrical nets (no serif-to-serif kiss!)
        for other_gid, abox in placed_assists:
            if other_gid == owner_gid or box is None:
                continue
            pgap = pair_gap.get((min(owner_gid, other_gid), max(owner_gid, other_gid)), global_min_gap)
            req_space = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
            box = _clip_box_away_from_obstacle(box, abox, req_space, anchor_x, anchor_y)
        # MRC Rule 2b (Parent Attachment): serifs & hammerheads MUST remain physically connected to their own
        # parent main net (never detach into floating chrome islands that could print as rogue defects!)
        if box is not None:
            touches_owner = any(
                _box_gap(box, obox) <= 0.5 for og, obox in main_pos_entries if og == owner_gid
            )
            if not touches_owner:
                return None
        return box

    # 2. Outer corner serifs (compensate corner rounding; MRC-clipped away from neighboring nets)
    if recipe.serif_size_nm >= 12.0 and layout.outer_corners:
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
            placed_assists.append((ogid, safe_box))

    # 3. Line-end hammerheads (compensate line-end pullback; MRC-clipped away from neighboring nets)
    if (recipe.hammerhead_ext_nm >= 8.0 or recipe.hammerhead_flare_nm >= 10.0) and layout.line_ends:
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
            placed_assists.append((ogid, safe_box))

    # 4. Sub-resolution Assist Features (SRAFs / scattering bars -> reduce PVBand!)
    # MRC Rule 3: Cap SRAF width <= 0.58 * Rayleigh half-pitch (prevents false SRAF printing!)
    # and maintain >= max(28nm, 0.55 * Rayleigh) clearance from all main & serif chrome.
    if recipe.sraf_width_nm >= 12.0 and layout.sraf_slots:
        sw = min(recipe.sraf_width_nm, max(24.0, 0.58 * rayleigh_nm)) if enforce_mrc else recipe.sraf_width_nm
        shift = recipe.sraf_shift_nm
        sraf_clear = max(28.0, 0.55 * rayleigh_nm)
        for idx, (sx, sy, slot_w, slot_h) in enumerate(layout.sraf_slots):
            if slot_h >= slot_w:
                sign_x = 1.0 if sx >= 0 else -1.0
                scx, scy, cw, ch = sx + sign_x * shift, sy, sw, slot_h
            else:
                sign_y = 1.0 if sy >= 0 else -1.0
                scx, scy, cw, ch = sx, sy + sign_y * shift, slot_w, sw
            sbox: Optional[Tuple[float, float, float, float]] = (
                scx - 0.5 * cw, scy - 0.5 * ch, scx + 0.5 * cw, scy + 0.5 * ch
            )
            if enforce_mrc:
                # Reject SRAF if it intrudes within sraf_clear of ANY main or assist polygon
                too_close = any(_box_gap(sbox, ob) < sraf_clear for _, ob in main_pos_entries) or any(
                    _box_gap(sbox, ab) < sraf_clear for _, ab in placed_assists
                )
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
