"""Quantitative lithography verification metrics & spatial hotspot diagnostics.

Computes real industry-standard computational lithography metrics (OpenILT / ICCAD / Synopsys):
- L2 Error (pixel squared error and % of target silicon area)
- EPE (Edge Placement Error in nm: mean, max, P95, and spec violation count)
- PVBand (Process Variability Band across focus/dose corners in nm^2 and % of target area)
- Mask Complexity / MRC (feature count, perimeter ratio, min feature check)
- Automated Spatial Failure Mode Diagnosis (corner rounding, line-end pullback,
  inner-corner bridging, global CD bias, defocus sensitivity) to feed the AI agent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import ndimage


@dataclass
class Hotspot:
    kind: str           # BRIDGING_SHORT | PINCHING_OPEN | SRAF_PRINTING | NEAR_BRIDGE_MARGIN | CORNER_ROUNDING | LINE_END_PULLBACK | INNER_BRIDGING | HIGH_PVBAND | CD_BIAS
    severity: float     # 0..1 normalized severity
    x_nm: float
    y_nm: float
    error_nm: float
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LithoMetrics:
    l2_pixels: float
    l2_pct: float
    epe_mean_nm: float
    epe_max_nm: float
    epe_p95_nm: float
    epe_violations: int
    epe_spec_nm: float
    pvband_pixels: float
    pvband_area_nm2: float
    pvband_pct: float
    cd_bias_nm: float          # positive = over-printed (wafer larger than target), negative = under-printed
    mrc_shots: int
    mrc_penalty: float
    composite_score: float     # Lower is strictly better
    passed_spec: bool
    hotspots: List[Hotspot] = field(default_factory=list)
    engine_name: str = "local"
    runtime_sec: float = 0.0
    bridging_count: int = 0
    pinching_count: int = 0
    sraf_print_count: int = 0
    pw_topology_errors: int = 0
    topology_ok: bool = True
    min_wafer_clearance_nm: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["hotspots"] = [h.to_dict() for h in self.hotspots]
        return d


def safe_pct_reduction(base: float, opt: float) -> float:
    """Compute percentage reduction from base -> opt without zero-baseline blowup.

    Returns 0.0 when base <= 1e-6 (eliminates -1.95B% explosions and false +100% gains
    when e.g. baseline PVBand == 0.0%); otherwise round(100.0 * (base - opt) / base, 2).
    """
    b = float(base)
    o = float(opt)
    if b <= 1e-6:
        return 0.0
    return round(100.0 * (b - o) / b, 2)


def _extract_boundary_mask(binary: np.ndarray) -> np.ndarray:
    bw = binary >= 0.5
    eroded = ndimage.binary_erosion(bw, structure=np.ones((3, 3)))
    return bw & (~eroded)


_STRUCT8 = np.ones((3, 3), dtype=np.int32)


def _min_inter_net_clearance_nm(
    net_map: np.ndarray,
    n_nets: int,
    px_nm: float,
) -> Tuple[float, Optional[Tuple[float, float]]]:
    """Compute exact minimum Euclidean edge-to-edge clear space (nm) and midpoint (r, c) between any two nets 1..n_nets.

    Uses O(log2(n_nets)) bit-plane Euclidean Distance Transforms (100% mathematically exact for any K >= 2).
    """
    if n_nets < 2:
        return (float("inf"), None)
    n_bits = (n_nets - 1).bit_length()
    best_dist_px = float("inf")
    best_bit = -1
    best_rc_b: Optional[Tuple[int, int]] = None
    fg = net_map > 0
    net_zero = net_map - 1  # -1 on background, 0..n_nets-1 on foreground

    for bit in range(n_bits):
        mask_bit = 1 << bit
        s1 = fg & ((net_zero & mask_bit) != 0)
        s0 = fg & (~s1)
        if not np.any(s0) or not np.any(s1):
            continue
        d_px = ndimage.distance_transform_edt(~s0)
        d_s1 = np.where(s1, d_px, np.inf)
        flat_idx = int(np.argmin(d_s1))
        d_val = float(d_s1.ravel()[flat_idx])
        if d_val < best_dist_px:
            best_dist_px = d_val
            best_bit = bit
            best_rc_b = np.unravel_index(flat_idx, net_map.shape)

    if best_rc_b is None or not math.isfinite(best_dist_px):
        return (float("inf"), None)

    mask_bit = 1 << best_bit
    s1 = fg & ((net_zero & mask_bit) != 0)
    s0 = fg & (~s1)
    _, indices = ndimage.distance_transform_edt(~s0, return_indices=True)
    rb, cb = int(best_rc_b[0]), int(best_rc_b[1])
    ra, ca = int(indices[0, rb, cb]), int(indices[1, rb, cb])
    mid_rc = (0.5 * (ra + rb), 0.5 * (ca + cb))
    # Subtract 1.0 pixel (half-pixel on each net's boundary) to convert center-to-center distance to clear gap
    clearance_nm = max(0.0, (best_dist_px - 1.0) * px_nm)
    return clearance_nm, mid_rc


def _prepare_target_topology(t_bin: np.ndarray) -> Dict[str, Any]:
    """Precompute target connected components, halo, and enclosed holes once per evaluation."""
    t_bw = t_bin >= 0.5
    t_lbl, n_t = ndimage.label(t_bw, structure=_STRUCT8)
    t_counts = np.bincount(t_lbl.ravel(), minlength=n_t + 1)
    valid_t_ids: List[int] = []
    t_areas: Dict[int, int] = {}
    for tid in range(1, n_t + 1):
        area = int(t_counts[tid])
        if area >= 3:
            valid_t_ids.append(tid)
            t_areas[tid] = area

    t_halo = ndimage.binary_dilation(t_bw, structure=_STRUCT8, iterations=2) if valid_t_ids else t_bw

    inv_t_lbl, n_holes = ndimage.label(~t_bw)
    enclosed_holes: List[Tuple[int, int]] = []
    if n_holes > 0:
        border_holes = (
            set(inv_t_lbl[0, :].tolist())
            | set(inv_t_lbl[-1, :].tolist())
            | set(inv_t_lbl[:, 0].tolist())
            | set(inv_t_lbl[:, -1].tolist())
        )
        hole_counts = np.bincount(inv_t_lbl.ravel(), minlength=n_holes + 1)
        for hid in range(1, n_holes + 1):
            if hid in border_holes:
                continue
            h_area = int(hole_counts[hid])
            if h_area >= 12:
                enclosed_holes.append((hid, h_area))

    return {
        "t_bw": t_bw,
        "t_lbl": t_lbl,
        "n_t": n_t,
        "valid_t_ids": valid_t_ids,
        "valid_t_set": set(valid_t_ids),
        "t_areas": t_areas,
        "t_halo": t_halo,
        "inv_t_lbl": inv_t_lbl,
        "n_holes": n_holes,
        "enclosed_holes": enclosed_holes,
    }


def _analyze_wafer_corner(
    ctx: Dict[str, Any],
    w_bw: np.ndarray,
    window_nm: float,
    check_sraf_printing: bool = True,
    compute_clearance: bool = True,
) -> Tuple[int, int, int, List[Hotspot], Optional[float], Optional[Tuple[float, float]]]:
    """Vectorized LRC topology check + exact inter-net wafer clearance for a single process corner."""
    valid_t_ids: List[int] = ctx["valid_t_ids"]
    if not valid_t_ids:
        return 0, 0, 0, [], None, None

    t_bw: np.ndarray = ctx["t_bw"]
    t_lbl: np.ndarray = ctx["t_lbl"]
    n_t: int = ctx["n_t"]
    valid_t_set: set = ctx["valid_t_set"]
    t_areas: Dict[int, int] = ctx["t_areas"]

    _, grid_w = t_bw.shape
    px_nm = window_nm / float(grid_w)
    half = window_nm / 2.0

    w_lbl, n_w = ndimage.label(w_bw, structure=_STRUCT8)
    topo_hotspots: List[Hotspot] = []
    bridging_count = 0
    pinching_count = 0
    sraf_print_count = 0

    def _rc_to_nm(r: float, c: float) -> Tuple[float, float]:
        return (round(-half + (c + 0.5) * px_nm, 1), round(half - (r + 0.5) * px_nm, 1))

    # Single vectorized pass computes ALL (wid, tid) pixel overlaps in O(H*W) instead of O(n_w * n_t * H * W)
    w_to_t: Dict[int, List[Tuple[int, int]]] = {}
    t_to_w: Dict[int, List[Tuple[int, int]]] = {}
    nz = (w_lbl > 0) & (t_lbl > 0)
    if np.any(nz):
        stride = n_t + 1
        codes = w_lbl[nz].astype(np.int64) * stride + t_lbl[nz].astype(np.int64)
        uniq_codes, counts = np.unique(codes, return_counts=True)
        for code, cnt in zip(uniq_codes.tolist(), counts.tolist()):
            tid = code % stride
            if tid not in valid_t_set:
                continue
            wid = code // stride
            w_to_t.setdefault(wid, []).append((tid, cnt))
            t_to_w.setdefault(tid, []).append((wid, cnt))

    # 1. Bridging (Short-Circuit): one printed wafer component touches >= 2 distinct target nets
    wid_single_tid: Dict[int, int] = {}
    any_net_bridged = False
    for wid, hits in w_to_t.items():
        hit_tids = [tid for tid, ov in hits if ov >= (1 if t_areas[tid] < 8 else 2)]
        if len(hit_tids) >= 2:
            any_net_bridged = True
            n_shorts = len(hit_tids) - 1
            bridging_count += n_shorts
            w_mask = (w_lbl == wid)
            bridge_px = w_mask & (~t_bw)
            if np.any(bridge_px):
                d_a = ndimage.distance_transform_edt(t_lbl != hit_tids[0])
                d_b = ndimage.distance_transform_edt(t_lbl != hit_tids[1])
                score_map = np.where(bridge_px, d_a + d_b, 1e9)
                r, c = np.unravel_index(int(np.argmin(score_map)), score_map.shape)
                gap_est = float(d_a[r, c] + d_b[r, c]) * px_nm
            else:
                coords = np.argwhere(w_mask)
                r, c = coords[len(coords) // 2]
                gap_est = 2.0 * px_nm
            x_nm, y_nm = _rc_to_nm(float(r), float(c))
            topo_hotspots.append(Hotspot(
                kind="BRIDGING_SHORT",
                severity=1.0,
                x_nm=x_nm,
                y_nm=y_nm,
                error_nm=round(max(gap_est, px_nm), 1),
                recommendation=f"Catastrophic electrical short ({len(hit_tids)} separate wires merged) — reduce positive bias/serifs near gap or apply negative bias",
            ))
        elif len(hit_tids) == 1:
            wid_single_tid[wid] = hit_tids[0]

    # 2. Pinching / Open-Circuit: a target net vanishes or splits into >= 2 disconnected wafer pieces
    for tid in valid_t_ids:
        t_area = t_areas[tid]
        w_hits = t_to_w.get(tid, ())
        ov_total = sum(cnt for _, cnt in w_hits)
        if ov_total < max(1, int(0.15 * t_area)):
            pinching_count += 1
            coords = np.argwhere(t_lbl == tid)
            r, c = np.mean(coords, axis=0)
            x_nm, y_nm = _rc_to_nm(float(r), float(c))
            topo_hotspots.append(Hotspot(
                kind="PINCHING_OPEN",
                severity=1.0,
                x_nm=x_nm,
                y_nm=y_nm,
                error_nm=round(math.sqrt(t_area) * px_nm, 1),
                recommendation="Catastrophic open/vanished wire — increase positive edge bias, hammerhead, or check scanner Rayleigh NA/λ",
            ))
            continue

        min_piece = max(2, int(0.05 * t_area))
        sig_wids = [wid for wid, cnt in w_hits if cnt >= min_piece]
        if len(sig_wids) >= 2:
            n_breaks = len(sig_wids) - 1
            pinching_count += n_breaks
            t_mask = (t_lbl == tid)
            break_px = t_mask & (~w_bw)
            if np.any(break_px):
                d_a = ndimage.distance_transform_edt(w_lbl != sig_wids[0])
                d_b = ndimage.distance_transform_edt(w_lbl != sig_wids[1])
                score_map = np.where(break_px, d_a + d_b, 1e9)
                r, c = np.unravel_index(int(np.argmin(score_map)), score_map.shape)
                gap_est = float(d_a[r, c] + d_b[r, c]) * px_nm
            else:
                coords = np.argwhere(t_mask)
                r, c = np.mean(coords, axis=0)
                gap_est = 2.0 * px_nm
            x_nm, y_nm = _rc_to_nm(float(r), float(c))
            topo_hotspots.append(Hotspot(
                kind="PINCHING_OPEN",
                severity=1.0,
                x_nm=x_nm,
                y_nm=y_nm,
                error_nm=round(max(gap_est, px_nm), 1),
                recommendation=f"Catastrophic line break (continuous wire split into {len(sig_wids)} pieces) — increase positive bias or relieve over-deep mousebite",
            ))

    # 3. SRAF Printing (unwanted stray silicon islands outside a 2-pixel halo around target)
    if check_sraf_printing and n_w > 0:
        w_areas = np.bincount(w_lbl.ravel(), minlength=n_w + 1)
        w_in_halo = np.bincount(w_lbl[ctx["t_halo"]].ravel(), minlength=n_w + 1)
        for wid in range(1, n_w + 1):
            area = int(w_areas[wid])
            if area >= 4 and int(w_in_halo[wid]) == 0:
                sraf_print_count += 1
                coords = np.argwhere(w_lbl == wid)
                r, c = np.mean(coords, axis=0)
                x_nm, y_nm = _rc_to_nm(float(r), float(c))
                topo_hotspots.append(Hotspot(
                    kind="SRAF_PRINTING",
                    severity=0.95,
                    x_nm=x_nm,
                    y_nm=y_nm,
                    error_nm=round(math.sqrt(area) * px_nm, 1),
                    recommendation="Sub-resolution assist feature printed on silicon — reduce SRAF width below 0.55×Rayleigh or shift outward",
                ))

    # 4. Betti-1 Enclosed Hole Closure (ring/donut/frame interior clear opening bridged shut)
    enclosed_holes: List[Tuple[int, int]] = ctx["enclosed_holes"]
    if enclosed_holes:
        inv_t_lbl: np.ndarray = ctx["inv_t_lbl"]
        hole_ov = np.bincount(inv_t_lbl[w_bw].ravel(), minlength=ctx["n_holes"] + 1)
        for hid, h_area in enclosed_holes:
            if float(hole_ov[hid]) / float(h_area) > 0.85:
                bridging_count += 1
                coords = np.argwhere(inv_t_lbl == hid)
                r, c = np.mean(coords, axis=0)
                x_nm, y_nm = _rc_to_nm(float(r), float(c))
                topo_hotspots.append(Hotspot(
                    kind="BRIDGING_SHORT",
                    severity=1.0,
                    x_nm=x_nm,
                    y_nm=y_nm,
                    error_nm=round(math.sqrt(h_area) * px_nm, 1),
                    recommendation="Enclosed ring/frame clear hole bridged shut — apply negative bias or deepen inner mousebites",
                ))

    # 5. Exact Inter-Net Wafer Clearance (when >= 2 distinct target nets exist)
    clearance_nm: Optional[float] = None
    mid_rc: Optional[Tuple[float, float]] = None
    if compute_clearance and len(valid_t_ids) >= 2:
        if any_net_bridged:
            clearance_nm = 0.0
        elif wid_single_tid:
            distinct_tids = sorted(set(wid_single_tid.values()))
            if len(distinct_tids) >= 2:
                tid_to_compact = {tid: idx for idx, tid in enumerate(distinct_tids, start=1)}
                wid_to_net = np.zeros(n_w + 1, dtype=np.int32)
                for wid, tid in wid_single_tid.items():
                    wid_to_net[wid] = tid_to_compact[tid]
                net_map = wid_to_net[w_lbl]
                clr_val, mid_rc = _min_inter_net_clearance_nm(net_map, len(distinct_tids), px_nm)
                if math.isfinite(clr_val):
                    clearance_nm = clr_val

    return bridging_count, pinching_count, sraf_print_count, topo_hotspots, clearance_nm, mid_rc


def _check_wafer_topology(
    t_bin: np.ndarray,
    w_bw: np.ndarray,
    window_nm: float,
    check_sraf_printing: bool = True,
) -> Tuple[int, int, int, List[Hotspot]]:
    """Industrial Lithography Rule Check (LRC) for catastrophic topology defects (ICCAD 2013 / Calibre LFD).

    Uses 8-connected component homotopy comparison between target nets T_1..T_K and printed wafer
    components W_1..W_M to detect:
      1. BRIDGING_SHORT: one wafer component merges >= 2 distinct target nets (electrical short circuit).
      2. PINCHING_OPEN:  a target net vanishes (<15% area printed) or splits into >= 2 wafer pieces (open circuit).
      3. SRAF_PRINTING:  an isolated printed wafer island (>= 4 px) appears outside a 2-px halo around target.
    """
    ctx = _prepare_target_topology(t_bin)
    b, p, s, hs, _, _ = _analyze_wafer_corner(ctx, w_bw, window_nm, check_sraf_printing=check_sraf_printing, compute_clearance=False)
    return b, p, s, hs


def evaluate_lithography(
    target: np.ndarray,
    mask: np.ndarray,
    wafer_nom: np.ndarray,
    wafer_min: np.ndarray,
    wafer_max: np.ndarray,
    window_nm: float,
    epe_spec_nm: float = 45.0,
    mrc_shots: int = 1,
    weights: Optional[Dict[str, float]] = None,
    engine_name: str = "local",
    runtime_sec: float = 0.0,
) -> LithoMetrics:
    """Compute full verification metrics and diagnose spatial hotspots."""
    w = weights or {
        "l2": 1.0,
        "epe": 1.4,
        "pvband": 0.75,
        "mrc": 0.04,
    }
    h, grid_w = target.shape
    px_nm = window_nm / float(grid_w)
    half = window_nm / 2.0

    t_bin = (target >= 0.5).astype(np.float32)
    w_nom = (wafer_nom >= 0.5).astype(np.float32)
    w_min = (wafer_min >= 0.5).astype(np.float32)
    w_max = (wafer_max >= 0.5).astype(np.float32)

    target_area_px = max(float(t_bin.sum()), 1.0)

    # 1. L2 Error
    diff = w_nom - t_bin
    l2_pixels = float(np.sum(diff * diff))
    l2_pct = 100.0 * l2_pixels / target_area_px

    # 2. PVBand (Process Variability Band across all 3 focus/dose corners: nominal, min, max)
    w_hi = np.maximum(np.maximum(w_nom, w_min), w_max)
    w_lo = np.minimum(np.minimum(w_nom, w_min), w_max)
    pv_band = w_hi - w_lo
    pvband_pixels = float(np.sum(pv_band))
    pvband_area_nm2 = pvband_pixels * (px_nm ** 2)
    pvband_pct = 100.0 * pvband_pixels / target_area_px

    # 3. Signed Distance & Edge Placement Error (EPE) at every target edge pixel
    # Exact boundary-to-boundary Euclidean signed distance (0.0 nm when wafer == target)
    w_bw = w_nom >= 0.5
    if not w_bw.any():
        # Completely blank wafer (total underprint / vanishing pattern)
        signed_dist = np.full_like(t_bin, -window_nm * 0.25)
    elif w_bw.all():
        # Completely solid full-chrome wafer (total overprint / total bridging)
        signed_dist = np.full_like(t_bin, window_nm * 0.25)
    else:
        w_edge = _extract_boundary_mask(w_nom)
        d_edge = ndimage.distance_transform_edt(~w_edge) * px_nm
        # Positive if target boundary is strictly INSIDE printed wafer (overprint),
        # 0.0 on the printed boundary itself, negative if OUTSIDE (underprint)
        signed_dist = np.where(w_edge, 0.0, np.where(w_bw, d_edge, -d_edge))

    t_edge = _extract_boundary_mask(t_bin)
    edge_coords = np.argwhere(t_edge)
    if len(edge_coords) > 0:
        edge_signed = signed_dist[t_edge]
        edge_abs = np.abs(edge_signed)
        epe_mean_nm = float(np.mean(edge_abs))
        epe_max_nm = float(np.max(edge_abs))
        epe_p95_nm = float(np.percentile(edge_abs, 95))
        epe_violations = int(np.sum(edge_abs > epe_spec_nm))
        cd_bias_nm = float(np.mean(edge_signed))
    else:
        epe_mean_nm = epe_max_nm = epe_p95_nm = cd_bias_nm = 0.0
        epe_violations = 0

    # 4. Mask Complexity / MRC penalty
    # Linear for Manhattan VSA masks (<= 80 shots); smooth logarithmic taper above 80 shots
    # so lossless stride=1 curvilinear ILT RLE decompositions stay comparable while still
    # strictly rewarding fewer mask fragments.
    if mrc_shots <= 80:
        mrc_penalty = max(0.0, float(mrc_shots - 12)) * 0.15
    else:
        mrc_penalty = 10.2 + 2.5 * math.log1p((float(mrc_shots) - 80.0) / 40.0)

    # 4b. Industrial LRC Catastrophic Topology Check + Worst-Corner Inter-Net Wafer Clearance
    topo_ctx = _prepare_target_topology(t_bin)
    bridging_count, pinching_count, sraf_print_count, topo_hotspots, clr_nom, mid_nom = _analyze_wafer_corner(
        topo_ctx, w_bw, window_nm, check_sraf_printing=True, compute_clearance=True
    )
    # Process-window corner topology & clearance checks: high-dose/defocus (w_min) & low-dose/defocus (w_max)
    w_max_bw = w_max >= 0.5
    w_min_bw = w_min >= 0.5
    if np.array_equal(w_max_bw, w_bw):
        pw_b_max, clr_max, mid_max = bridging_count, clr_nom, mid_nom
    else:
        pw_b_max, _, _, _, clr_max, mid_max = _analyze_wafer_corner(
            topo_ctx, w_max_bw, window_nm, check_sraf_printing=False, compute_clearance=True
        )
    if np.array_equal(w_min_bw, w_bw):
        pw_b_min, pw_p_min, clr_min, mid_min = bridging_count, pinching_count, clr_nom, mid_nom
    elif np.array_equal(w_min_bw, w_max_bw):
        pw_b_min, pw_p_min, clr_min, mid_min = pw_b_max, 0, clr_max, mid_max
        _, pw_p_min, _, _, _, _ = _analyze_wafer_corner(
            topo_ctx, w_min_bw, window_nm, check_sraf_printing=False, compute_clearance=False
        )
    else:
        pw_b_min, pw_p_min, _, _, clr_min, mid_min = _analyze_wafer_corner(
            topo_ctx, w_min_bw, window_nm, check_sraf_printing=False, compute_clearance=True
        )

    pw_topology_errors = max(0, pw_b_max - bridging_count) + max(0, pw_p_min - pinching_count)
    topology_ok = (bridging_count == 0) and (pinching_count == 0) and (sraf_print_count == 0)

    # Worst-corner inter-net wafer clearance across nominal, min, and max corners (None for single-net layouts)
    min_wafer_clearance_nm: Optional[float] = None
    worst_clr_mid_rc: Optional[Tuple[float, float]] = None
    if len(topo_ctx["valid_t_ids"]) >= 2:
        corner_clrs = [
            (c, m) for c, m in ((clr_nom, mid_nom), (clr_min, mid_min), (clr_max, mid_max))
            if c is not None
        ]
        if corner_clrs:
            worst_c, worst_m = min(corner_clrs, key=lambda pair: pair[0])
            min_wafer_clearance_nm = round(float(worst_c), 2)
            worst_clr_mid_rc = worst_m

    # Smooth Near-Bridge Wafer-Clearance Guard: stops 1-2 px near-bridge lobes before they short across corners!
    # Adaptive safety threshold clear_spec_nm = min(25.0, 0.55 * target_min_gap_nm) protects tiny EUV gaps while
    # enforcing full 25.0 nm wafer clearance on 193i/DUV clips (e.g., M1_test4's 62.5 nm gap).
    near_bridge_penalty = 0.0
    if (
        len(topo_ctx["valid_t_ids"]) >= 2
        and bridging_count == 0
        and pw_b_max == 0
        and pw_b_min == 0
        and min_wafer_clearance_nm is not None
        and 0.0 < min_wafer_clearance_nm < 25.0
    ):
        t_remap = np.zeros(topo_ctx["n_t"] + 1, dtype=np.int32)
        for compact_i, tid in enumerate(topo_ctx["valid_t_ids"], start=1):
            t_remap[tid] = compact_i
        target_min_gap_nm, _ = _min_inter_net_clearance_nm(
            t_remap[topo_ctx["t_lbl"]], len(topo_ctx["valid_t_ids"]), px_nm
        )
        clear_spec_nm = min(25.0, 0.55 * target_min_gap_nm)
        if clear_spec_nm > 1e-6 and min_wafer_clearance_nm < clear_spec_nm:
            deficit = (clear_spec_nm - min_wafer_clearance_nm) / clear_spec_nm
            near_bridge_penalty = 25.0 * (deficit * deficit)
            if worst_clr_mid_rc is not None:
                nb_x = round(-half + (worst_clr_mid_rc[1] + 0.5) * px_nm, 1)
                nb_y = round(half - (worst_clr_mid_rc[0] + 0.5) * px_nm, 1)
            else:
                nb_x, nb_y = 0.0, 0.0
            topo_hotspots.append(Hotspot(
                kind="NEAR_BRIDGE_MARGIN",
                severity=round(min(0.95, max(0.35, deficit)), 3),
                x_nm=nb_x,
                y_nm=nb_y,
                error_nm=round(clear_spec_nm - min_wafer_clearance_nm, 1),
                recommendation=(
                    f"Tight inter-net wafer clearance ({min_wafer_clearance_nm:.1f} nm < {clear_spec_nm:.1f} nm safety margin) — "
                    "reduce positive bias or pull back serifs/hammerheads facing the adjacent net"
                ),
            ))

    # Heavy catastrophic topology penalty (ICCAD 2013 / Calibre LRC): prevents any solver from
    # accepting a short-circuited or broken-wire mask to chase marginal average EPE improvements!
    topo_penalty = (
        80.0 * float(bridging_count)
        + 80.0 * float(pinching_count)
        + 45.0 * float(sraf_print_count)
        + 18.0 * float(pw_topology_errors)
    )

    # 5. Composite score (transparent, scale-invariant, strictly lower = better)
    composite_score = (
        w["l2"] * l2_pct
        + w["epe"] * (epe_mean_nm / max(epe_spec_nm, 1.0)) * 25.0
        + 0.35 * (epe_max_nm / max(epe_spec_nm, 1.0)) * 12.0
        + w["pvband"] * pvband_pct
        + w["mrc"] * mrc_penalty * 10.0
        + topo_penalty
        + near_bridge_penalty
    )

    passed_spec = (epe_violations == 0) and (l2_pct < 6.0) and (pvband_pct < 22.0) and topology_ok

    # 6. Automated Spatial Hotspot Classification
    hotspots: List[Hotspot] = list(topo_hotspots)
    if not w_bw.any() and t_bin.any():
        hotspots.insert(0, Hotspot(
            kind="SUB_RAYLEIGH_WASHOUT",
            severity=1.0,
            x_nm=0.0,
            y_nm=0.0,
            error_nm=round(window_nm * 0.25, 1),
            recommendation="Total wafer washout (0 printed pixels): feature CD is below your current Rayleigh limit (0.5·λ/NA). Click 'Auto-Match Exposure' to switch to 193i NA 1.35.",
        ))
    if len(edge_coords) > 0:
        # Local target fill ratio in a 9x9 window around each edge point distinguishes:
        # - fill < 0.32 -> outer corner or line-end tip
        # - fill > 0.68 -> inner concave corner
        # - 0.32..0.68 -> straight edge
        fill_map = ndimage.uniform_filter(t_bin, size=9)
        edge_fills = fill_map[t_edge]

        underprint_mask = edge_signed < -epe_spec_nm * 0.65
        overprint_mask = edge_signed > epe_spec_nm * 0.65

        # Corner rounding / Line-end pullback (underprinting at convex tips/corners)
        corner_under = underprint_mask & (edge_fills < 0.36)
        if np.any(corner_under):
            idx = np.argmin(edge_signed * corner_under)
            r, c = edge_coords[idx]
            err = abs(float(edge_signed[idx]))
            x_nm = -half + (c + 0.5) * px_nm
            y_nm = half - (r + 0.5) * px_nm
            is_tip = float(edge_fills[idx]) < 0.25
            hotspots.append(Hotspot(
                kind="LINE_END_PULLBACK" if is_tip else "CORNER_ROUNDING",
                severity=min(1.0, err / (epe_spec_nm * 2.5)),
                x_nm=round(x_nm, 1),
                y_nm=round(y_nm, 1),
                error_nm=round(err, 1),
                recommendation=(
                    "Increase hammerhead extension & end-cap width at line ends"
                    if is_tip else
                    "Increase outer serif size & corner outward offset"
                ),
            ))

        # Inner corner bridging (overprinting at concave corners)
        inner_over = overprint_mask & (edge_fills > 0.62)
        if np.any(inner_over):
            idx = np.argmax(edge_signed * inner_over)
            r, c = edge_coords[idx]
            err = abs(float(edge_signed[idx]))
            x_nm = -half + (c + 0.5) * px_nm
            y_nm = half - (r + 0.5) * px_nm
            hotspots.append(Hotspot(
                kind="INNER_BRIDGING",
                severity=min(1.0, err / (epe_spec_nm * 2.5)),
                x_nm=round(x_nm, 1),
                y_nm=round(y_nm, 1),
                error_nm=round(err, 1),
                recommendation="Deepen concave mousebite notch or apply negative inner bias",
            ))

        # Global CD bias on straight edges
        straight = (edge_fills >= 0.36) & (edge_fills <= 0.62)
        if np.any(straight):
            straight_bias = float(np.mean(edge_signed[straight]))
            if abs(straight_bias) > epe_spec_nm * 0.35:
                idx = np.argmax(np.abs(edge_signed * straight))
                r, c = edge_coords[idx]
                x_nm = -half + (c + 0.5) * px_nm
                y_nm = half - (r + 0.5) * px_nm
                direction = "over-printing (shrink main bias)" if straight_bias > 0 else "under-printing (expand main bias)"
                hotspots.append(Hotspot(
                    kind="CD_BIAS",
                    severity=min(1.0, abs(straight_bias) / (epe_spec_nm * 2.0)),
                    x_nm=round(x_nm, 1),
                    y_nm=round(y_nm, 1),
                    error_nm=round(abs(straight_bias), 1),
                    recommendation=f"Global CD is {direction} by {abs(straight_bias):.1f} nm",
                ))

        # High PVBand sensitivity
        if pvband_pct > 18.0:
            pv_coords = np.argwhere(pv_band > 0.5)
            mid = pv_coords[len(pv_coords) // 2] if len(pv_coords) else [h // 2, grid_w // 2]
            hotspots.append(Hotspot(
                kind="HIGH_PVBAND",
                severity=min(1.0, pvband_pct / 40.0),
                x_nm=round(-half + (mid[1] + 0.5) * px_nm, 1),
                y_nm=round(half - (mid[0] + 0.5) * px_nm, 1),
                error_nm=round(pvband_pct, 1),
                recommendation="Enable/tune sub-resolution assist features (SRAFs) and raise PVBand loss weight",
            ))

    hotspots.sort(key=lambda h_: h_.severity, reverse=True)

    return LithoMetrics(
        l2_pixels=round(l2_pixels, 2),
        l2_pct=round(l2_pct, 3),
        epe_mean_nm=round(epe_mean_nm, 2),
        epe_max_nm=round(epe_max_nm, 2),
        epe_p95_nm=round(epe_p95_nm, 2),
        epe_violations=epe_violations,
        epe_spec_nm=epe_spec_nm,
        pvband_pixels=round(pvband_pixels, 2),
        pvband_area_nm2=round(pvband_area_nm2, 1),
        pvband_pct=round(pvband_pct, 3),
        cd_bias_nm=round(cd_bias_nm, 2),
        mrc_shots=mrc_shots,
        mrc_penalty=round(mrc_penalty, 3),
        composite_score=round(composite_score, 3),
        passed_spec=passed_spec,
        hotspots=hotspots,
        engine_name=engine_name,
        runtime_sec=round(runtime_sec, 3),
        bridging_count=bridging_count,
        pinching_count=pinching_count,
        sraf_print_count=sraf_print_count,
        pw_topology_errors=pw_topology_errors,
        topology_ok=topology_ok,
        min_wafer_clearance_nm=min_wafer_clearance_nm,
    )
