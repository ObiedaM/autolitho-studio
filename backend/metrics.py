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
    kind: str           # BRIDGING_SHORT | PINCHING_OPEN | SRAF_PRINTING | CORNER_ROUNDING | LINE_END_PULLBACK | INNER_BRIDGING | HIGH_PVBAND | CD_BIAS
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
    h, grid_w = t_bin.shape
    px_nm = window_nm / float(grid_w)
    half = window_nm / 2.0
    struct8 = np.ones((3, 3), dtype=np.int32)

    t_bw = t_bin >= 0.5
    t_lbl, n_t = ndimage.label(t_bw, structure=struct8)
    valid_t_ids: List[int] = []
    t_areas: Dict[int, int] = {}
    for tid in range(1, n_t + 1):
        area = int(np.sum(t_lbl == tid))
        if area >= 3:
            valid_t_ids.append(tid)
            t_areas[tid] = area

    if not valid_t_ids:
        return 0, 0, 0, []

    w_lbl, n_w = ndimage.label(w_bw, structure=struct8)
    topo_hotspots: List[Hotspot] = []
    bridging_count = 0
    pinching_count = 0
    sraf_print_count = 0

    def _rc_to_nm(r: float, c: float) -> Tuple[float, float]:
        return (round(-half + (c + 0.5) * px_nm, 1), round(half - (r + 0.5) * px_nm, 1))

    # 1. Bridging (Short-Circuit): one printed wafer component touches >= 2 distinct target nets
    for wid in range(1, n_w + 1):
        w_mask = (w_lbl == wid)
        hit_tids: List[int] = []
        for tid in valid_t_ids:
            ov = int(np.sum(w_mask & (t_lbl == tid)))
            min_ov = 1 if t_areas[tid] < 8 else 2
            if ov >= min_ov:
                hit_tids.append(tid)
        if len(hit_tids) >= 2:
            n_shorts = len(hit_tids) - 1
            bridging_count += n_shorts
            # Pinpoint bridge pixel inside (w_mask & ~t_bw) minimizing d(T_a) + d(T_b)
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

    # 2. Pinching / Open-Circuit: a target net vanishes or splits into >= 2 disconnected wafer pieces
    for tid in valid_t_ids:
        t_mask = (t_lbl == tid)
        t_area = t_areas[tid]
        ov_total = int(np.sum(t_mask & w_bw))
        if ov_total < max(1, int(0.15 * t_area)):
            pinching_count += 1
            coords = np.argwhere(t_mask)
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

        # Check if this single target net broke across >= 2 distinct printed wafer components
        w_ids_in_t, counts = np.unique(w_lbl[t_mask], return_counts=True)
        min_piece = max(2, int(0.05 * t_area))
        sig_wids = [int(wid) for wid, cnt in zip(w_ids_in_t, counts) if wid > 0 and cnt >= min_piece]
        if len(sig_wids) >= 2:
            n_breaks = len(sig_wids) - 1
            pinching_count += n_breaks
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
        t_halo = ndimage.binary_dilation(t_bw, structure=struct8, iterations=2)
        for wid in range(1, n_w + 1):
            w_mask = (w_lbl == wid)
            area = int(np.sum(w_mask))
            if area >= 4 and not np.any(w_mask & t_halo):
                sraf_print_count += 1
                coords = np.argwhere(w_mask)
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
    inv_t_lbl, n_holes = ndimage.label(~t_bw)
    if n_holes > 0:
        border_holes = (
            set(inv_t_lbl[0, :].tolist())
            | set(inv_t_lbl[-1, :].tolist())
            | set(inv_t_lbl[:, 0].tolist())
            | set(inv_t_lbl[:, -1].tolist())
        )
        for hid in range(1, n_holes + 1):
            if hid in border_holes:
                continue
            h_mask = (inv_t_lbl == hid)
            h_area = int(np.sum(h_mask))
            if h_area >= 12 and float(np.sum(h_mask & w_bw)) / float(h_area) > 0.85:
                bridging_count += 1
                coords = np.argwhere(h_mask)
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

    return bridging_count, pinching_count, sraf_print_count, topo_hotspots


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

    # 4b. Industrial LRC Catastrophic Topology Check (Bridging Shorts, Pinching Opens, SRAF Printing)
    bridging_count, pinching_count, sraf_print_count, topo_hotspots = _check_wafer_topology(
        t_bin, w_bw, window_nm, check_sraf_printing=True
    )
    # Process-window corner topology check: high-dose/defocus bridging (w_max) & low-dose pinching (w_min)
    pw_b_max, _, _, _ = _check_wafer_topology(t_bin, w_max >= 0.5, window_nm, check_sraf_printing=False)
    _, pw_p_min, _, _ = _check_wafer_topology(t_bin, w_min >= 0.5, window_nm, check_sraf_printing=False)
    pw_topology_errors = max(0, pw_b_max - bridging_count) + max(0, pw_p_min - pinching_count)
    topology_ok = (bridging_count == 0) and (pinching_count == 0) and (sraf_print_count == 0)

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
    )
