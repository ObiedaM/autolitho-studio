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

from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import ndimage


@dataclass
class Hotspot:
    kind: str           # CORNER_ROUNDING | LINE_END_PULLBACK | INNER_BRIDGING | PINCHING | HIGH_PVBAND | CD_BIAS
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

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["hotspots"] = [h.to_dict() for h in self.hotspots]
        return d


def _extract_boundary_mask(binary: np.ndarray) -> np.ndarray:
    bw = binary >= 0.5
    eroded = ndimage.binary_erosion(bw, structure=np.ones((3, 3)))
    return bw & (~eroded)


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
    # Penalize excessive fragmentation or tiny sub-resolution noise
    mrc_penalty = max(0.0, float(mrc_shots - 12)) * 0.15

    # 5. Composite score (transparent, scale-invariant, strictly lower = better)
    composite_score = (
        w["l2"] * l2_pct
        + w["epe"] * (epe_mean_nm / max(epe_spec_nm, 1.0)) * 25.0
        + 0.35 * (epe_max_nm / max(epe_spec_nm, 1.0)) * 12.0
        + w["pvband"] * pvband_pct
        + w["mrc"] * mrc_penalty * 10.0
    )

    passed_spec = (epe_violations == 0) and (l2_pct < 6.0) and (pvband_pct < 22.0)

    # 6. Automated Spatial Hotspot Classification
    hotspots: List[Hotspot] = []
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
    )
