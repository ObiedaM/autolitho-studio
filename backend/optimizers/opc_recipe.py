"""Parametric OPC Mask Synthesizer (Serifs, Hammerheads, Mousebites, Edge Bias, SRAFs).

Maps a compact, physically interpretable 9-parameter OPC recipe directly onto
manufacturable Manhattan rectangles compatible with both Synopsys S-Litho and
the local Fourier optical engine.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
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
            val = float(np.clip(vec[i], lo, hi))
            # Snap tiny sub-MRC features cleanly to 0 (prevents unprintable slivers while supporting 193i & 405nm scales)
            if name in ("serif_size_nm", "mousebite_size_nm", "sraf_width_nm") and val < 12.0:
                val = 0.0
            if name == "hammerhead_ext_nm" and val < 8.0:
                val = 0.0
            kwargs[name] = round(val, 2)
        return cls(**kwargs)

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "OPCRecipe":
        vec = np.array([float(d.get(k, 0.0)) for k in PARAM_NAMES], dtype=np.float64)
        return cls.from_vector(vec)


def apply_opc_recipe(layout: LayoutSpec, recipe: OPCRecipe) -> List[RectFeature]:
    """Generate the full OPC-corrected mask rectangle list from a target LayoutSpec + OPCRecipe."""
    rects: List[RectFeature] = []
    bias = recipe.edge_bias_nm

    # 1. Biased main features (24 nm floor preserves modern 193i / EUV feature widths without artificial inflation)
    for idx, r in enumerate(layout.rects):
        w = max(24.0, r.width + 2.0 * bias)
        h = max(24.0, r.height + 2.0 * bias)
        rects.append(RectFeature(
            name=f"main{idx}",
            cx=r.cx,
            cy=r.cy,
            width=round(w, 2),
            height=round(h, 2),
            polarity=r.polarity,
            role="main",
        ))

    # 2. Outer corner serifs (compensate corner rounding)
    if recipe.serif_size_nm >= 12.0 and layout.outer_corners:
        s = recipe.serif_size_nm
        off = recipe.serif_offset_nm
        for idx, (cx, cy, sx, sy) in enumerate(layout.outer_corners):
            rects.append(RectFeature(
                name=f"serif{idx}",
                cx=round(cx + sx * (bias + off), 2),
                cy=round(cy + sy * (bias + off), 2),
                width=round(s, 2),
                height=round(s, 2),
                polarity=1,
                role="serif",
            ))

    # 3. Line-end hammerheads (compensate line-end pullback)
    if (recipe.hammerhead_ext_nm >= 8.0 or recipe.hammerhead_flare_nm >= 10.0) and layout.line_ends:
        ext = max(0.0, recipe.hammerhead_ext_nm)
        flare = recipe.hammerhead_flare_nm
        for idx, (ex, ey, direction, span_w) in enumerate(layout.line_ends):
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
            rects.append(RectFeature(
                name=f"hammer{idx}",
                cx=round(cx, 2),
                cy=round(cy, 2),
                width=round(max(24.0, w), 2),
                height=round(max(24.0, h), 2),
                polarity=1,
                role="hammerhead",
            ))

    # 4. Sub-resolution Assist Features (SRAFs / scattering bars -> reduce PVBand!)
    if recipe.sraf_width_nm >= 12.0 and layout.sraf_slots:
        sw = recipe.sraf_width_nm
        shift = recipe.sraf_shift_nm
        for idx, (sx, sy, slot_w, slot_h) in enumerate(layout.sraf_slots):
            # Vertical bar vs horizontal bar detection
            if slot_h >= slot_w:
                sign_x = 1.0 if sx >= 0 else -1.0
                rects.append(RectFeature(
                    name=f"sraf{idx}",
                    cx=round(sx + sign_x * shift, 2),
                    cy=round(sy, 2),
                    width=round(sw, 2),
                    height=round(slot_h, 2),
                    polarity=1,
                    role="sraf",
                ))
            else:
                sign_y = 1.0 if sy >= 0 else -1.0
                rects.append(RectFeature(
                    name=f"sraf{idx}",
                    cx=round(sx, 2),
                    cy=round(sy + sign_y * shift, 2),
                    width=round(slot_w, 2),
                    height=round(sw, 2),
                    polarity=1,
                    role="sraf",
                ))

    # 5. Inner concave corner mousebites (polarity = -1 clear cutout -> prevents inner corner fill-in)
    if recipe.mousebite_size_nm >= 12.0 and layout.inner_corners:
        mb = recipe.mousebite_size_nm
        # Clamp inward offset <= 0.45 * mb so mousebite always carves an open inner-corner notch (never an isolated chrome hole)
        eff_moff = min(recipe.mousebite_offset_nm, 0.45 * mb)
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
