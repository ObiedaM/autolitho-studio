"""Standard computational lithography benchmark layouts (nm coordinates).

All layouts are defined in wafer-scale nanometers centered at (0, 0) within a
3200 x 3200 nm metrology window matching Synopsys S-Litho FIRM optical setups
(405 nm, NA=0.40) and scaling cleanly to 193 nm immersion / LithoBench tiles.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import ndimage


@dataclass
class RectFeature:
    """Axis-aligned mask/target rectangle in wafer-scale nanometers."""
    name: str
    cx: float       # center X (nm)
    cy: float       # center Y (nm)
    width: float    # full width (nm)
    height: float   # full height (nm)
    polarity: int = 1  # +1 = chrome/opaque feature (add), -1 = clear/cutout (mousebite)
    role: str = "main"  # main | serif | hammerhead | mousebite | sraf | bias

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        hw = self.width / 2.0
        hh = self.height / 2.0
        return (self.cx - hw, self.cy - hh, self.cx + hw, self.cy + hh)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LayoutSpec:
    id: str
    name: str
    category: str
    description: str
    window_nm: float
    wavelength_nm: float
    na: float
    dose_nominal: float
    defocus_delta_nm: float
    dose_delta_pct: float
    epe_spec_nm: float
    rects: List[RectFeature]
    tags: List[str] = field(default_factory=list)
    # Exposure / Illumination source parameters (Conventional, Annular, Dipole, Quadrupole, Quasar)
    source_type: str = "conventional"
    sigma_outer: float = 0.65
    sigma_inner: float = 0.35
    pole_angle_deg: float = 45.0
    source_rotation_deg: float = 0.0
    polarization: str = "unpolarized"
    immersion_index: float = 1.0
    # Semantic OPC anchors (computed automatically if empty)
    outer_corners: List[Tuple[float, float, int, int]] = field(default_factory=list)   # (x, y, sx, sy)
    inner_corners: List[Tuple[float, float, int, int]] = field(default_factory=list)   # (x, y, sx, sy)
    line_ends: List[Tuple[float, float, str, float]] = field(default_factory=list)     # (x, y, dir N/S/E/W, width)
    sraf_slots: List[Tuple[float, float, float, float]] = field(default_factory=list)  # (cx, cy, w, h)

    def to_summary(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "window_nm": self.window_nm,
            "wavelength_nm": self.wavelength_nm,
            "na": self.na,
            "dose_nominal": self.dose_nominal,
            "defocus_delta_nm": self.defocus_delta_nm,
            "dose_delta_pct": self.dose_delta_pct,
            "epe_spec_nm": self.epe_spec_nm,
            "source_type": self.source_type,
            "sigma_outer": self.sigma_outer,
            "sigma_inner": self.sigma_inner,
            "pole_angle_deg": self.pole_angle_deg,
            "source_rotation_deg": self.source_rotation_deg,
            "polarization": self.polarization,
            "immersion_index": self.immersion_index,
            "tags": self.tags,
            "feature_count": len(self.rects),
            "rects": [r.to_dict() for r in self.rects],
        }


BENCHMARK_LAYOUTS: Dict[str, LayoutSpec] = {
    "m1_193i_45nm": LayoutSpec(
        id="m1_193i_45nm",
        name="193i Metal-1 Logic Clip (90 nm CD · NA 1.35)",
        category="Modern 193i ArF Immersion (45nm Node)",
        description="Modern 193 nm water-immersion (NA 1.35, n=1.44, Quasar) Metal-1 interconnect with L-elbow, 110 nm tip-to-tip gap, and parallel rail. Exhibits real sub-wavelength pullback, inner-elbow bridging, and corner rounding.",
        window_nm=1600.0,
        wavelength_nm=193.0,
        na=1.35,
        dose_nominal=45.0,
        defocus_delta_nm=85.0,
        dose_delta_pct=8.0,
        epe_spec_nm=16.0,
        source_type="quasar",
        sigma_outer=0.90,
        sigma_inner=0.60,
        pole_angle_deg=40.0,
        source_rotation_deg=0.0,
        polarization="azimuthal",
        immersion_index=1.44,
        tags=["193i", "immersion", "metal1", "default"],
        rects=[
            RectFeature("m1Vert", -320.0, 90.0, 90.0, 900.0, 1, "main"),
            RectFeature("m1Horiz", -20.0, -315.0, 690.0, 90.0, 1, "main"),
            RectFeature("m1TopStub", 170.0, 290.0, 90.0, 500.0, 1, "main"),
            RectFeature("m1RightRail", 420.0, 40.0, 90.0, 860.0, 1, "main"),
        ],
        outer_corners=[
            (-365.0, 540.0, -1, 1), (-275.0, 540.0, 1, 1),
            (-365.0, -360.0, -1, -1), (325.0, -360.0, 1, -1), (325.0, -270.0, 1, 1),
            (125.0, 540.0, -1, 1), (215.0, 540.0, 1, 1),
            (125.0, 40.0, -1, -1), (215.0, 40.0, 1, -1),
            (375.0, 470.0, -1, 1), (465.0, 470.0, 1, 1),
            (375.0, -390.0, -1, -1), (465.0, -390.0, 1, -1),
        ],
        inner_corners=[
            (-275.0, -270.0, 1, 1),
        ],
        line_ends=[
            (-320.0, 540.0, "N", 90.0),
            (325.0, -315.0, "E", 90.0),
            (170.0, 540.0, "N", 90.0),
            (170.0, 40.0, "S", 90.0),
            (420.0, 470.0, "N", 90.0),
            (420.0, -390.0, "S", 90.0),
        ],
        sraf_slots=[
            (-520.0, 90.0, 32.0, 800.0),
            (610.0, 40.0, 32.0, 780.0),
        ],
    ),
    "via_193i_45nm": LayoutSpec(
        id="via_193i_45nm",
        name="193i Contact / Via Array (110 nm CD · NA 1.35)",
        category="Modern 193i ArF Immersion (Via Layer)",
        description="2x2 array of 110 nm square contacts on a 340 nm pitch under 193i water immersion (NA 1.35, Quasar). Classic sub-wavelength contact shrinkage & circularization benchmark.",
        window_nm=1600.0,
        wavelength_nm=193.0,
        na=1.35,
        dose_nominal=45.0,
        defocus_delta_nm=85.0,
        dose_delta_pct=8.0,
        epe_spec_nm=16.0,
        source_type="quasar",
        sigma_outer=0.88,
        sigma_inner=0.58,
        pole_angle_deg=40.0,
        source_rotation_deg=0.0,
        polarization="azimuthal",
        immersion_index=1.44,
        tags=["193i", "immersion", "via-layer", "contact"],
        rects=[
            RectFeature("viaTL", -175.0, 175.0, 110.0, 110.0, 1, "main"),
            RectFeature("viaTR", 175.0, 175.0, 110.0, 110.0, 1, "main"),
            RectFeature("viaBL", -175.0, -175.0, 110.0, 110.0, 1, "main"),
            RectFeature("viaBR", 175.0, -175.0, 110.0, 110.0, 1, "main"),
        ],
        outer_corners=[
            (-230.0, 230.0, -1, 1), (-120.0, 230.0, 1, 1), (-230.0, 120.0, -1, -1), (-120.0, 120.0, 1, -1),
            (120.0, 230.0, -1, 1), (230.0, 230.0, 1, 1), (120.0, 120.0, -1, -1), (230.0, 120.0, 1, -1),
            (-230.0, -120.0, -1, 1), (-120.0, -120.0, 1, 1), (-230.0, -230.0, -1, -1), (-120.0, -230.0, 1, -1),
            (120.0, -120.0, -1, 1), (230.0, -120.0, 1, 1), (120.0, -230.0, -1, -1), (230.0, -230.0, 1, -1),
        ],
        line_ends=[],
        sraf_slots=[
            (0.0, 420.0, 520.0, 32.0),
            (0.0, -420.0, 520.0, 32.0),
            (-420.0, 0.0, 32.0, 520.0),
            (420.0, 0.0, 32.0, 520.0),
        ],
    ),
    "isolated_bar": LayoutSpec(
        id="isolated_bar",
        name="Isolated Chrome Bar (Synopsys FIRM)",
        category="Corner Rounding & Pullback",
        description="Synopsys S-Litho FIRM reference bar (1000 x 2000 nm). Exhibits classic corner rounding and line-end shortening without corner serifs.",
        window_nm=3200.0,
        wavelength_nm=405.0,
        na=0.40,
        dose_nominal=45.0,
        defocus_delta_nm=250.0,
        dose_delta_pct=8.0,
        epe_spec_nm=45.0,
        tags=["synopsys-firm", "serifs", "pullback"],
        rects=[
            RectFeature("mainBar", 0.0, 0.0, 1000.0, 2000.0, 1, "main"),
        ],
        outer_corners=[
            (-500.0, 1000.0, -1, 1),
            (500.0, 1000.0, 1, 1),
            (-500.0, -1000.0, -1, -1),
            (500.0, -1000.0, 1, -1),
        ],
        line_ends=[
            (0.0, 1000.0, "N", 1000.0),
            (0.0, -1000.0, "S", 1000.0),
        ],
        sraf_slots=[
            (-880.0, 0.0, 140.0, 1800.0),
            (880.0, 0.0, 140.0, 1800.0),
        ],
    ),
    "h_bar_pullback": LayoutSpec(
        id="h_bar_pullback",
        name="H-Gate / Asymmetric Line-End (OPC Classic)",
        category="Line-End Pullback & Bridging",
        description="Textbook OPC H-structure with opposing vertical rails and central crossbar. Tests simultaneous line-end pullback, inner-corner fill-in, and narrow-gap bridging.",
        window_nm=3200.0,
        wavelength_nm=405.0,
        na=0.40,
        dose_nominal=45.0,
        defocus_delta_nm=250.0,
        dose_delta_pct=8.0,
        epe_spec_nm=50.0,
        tags=["opc-classic", "hammerheads", "mousebites"],
        rects=[
            RectFeature("leftRail", -650.0, 0.0, 420.0, 1900.0, 1, "main"),
            RectFeature("rightRail", 650.0, 0.0, 420.0, 1900.0, 1, "main"),
            RectFeature("crossBar", 0.0, 0.0, 880.0, 420.0, 1, "main"),
        ],
        outer_corners=[
            (-860.0, 950.0, -1, 1), (-440.0, 950.0, 1, 1),
            (-860.0, -950.0, -1, -1), (-440.0, -950.0, 1, -1),
            (440.0, 950.0, -1, 1), (860.0, 950.0, 1, 1),
            (440.0, -950.0, -1, -1), (860.0, -950.0, 1, -1),
        ],
        inner_corners=[
            (-440.0, 210.0, 1, 1), (-440.0, -210.0, 1, -1),
            (440.0, 210.0, -1, 1), (440.0, -210.0, -1, -1),
        ],
        line_ends=[
            (-650.0, 950.0, "N", 420.0), (-650.0, -950.0, "S", 420.0),
            (650.0, 950.0, "N", 420.0), (650.0, -950.0, "S", 420.0),
        ],
        sraf_slots=[
            (-1180.0, 0.0, 130.0, 1750.0),
            (1180.0, 0.0, 130.0, 1750.0),
        ],
    ),
    "l_bend_elbow": LayoutSpec(
        id="l_bend_elbow",
        name="90-Degree Metal Elbow (Serifs + Mousebite)",
        category="Corner Fidelity",
        description="Right-angle interconnect elbow. Requires outer corner serifs, inner corner mousebite notch, and hammerhead line-end extensions.",
        window_nm=3200.0,
        wavelength_nm=405.0,
        na=0.40,
        dose_nominal=45.0,
        defocus_delta_nm=250.0,
        dose_delta_pct=8.0,
        epe_spec_nm=50.0,
        tags=["elbow", "mousebite", "serifs", "hammerhead"],
        rects=[
            RectFeature("vertArm", -450.0, 150.0, 520.0, 1800.0, 1, "main"),
            RectFeature("horizArm", 200.0, -490.0, 1820.0, 520.0, 1, "main"),
        ],
        outer_corners=[
            (-710.0, -750.0, -1, -1),
            (-710.0, 1050.0, -1, 1), (-190.0, 1050.0, 1, 1),
            (1110.0, -750.0, 1, -1), (1110.0, -230.0, 1, 1),
        ],
        inner_corners=[
            (-190.0, -230.0, 1, 1),
        ],
        line_ends=[
            (-450.0, 1050.0, "N", 520.0),
            (1110.0, -490.0, "E", 520.0),
        ],
        sraf_slots=[
            (-1040.0, 150.0, 130.0, 1650.0),
            (200.0, -1080.0, 1650.0, 130.0),
        ],
    ),
    "dense_lines_sraf": LayoutSpec(
        id="dense_lines_sraf",
        name="Dense 3-Line Grating (Proximity & SRAF)",
        category="Pitch Proximity & Process Window",
        description="Three parallel metal tracks with pitch=920 nm. Center track sees symmetric neighbors while outer tracks suffer asymmetric proximity bias and defocus PVBand drift.",
        window_nm=3200.0,
        wavelength_nm=405.0,
        na=0.40,
        dose_nominal=45.0,
        defocus_delta_nm=250.0,
        dose_delta_pct=8.0,
        epe_spec_nm=45.0,
        tags=["dense-pitch", "sraf", "pvband"],
        rects=[
            RectFeature("lineLeft", -820.0, 0.0, 440.0, 1900.0, 1, "main"),
            RectFeature("lineMid", 0.0, 0.0, 440.0, 1900.0, 1, "main"),
            RectFeature("lineRight", 820.0, 0.0, 440.0, 1900.0, 1, "main"),
        ],
        outer_corners=[
            (-1040.0, 950.0, -1, 1), (-600.0, 950.0, 1, 1),
            (-1040.0, -950.0, -1, -1), (-600.0, -950.0, 1, -1),
            (-220.0, 950.0, -1, 1), (220.0, 950.0, 1, 1),
            (-220.0, -950.0, -1, -1), (220.0, -950.0, 1, -1),
            (600.0, 950.0, -1, 1), (1040.0, 950.0, 1, 1),
            (600.0, -950.0, -1, -1), (1040.0, -950.0, 1, -1),
        ],
        line_ends=[
            (-820.0, 950.0, "N", 440.0), (-820.0, -950.0, "S", 440.0),
            (0.0, 950.0, "N", 440.0), (0.0, -950.0, "S", 440.0),
            (820.0, 950.0, "N", 440.0), (820.0, -950.0, "S", 440.0),
        ],
        sraf_slots=[
            (-1320.0, 0.0, 120.0, 1800.0),
            (1320.0, 0.0, 120.0, 1800.0),
        ],
    ),
    "t_junction": LayoutSpec(
        id="t_junction",
        name="T-Junction Interconnect Hotspot",
        category="2D Hotspot & Pinching",
        description="T-branch metal interconnect combining inner corner bridging with three exposed line ends prone to severe pullback.",
        window_nm=3200.0,
        wavelength_nm=405.0,
        na=0.40,
        dose_nominal=45.0,
        defocus_delta_nm=250.0,
        dose_delta_pct=8.0,
        epe_spec_nm=50.0,
        tags=["hotspot", "t-junction", "lithobench-style"],
        rects=[
            RectFeature("topBar", 0.0, 620.0, 1960.0, 480.0, 1, "main"),
            RectFeature("stemBar", 0.0, -280.0, 480.0, 1340.0, 1, "main"),
        ],
        outer_corners=[
            (-980.0, 860.0, -1, 1), (-980.0, 380.0, -1, -1),
            (980.0, 860.0, 1, 1), (980.0, 380.0, 1, -1),
            (-240.0, -950.0, -1, -1), (240.0, -950.0, 1, -1),
        ],
        inner_corners=[
            (-240.0, 380.0, -1, -1),
            (240.0, 380.0, 1, -1),
        ],
        line_ends=[
            (-980.0, 620.0, "W", 480.0),
            (980.0, 620.0, "E", 480.0),
            (0.0, -950.0, "S", 480.0),
        ],
        sraf_slots=[
            (0.0, 1180.0, 1800.0, 130.0),
            (-640.0, -320.0, 130.0, 1150.0),
            (640.0, -320.0, 130.0, 1150.0),
        ],
    ),
    "contact_array_2x2": LayoutSpec(
        id="contact_array_2x2",
        name="2x2 Contact / Via Pillar Array",
        category="Via / Contact Lithography",
        description="2x2 array of 560 nm square features (MaskOpt / LithoBench via-layer style). Severe 2D area shrinkage and circularization without aggressive corner serifs & bias.",
        window_nm=3200.0,
        wavelength_nm=405.0,
        na=0.40,
        dose_nominal=45.0,
        defocus_delta_nm=250.0,
        dose_delta_pct=8.0,
        epe_spec_nm=45.0,
        tags=["via-layer", "maskopt-style", "contact"],
        rects=[
            RectFeature("viaTL", -580.0, 580.0, 560.0, 560.0, 1, "main"),
            RectFeature("viaTR", 580.0, 580.0, 560.0, 560.0, 1, "main"),
            RectFeature("viaBL", -580.0, -580.0, 560.0, 560.0, 1, "main"),
            RectFeature("viaBR", 580.0, -580.0, 560.0, 560.0, 1, "main"),
        ],
        outer_corners=[
            (-860.0, 860.0, -1, 1), (-300.0, 860.0, 1, 1), (-860.0, 300.0, -1, -1), (-300.0, 300.0, 1, -1),
            (300.0, 860.0, -1, 1), (860.0, 860.0, 1, 1), (300.0, 300.0, -1, -1), (860.0, 300.0, 1, -1),
            (-860.0, -300.0, -1, 1), (-300.0, -300.0, 1, 1), (-860.0, -860.0, -1, -1), (-300.0, -860.0, 1, -1),
            (300.0, -300.0, -1, 1), (860.0, -300.0, 1, 1), (300.0, -860.0, -1, -1), (860.0, -860.0, 1, -1),
        ],
        line_ends=[],
        sraf_slots=[
            (0.0, 1220.0, 1600.0, 120.0),
            (0.0, -1220.0, 1600.0, 120.0),
            (-1220.0, 0.0, 120.0, 1600.0),
            (1220.0, 0.0, 120.0, 1600.0),
        ],
    ),
}


def get_layout(layout_id: str) -> LayoutSpec:
    if layout_id not in BENCHMARK_LAYOUTS:
        raise KeyError(f"Unknown layout_id '{layout_id}'. Available: {list(BENCHMARK_LAYOUTS)}")
    return BENCHMARK_LAYOUTS[layout_id]


def list_layouts() -> List[Dict[str, Any]]:
    return [spec.to_summary() for spec in BENCHMARK_LAYOUTS.values()]


def rasterize_rects(
    rects: List[RectFeature],
    window_nm: float,
    grid_size: int = 128,
) -> np.ndarray:
    """Rasterize RectFeature list onto a [grid_size, grid_size] float32 binary grid.

    Axis convention: row 0 = +window/2 (top, +Y), col 0 = -window/2 (left, -X),
    so images render upright naturally in standard image viewers and Canvas.
    """
    half = window_nm / 2.0
    xs = np.linspace(-half, half, grid_size, endpoint=False) + (window_nm / grid_size) * 0.5
    ys = np.linspace(half, -half, grid_size, endpoint=False) - (window_nm / grid_size) * 0.5
    xx, yy = np.meshgrid(xs, ys)

    canvas = np.zeros((grid_size, grid_size), dtype=np.float32)
    # Apply additive (+1) features first, then subtractive (-1, e.g. mousebites)
    for r in rects:
        if r.polarity > 0:
            x0, y0, x1, y1 = r.bounds
            mask = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
            canvas[mask] = 1.0
    for r in rects:
        if r.polarity < 0:
            x0, y0, x1, y1 = r.bounds
            mask = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
            canvas[mask] = 0.0
    return canvas


def clean_ilt_mask_mrc(
    mask: np.ndarray,
    max_hole_px: int = 12,
    min_speck_px: int = 3,
) -> np.ndarray:
    """Clean freeform pixel-level ILT masks for mask-shop MRC manufacturability.

    1. Fills tiny enclosed sub-resolution pinholes inside chrome (<= max_hole_px) that cannot
       be manufactured reliably and inflate e-beam shot count without aiding aerial contrast.
    2. Drops tiny isolated 1-2 px floating noise specks (< min_speck_px) while preserving
       larger emergent non-printing SRAFs and all connected main chrome shapes.
    """
    bw = (mask >= 0.5)
    cleaned = bw.copy()

    # 1. Fill enclosed interior chrome pinholes (ignore background components touching borders)
    if max_hole_px > 0:
        inv_lbl, n_holes = ndimage.label(~cleaned)
        if n_holes > 0:
            border_labels = (
                set(inv_lbl[0, :].tolist())
                | set(inv_lbl[-1, :].tolist())
                | set(inv_lbl[:, 0].tolist())
                | set(inv_lbl[:, -1].tolist())
            )
            counts = np.bincount(inv_lbl.ravel())
            for lb in range(1, n_holes + 1):
                if lb not in border_labels and counts[lb] <= max_hole_px:
                    cleaned[inv_lbl == lb] = True

    # 2. Remove tiny isolated floating specks (< min_speck_px)
    if min_speck_px > 1:
        fg_lbl, n_fg = ndimage.label(cleaned)
        if n_fg > 0:
            counts = np.bincount(fg_lbl.ravel())
            for lb in range(1, n_fg + 1):
                if counts[lb] < min_speck_px:
                    cleaned[fg_lbl == lb] = False

    return cleaned.astype(np.float32)


def rects_from_binary_mask(
    mask: np.ndarray,
    window_nm: float,
    threshold: float = 0.5,
    max_rects: int = 2000,
) -> List[RectFeature]:
    """Convert a 2D binary mask (e.g. from ILT or uploaded PNG) into merged horizontal strip rectangles.

    Uses lossless stride=1 RLE by default (max_rects=2000) so exported GDSII and S-Litho masks
    match the simulated 128x128 pixel grid bit-for-bit (0 pixel aliasing). If a tight rectangle
    budget forces coarsening, uses area-preserving block averaging (>= 0.5) rather than point decimation.
    """
    h, w = mask.shape
    bw = (mask >= threshold).astype(np.uint8)
    half = window_nm / 2.0

    stride = 1
    while True:
        if stride == 1:
            sub = bw
        else:
            # Area-preserving block mean (avoids catastrophic point-decimation aliasing of narrow lines)
            sh_t = max(1, h // stride)
            sw_t = max(1, w // stride)
            crop = bw[: sh_t * stride, : sw_t * stride].reshape(sh_t, stride, sw_t, stride)
            sub = (crop.mean(axis=(1, 3)) >= 0.5).astype(np.uint8)
        sh, sw = sub.shape
        sdx = window_nm / sw
        sdy = window_nm / sh
        rects: List[RectFeature] = []
        idx = 0
        # Run-length encode each row, then merge identical horizontal spans vertically
        active_spans: Dict[Tuple[int, int], Tuple[int, int]] = {}
        finished: List[Tuple[int, int, int, int]] = []  # (c0, c1, r0, r1)

        for r in range(sh):
            row = sub[r]
            row_spans = set()
            c = 0
            while c < sw:
                if row[c]:
                    c0 = c
                    while c < sw and row[c]:
                        c += 1
                    row_spans.add((c0, c))
                else:
                    c += 1
            for span in list(active_spans.keys()):
                if span not in row_spans:
                    r0, r1 = active_spans.pop(span)
                    finished.append((span[0], span[1], r0, r1))
            for span in row_spans:
                if span in active_spans:
                    r0, _ = active_spans[span]
                    active_spans[span] = (r0, r + 1)
                else:
                    active_spans[span] = (r, r + 1)

        for span, (r0, r1) in active_spans.items():
            finished.append((span[0], span[1], r0, r1))

        if len(finished) <= max_rects or stride >= 8:
            for c0, c1, r0, r1 in finished:
                x0 = -half + c0 * sdx
                x1 = -half + c1 * sdx
                y1 = half - r0 * sdy
                y0 = half - r1 * sdy
                rects.append(
                    RectFeature(
                        name=f"iltR{idx}",
                        cx=round((x0 + x1) / 2.0, 2),
                        cy=round((y0 + y1) / 2.0, 2),
                        width=round(x1 - x0, 2),
                        height=round(y1 - y0, 2),
                        polarity=1,
                        role="ilt",
                    )
                )
                idx += 1
            return rects
        stride += 1


def recommend_exposure_for_layout(spec: LayoutSpec) -> Dict[str, Any]:
    """Physically analyze a mask's minimum feature CD, spacing, and X/Y orientation to recommend optimal exposure.

    Uses the Rayleigh resolution criterion (R = k1 * lambda / NA) and directional spatial frequency content:
      - Vertical-dominant gratings -> Dipole-X (off-axis poles perpendicular to lines)
      - Horizontal-dominant gratings -> Dipole-Y
      - Dense 2D Manhattan X+Y interconnects -> Quadrupole or 45-deg Quasar
      - Isolated bars / 2D via arrays -> Annular OAI for balanced corner contrast & DOF
      - Automatically steps scanner wavelength/NA from 405nm i-Line -> 248nm KrF -> 193nm ArF -> 193i Immersion
        whenever min_cd_nm would melt into a blob under 405nm/NA 0.40.
    """
    main_rects = [r for r in spec.rects if r.polarity > 0]
    if not main_rects:
        return {
            "source_type": "annular", "wavelength_nm": 405.0, "na": 0.40, "immersion_index": 1.0,
            "sigma_outer": 0.80, "sigma_inner": 0.48, "pole_angle_deg": 45.0, "source_rotation_deg": 0.0,
            "polarization": "unpolarized", "dose_nominal": 45.0, "defocus_delta_nm": 250.0, "dose_delta_pct": 8.0,
            "min_cd_nm": 400.0, "orientation": "balanced", "scanner_node": "405 nm g/h-Line",
            "reason": "Default annular OAI setup.",
        }

    min_cd = min(min(r.width, r.height) for r in main_rects)
    square_cnt = sum(1 for r in main_rects if 0.72 <= (r.width / max(r.height, 1.0)) <= 1.38)
    n_feats = len(main_rects)

    # Measure TRUE vertical vs. horizontal silicon wall length on the unified rasterized mask
    # (immune to .glp / .gds polygon-to-horizontal-strip slicing artifacts!)
    target_grid = rasterize_rects(spec.rects, spec.window_nm, grid_size=128)
    vert_edges = float(np.sum(np.abs(np.diff(target_grid, axis=1))))
    horiz_edges = float(np.sum(np.abs(np.diff(target_grid, axis=0))))
    vh_ratio = vert_edges / max(horiz_edges, 1e-6)

    # Estimate minimum inter-feature edge-to-edge gap for dense pitch detection
    min_gap = spec.window_nm
    for i in range(min(n_feats, 40)):
        ax0, ay0, ax1, ay1 = main_rects[i].bounds
        for j in range(i + 1, min(n_feats, 40)):
            bx0, by0, bx1, by1 = main_rects[j].bounds
            gx = max(0.0, max(bx0 - ax1, ax0 - bx1))
            gy = max(0.0, max(by0 - ay1, ay0 - by1))
            if gx > 5.0 and gy == 0.0:
                min_gap = min(min_gap, gx)
            elif gy > 5.0 and gx == 0.0:
                min_gap = min(min_gap, gy)
    eff_cd = min(min_cd, min_gap) if min_gap < spec.window_nm * 0.9 else min_cd

    # 1. Choose Scanner Node (Wavelength, NA, Immersion, Defocus) via Rayleigh resolution (0.5 * lambda / NA <= eff_cd)
    if eff_cd < 200.0 or (n_feats >= 6 and min_cd < 260.0):
        lam, na, imm, defoc = 193.0, 1.35, 1.44, 80.0
        node = "193i ArF Immersion (Water n=1.44)"
    elif eff_cd < 340.0:
        lam, na, imm, defoc = 193.0, 0.85, 1.00, 120.0
        node = "193 nm ArF Dry DUV"
    elif eff_cd < 420.0:
        lam, na, imm, defoc = 248.0, 0.70, 1.00, 180.0
        node = "248 nm KrF DUV"
    else:
        lam, na, imm, defoc = 405.0, 0.45, 1.00, 220.0
        node = "405 nm i-Line / FIRM"

    # 2. Choose Optimal Illumination Pupil Shape from True Unified Edge Orientation (V/H wall ratio)
    if square_cnt == n_feats and n_feats >= 2:
        stype, si, so, pol, ang = "quasar", 0.55, 0.88, "azimuthal", 40.0
        orient = f"2D contact/via array (V/H={vh_ratio:.2f})"
        why_shape = "Quasar 45° 4-arc illumination sharpens 2D square contact pillars symmetrically."
    elif n_feats == 1:
        stype, si, so, pol, ang = "annular", 0.48, 0.82, "unpolarized", 45.0
        orient = f"isolated feature (V/H={vh_ratio:.2f})"
        why_shape = "Annular ring illumination improves corner fidelity and depth-of-focus over conventional disk."
    elif vh_ratio > 2.8:
        stype, si, so, pol, ang = "dipole_x", 0.52, 0.88, "te", 48.0
        orient = f"1D vertical grating (V/H={vh_ratio:.2f})"
        why_shape = "Dipole-X concentrates light perpendicular to vertical bars for maximum edge contrast."
    elif vh_ratio < (1.0 / 2.8):
        stype, si, so, pol, ang = "dipole_y", 0.52, 0.88, "te", 48.0
        orient = f"1D horizontal grating (V/H={vh_ratio:.2f})"
        why_shape = "Dipole-Y concentrates light perpendicular to horizontal bars for maximum edge contrast."
    else:
        stype = "quasar" if lam <= 193.0 else "quadrupole"
        si, so, pol, ang = (0.58, 0.90, "azimuthal" if imm > 1.0 else "te", 40.0)
        orient = f"2D Manhattan X+Y layout (V/H={vh_ratio:.2f})"
        why_shape = f"{stype.title()} 4-pole illumination resolves both horizontal and vertical walls without cross-axis bridging."

    rayleigh_nm = round(0.5 * lam / na, 1)
    reason = (
        f"{node} (λ={lam:.0f}nm, NA={na:.2f}, Rayleigh≈{rayleigh_nm}nm) matches min feature/gap {eff_cd:.0f}nm "
        f"({orient}). {why_shape}"
    )
    return {
        "wavelength_nm": lam,
        "na": na,
        "immersion_index": imm,
        "source_type": stype,
        "sigma_outer": so,
        "sigma_inner": si,
        "pole_angle_deg": ang,
        "source_rotation_deg": 0.0,
        "polarization": pol,
        "dose_nominal": 45.0,
        "defocus_delta_nm": defoc,
        "dose_delta_pct": 8.0,
        "min_cd_nm": round(eff_cd, 1),
        "rayleigh_limit_nm": rayleigh_nm,
        "orientation": orient,
        "scanner_node": node,
        "reason": reason,
    }
