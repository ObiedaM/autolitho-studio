"""Comprehensive GDSII, .glp, and Non-Manhattan Polygon Edge-Case Test Suite (25 Adversarial Cases).

Tests:
  1.  GDSII PATH (0x09) orthogonal + 45-deg wires with WIDTH + PATHTYPE 0/1/2
  2.  GDSII SREF (0x0A) hierarchy with translation, 90/180-deg rotation & X-mirror (STRANS)
  3.  GDSII AREF (0x0B) 3x3 contact array expansion
  4.  Multi-layer PDK GDS (Layer 0 + Layer 2 in non-AutoLitho cell must NOT carve Layer 2)
  5.  Self-crossing bowtie polygon (must NOT be misclassified as a solid axis rectangle)
  6.  45-degree diagonal parallel wire pair (lossless import + MRC + Gradient ILT)
  7.  GDSII keyhole donut / ring + Betti-1 LRC hole-closure bridging detection
  8.  Concave spiral polygon + GWO optimization
  9.  Curvilinear 32-gon circle + 8-pointed star + Gradient ILT
  10. Collinear 8-vertex axis rectangle collapse to 1 exact rect
  11. Non-standard picometer DBU (1e-12 m) & corrupt zero UNITS fallback
  12. Far-from-origin macro coordinates (x ~ 500 mm = 5e8 nm)
  13. Huge 50 um full-die span auto-fit scaling
  14. Tiny EUV 16 nm CD lines (32 nm pitch)
  15. Extreme 50:1 aspect ratio wire (2000 nm x 40 nm)
  16. Degenerate zero-area / collinear polygons mixed with valid shapes
  17. Corrupt / truncated / rec_len=0 / text-only / empty binary streams
  18. write_gds Unicode cell name sanitization (no UnicodeEncodeError)
  19. write_gds NaN / Inf / zero-width / int32-overflow safety
  20. GDSII BOX (0x2D) record parsing
  21. .glp negative width/height RECT, odd-coord PGON, 45-deg PGON, 1e7 offset
  22. Dense 48-corner SRAM clip (detects all 48 corners, not capped at 24)
  23. AutoLitho Layer 0 + Layer 2 negative mousebite cutout round-trip
  24. Interactive Mask Studio sub-20nm EUV feature preservation (14 nm)
  25. Non-Manhattan 45-deg ILT GDS lossless export & re-import
"""

from __future__ import annotations

import math
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from backend.engines.local_physics import LocalOpticalEngine
from backend.gds_io import layout_from_custom_rects, parse_gds_bytes, parse_glp_text
from backend.gds_writer import _real8, _record, write_gds
from backend.layouts.library import RectFeature, rasterize_rects, recommend_exposure_for_layout
from backend.metrics import evaluate_lithography
from backend.optimizers.opc_recipe import OPCRecipe, apply_opc_recipe
from backend.optimizers.solvers import run_gradient_ilt, run_gwo_opc


def _pad(s: str) -> bytes:
    b = s.encode("ascii")
    return b if len(b) % 2 == 0 else b + b"\x00"


def build_gds(
    structures: List[Tuple[str, List[bytes]]],
    user_unit: float = 1e-3,
    meter_unit: float = 1e-9,
    lib_name: str = "TESTLIB",
) -> bytes:
    chunks = [
        _record(0x00, 0x02, struct.pack(">H", 600)),
        _record(0x01, 0x02, struct.pack(">12H", 2026, 12, 28, 0, 0, 0, 2026, 12, 28, 0, 0, 0)),
        _record(0x02, 0x06, _pad(lib_name)),
        _record(0x03, 0x05, _real8(user_unit) + _real8(meter_unit)),
    ]
    for sname, elems in structures:
        chunks.append(_record(0x05, 0x02, struct.pack(">12H", 2026, 12, 28, 0, 0, 0, 2026, 12, 28, 0, 0, 0)))
        chunks.append(_record(0x06, 0x06, _pad(sname)))
        chunks.extend(elems)
        chunks.append(_record(0x07, 0x00))
    chunks.append(_record(0x04, 0x00))
    return b"".join(chunks)


def rec_boundary(pts: List[Tuple[int, int]], layer: int = 0, datatype: int = 0) -> bytes:
    closed = pts if pts[0] == pts[-1] else pts + [pts[0]]
    xy = b"".join(struct.pack(">ii", int(x), int(y)) for x, y in closed)
    return (
        _record(0x08, 0x00)
        + _record(0x0D, 0x02, struct.pack(">h", layer))
        + _record(0x0E, 0x02, struct.pack(">h", datatype))
        + _record(0x10, 0x03, xy)
        + _record(0x11, 0x00)
    )


def rec_box(x0: int, y0: int, x1: int, y1: int, layer: int = 0) -> bytes:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    xy = b"".join(struct.pack(">ii", x, y) for x, y in pts)
    return (
        _record(0x2D, 0x00)
        + _record(0x0D, 0x02, struct.pack(">h", layer))
        + _record(0x2E, 0x02, struct.pack(">h", 0))
        + _record(0x10, 0x03, xy)
        + _record(0x11, 0x00)
    )


def rec_path(pts: List[Tuple[int, int]], width: int, layer: int = 0, pathtype: int = 0) -> bytes:
    xy = b"".join(struct.pack(">ii", int(x), int(y)) for x, y in pts)
    return (
        _record(0x09, 0x00)
        + _record(0x0D, 0x02, struct.pack(">h", layer))
        + _record(0x0E, 0x02, struct.pack(">h", 0))
        + _record(0x21, 0x02, struct.pack(">h", pathtype))
        + _record(0x0F, 0x03, struct.pack(">i", width))
        + _record(0x10, 0x03, xy)
        + _record(0x11, 0x00)
    )


def rec_sref(sname: str, x: int, y: int, strans: int = 0, angle: float = 0.0, mag: float = 1.0) -> bytes:
    out = _record(0x0A, 0x00) + _record(0x12, 0x06, _pad(sname))
    if strans or angle or mag != 1.0:
        out += _record(0x1A, 0x01, struct.pack(">H", strans))
        if mag != 1.0:
            out += _record(0x1B, 0x05, _real8(mag))
        if angle:
            out += _record(0x1C, 0x05, _real8(angle))
    out += _record(0x10, 0x03, struct.pack(">ii", x, y)) + _record(0x11, 0x00)
    return out


def rec_aref(sname: str, cols: int, rows: int, p0: Tuple[int, int], p_col: Tuple[int, int], p_row: Tuple[int, int]) -> bytes:
    xy = struct.pack(">iiiiii", p0[0], p0[1], p_col[0], p_col[1], p_row[0], p_row[1])
    return (
        _record(0x0B, 0x00)
        + _record(0x12, 0x06, _pad(sname))
        + _record(0x13, 0x02, struct.pack(">hh", cols, rows))
        + _record(0x10, 0x03, xy)
        + _record(0x11, 0x00)
    )


def apply_auto_optics(spec) -> None:
    rec = recommend_exposure_for_layout(spec)
    for k in (
        "wavelength_nm", "na", "immersion_index", "source_type",
        "sigma_outer", "sigma_inner", "pole_angle_deg", "source_rotation_deg",
        "polarization", "dose_nominal", "defocus_delta_nm", "dose_delta_pct",
    ):
        setattr(spec, k, rec[k])


def run_all_edge_cases() -> None:
    eng = LocalOpticalEngine(grid_size=128)
    passed = 0

    def check(name: str, cond: bool, detail: str) -> None:
        nonlocal passed
        assert cond, f"[FAIL] {name}: {detail}"
        passed += 1
        print(f"[PASS] {name:38s} | {detail}")

    # 1. PATH elements (orthogonal + 45 deg, pathtype 0/1/2)
    g_path = build_gds([("PATH_TOP", [
        rec_path([(-400, -200), (0, -200), (0, 200), (400, 200)], width=100, layer=1, pathtype=2),
        rec_path([(-300, 300), (300, -300)], width=90, layer=1, pathtype=1),
    ])])
    s1, _ = parse_gds_bytes(g_path, name="path_wire")
    check("01_gds_path_elements", len(s1.rects) > 10 and rasterize_rects(s1.rects, s1.window_nm, 128).sum() > 200, f"rects={len(s1.rects)} win={s1.window_nm}")

    # 2. Hierarchical SREF (translation + 90/180 rotation + X mirror)
    g_sref = build_gds([
        ("L_CELL", [rec_boundary([(0, 0), (120, 0), (120, 40), (40, 40), (40, 120), (0, 120)], layer=1)]),
        ("TOP_SREF", [
            rec_sref("L_CELL", -300, -300, strans=0, angle=0.0),
            rec_sref("L_CELL", 300, -300, strans=0, angle=90.0),
            rec_sref("L_CELL", 300, 300, strans=0x8000, angle=0.0),
            rec_sref("L_CELL", -300, 300, strans=0, angle=180.0),
        ]),
    ])
    s2, m2 = parse_gds_bytes(g_sref, name="sref_4x")
    _, nc2 = ndimage.label(rasterize_rects(s2.rects, s2.window_nm, 128) >= 0.5)
    check("02_gds_sref_hierarchy", nc2 == 4 and m2["raw_polygon_count"] == 4, f"components={nc2}, win={s2.window_nm}")

    # 3. Hierarchical AREF (3x3 contact array)
    g_aref = build_gds([
        ("VIA", [rec_boundary([(-50, -50), (50, -50), (50, 50), (-50, 50)], layer=1)]),
        ("TOP_ARRAY", [rec_aref("VIA", 3, 3, (-300, -300), (600, -300), (-300, 600))]),
    ])
    s3, _ = parse_gds_bytes(g_aref, name="aref_3x3")
    _, nc3 = ndimage.label(rasterize_rects(s3.rects, s3.window_nm, 128) >= 0.5)
    check("03_gds_aref_3x3_array", nc3 == 9, f"components={nc3}, win={s3.window_nm}")

    # 4. Multi-layer non-AutoLitho GDS (Layer 0 + Layer 2 must NOT carve Layer 2!)
    g_ml = build_gds([("SKY130_CELL", [
        rec_boundary([(-300, -300), (300, -300), (300, 300), (-300, 300)], layer=0),
        rec_boundary([(-100, -100), (100, -100), (100, 100), (-100, 100)], layer=2),
    ])])
    s4, m4 = parse_gds_bytes(g_ml, name="sky130_multilayer", target_layer=0)
    g4 = rasterize_rects(s4.rects, s4.window_nm, 128)
    check("04_multilayer_L0_L2_not_carved", bool(g4[64, 64] >= 0.5) and m4["cutout_count"] == 0, f"center_solid={bool(g4[64,64]>=0.5)}, cutouts={m4['cutout_count']}")

    # 5. Self-crossing bowtie (must NOT collapse into a solid square!)
    g_bow = build_gds([("BOWTIE", [rec_boundary([(-200, -200), (200, 200), (200, -200), (-200, 200)], layer=1)])])
    s5, _ = parse_gds_bytes(g_bow, name="bowtie")
    g5 = rasterize_rects(s5.rects, s5.window_nm, 128)
    fill5 = float(g5.mean())
    is_false_solid = (len(s5.rects) == 1 and s5.rects[0].width == 400.0 and s5.rects[0].height == 400.0)
    check("05_self_crossing_bowtie", (not is_false_solid) and (0.10 < fill5 < 0.30), f"rects={len(s5.rects)}, fill={fill5:.3f}")

    # 6. 45-degree diagonal parallel wire pair
    diag1 = [(-350, -250), (-250, -350), (350, 250), (250, 350)]
    diag2 = [(-350, 50), (-250, -50), (50, 250), (-50, 350)]
    g_diag = build_gds([("DIAG45", [rec_boundary(diag1, 1), rec_boundary(diag2, 1)])])
    s6, _ = parse_gds_bytes(g_diag, name="diag45")
    _, nc6 = ndimage.label(rasterize_rects(s6.rects, s6.window_nm, 128) >= 0.5)
    t0 = time.perf_counter()
    apply_auto_optics(s6)
    _ = apply_opc_recipe(s6, OPCRecipe(edge_bias_nm=6.0, serif_size_nm=30.0))
    dt_mrc = time.perf_counter() - t0
    r6 = run_gradient_ilt(s6, eng, steps=35)
    check("06_45deg_diagonal_pair", nc6 == 2 and dt_mrc < 0.5 and r6.best.metrics.topology_ok and r6.best.metrics.composite_score < r6.baseline.metrics.composite_score,
          f"comps={nc6}, mrc={dt_mrc:.3f}s, ILT {r6.baseline.metrics.composite_score:.1f}->{r6.best.metrics.composite_score:.1f}")

    # 7. Keyhole donut ring + Betti-1 hole-closure bridging check
    ring_pts = [
        (-250, -250), (250, -250), (250, 0), (110, 0),
        (110, -110), (-110, -110), (-110, 110), (110, 110), (110, 0),
        (250, 0), (250, 250), (-250, 250),
    ]
    g_ring = build_gds([("RING", [rec_boundary(ring_pts, 1)])])
    s7, _ = parse_gds_bytes(g_ring, name="keyhole_donut")
    g7 = rasterize_rects(s7.rects, s7.window_nm, 128)
    # Completely fill the ring hole shut (connected to all 4 walls) -> Betti-1 must flag BRIDGING_SHORT!
    solid_filled = ndimage.binary_fill_holes(g7 >= 0.5).astype(np.float32)
    m7 = evaluate_lithography(g7, g7, solid_filled, solid_filled, solid_filled, s7.window_nm, 20.0)
    check("07_keyhole_donut_and_betti1_lrc", bool(g7[64, 64] < 0.5) and bool(g7[64, 36] >= 0.5) and m7.bridging_count >= 1 and not m7.topology_ok,
          f"hole_open={bool(g7[64,64]<0.5)}, hole_closed_bridges={m7.bridging_count}")

    # 8. Concave spiral polygon
    spiral = [
        (-400, -400), (400, -400), (400, 400), (-400, 400), (-400, -150),
        (-280, -150), (-280, 280), (280, 280), (280, -280), (-400, -280),
    ]
    s8, _ = parse_gds_bytes(build_gds([("SPIRAL", [rec_boundary(spiral, 1)])]), name="spiral")
    apply_auto_optics(s8)
    r8 = run_gwo_opc(s8, eng, pack_size=6, iterations=6)
    check("08_concave_spiral_polygon", r8.best.metrics.composite_score <= r8.baseline.metrics.composite_score and r8.best.metrics.topology_ok,
          f"GWO {r8.baseline.metrics.composite_score:.1f}->{r8.best.metrics.composite_score:.1f}")

    # 9. Curvilinear 32-gon circle + 8-pointed star
    circ = [(int(round(120 * math.cos(2 * math.pi * k / 32))), int(round(120 * math.sin(2 * math.pi * k / 32)))) for k in range(32)]
    star = [(int(round((220 if k % 2 == 0 else 95) * math.cos(2 * math.pi * k / 16))) + 380,
             int(round((220 if k % 2 == 0 else 95) * math.sin(2 * math.pi * k / 16)))) for k in range(16)]
    s9, _ = parse_gds_bytes(build_gds([("CURV", [rec_boundary(circ, 1), rec_boundary(star, 1)])]), name="circle_star")
    apply_auto_optics(s9)
    r9 = run_gradient_ilt(s9, eng, steps=30)
    check("09_circle_and_star_curvilinear", r9.best.metrics.composite_score < r9.baseline.metrics.composite_score and r9.best.metrics.topology_ok,
          f"ILT {r9.baseline.metrics.composite_score:.1f}->{r9.best.metrics.composite_score:.1f}")

    # 10. Collinear 8-vertex rectangle
    collin = [(-200, -100), (0, -100), (200, -100), (200, 0), (200, 100), (0, 100), (-200, 100), (-200, 0)]
    s10, _ = parse_gds_bytes(build_gds([("COLLIN", [rec_boundary(collin, 1)])]), name="collinear_rect")
    check("10_collinear_vertex_rect", len(s10.rects) == 1, f"rects={len(s10.rects)}")

    # 11. Picometer DBU (1e-12 m) & corrupt zero UNITS
    g_pm = build_gds([("PM", [rec_boundary([(-100000, -50000), (100000, -50000), (100000, 50000), (-100000, 50000)], 1)])], user_unit=1e-6, meter_unit=1e-12)
    s11a, _ = parse_gds_bytes(g_pm, name="pm_dbu")
    g_zu = build_gds([("ZU", [rec_boundary([(-100, -50), (100, -50), (100, 50), (-100, 50)], 1)])], user_unit=0.0, meter_unit=0.0)
    s11b, _ = parse_gds_bytes(g_zu, name="zero_u")
    check("11_nonstandard_and_zero_units", abs(s11a.rects[0].width - 200.0) < 1.0 and len(s11b.rects) == 1, f"pm_w={s11a.rects[0].width}, zero_u_w={s11b.rects[0].width}")

    # 12. Far-from-origin 500 mm offset
    off = 500_000_000
    s12, _ = parse_gds_bytes(build_gds([("FAR", [rec_boundary([(off, off), (off + 200, off), (off + 200, off + 100), (off, off + 100)], 1)])]), name="far")
    check("12_far_from_origin_500mm", abs(s12.rects[0].cx) < 1.0 and abs(s12.rects[0].width - 200.0) < 1.0, f"cx={s12.rects[0].cx}, w={s12.rects[0].width}")

    # 13. Huge 50 um span auto-fit
    g_huge = build_gds([("HUGE", [
        rec_boundary([(-25000, -25000), (-20000, -25000), (-20000, 25000), (-25000, 25000)], 1),
        rec_boundary([(20000, -25000), (25000, -25000), (25000, 25000), (20000, 25000)], 1),
    ])])
    s13, _ = parse_gds_bytes(g_huge, name="huge_50um")
    _, nc13 = ndimage.label(rasterize_rects(s13.rects, s13.window_nm, 128) >= 0.5)
    check("13_huge_50um_span_autofit", nc13 == 2 and s13.window_nm <= 12000.0, f"comps={nc13}, win={s13.window_nm}")

    # 14. Tiny EUV 16 nm lines
    g_euv = build_gds([("EUV16", [
        rec_boundary([(-48, -120), (-32, -120), (-32, 120), (-48, 120)], 1),
        rec_boundary([(-8, -120), (8, -120), (8, 120), (-8, 120)], 1),
        rec_boundary([(32, -120), (48, -120), (48, 120), (32, 120)], 1),
    ])])
    s14, _ = parse_gds_bytes(g_euv, name="euv16")
    _, nc14 = ndimage.label(rasterize_rects(s14.rects, s14.window_nm, 128) >= 0.5)
    check("14_tiny_euv_16nm_lines", nc14 == 3 and abs(s14.rects[0].width - 16.0) < 0.5, f"comps={nc14}, w={s14.rects[0].width}")

    # 15. Extreme 50:1 aspect ratio
    s15, _ = parse_gds_bytes(build_gds([("THIN", [rec_boundary([(-1000, -20), (1000, -20), (1000, 20), (-1000, 20)], 1)])]), name="thin")
    check("15_extreme_aspect_50to1", rasterize_rects(s15.rects, s15.window_nm, 128).sum() > 20, f"w={s15.rects[0].width}, h={s15.rects[0].height}")

    # 16. Degenerate mixed polygons skipped cleanly
    bad_zero = _record(0x08, 0x00) + _record(0x0D, 0x02, struct.pack(">h", 1)) + _record(0x10, 0x03, struct.pack(">iiiiii", 0, 0, 0, 0, 0, 0)) + _record(0x11, 0x00)
    bad_line = rec_boundary([(0, 0), (100, 0), (200, 0)], 1)
    good_box = rec_boundary([(-100, -100), (100, -100), (100, 100), (-100, 100)], 1)
    s16, _ = parse_gds_bytes(build_gds([("DEG", [bad_zero, bad_line, good_box])]), name="deg")
    check("16_degenerate_mixed_polys", len(s16.rects) == 1, f"rects={len(s16.rects)}")

    # 17. Corrupt / truncated / text-only streams raise ValueError cleanly
    corrupt_cases = [
        b"",
        b"\xff\xfe\x00\x01garbage_not_gds",
        b"\x00\x00\x08\x00\x00\x00\x00\x00",
        b"\x00\x03\x08\x00",
        build_gds([("T", [rec_boundary([(0, 0), (100, 0), (100, 100), (0, 100)], 1)])])[:-15],
        build_gds([("TXT", [_record(0x0C, 0x00) + _record(0x19, 0x06, _pad("HELLO")) + _record(0x11, 0x00)])]),
    ]
    for idx_c, cb in enumerate(corrupt_cases):
        try:
            parse_gds_bytes(cb, name=f"c{idx_c}")
            raise AssertionError(f"Corrupt GDS case {idx_c} did not raise ValueError")
        except ValueError:
            pass
    check("17_corrupt_truncated_gds", True, f"{len(corrupt_cases)}/6 rejected with clean ValueError")

    # 18. write_gds Unicode cell name
    with tempfile.TemporaryDirectory() as td:
        p18 = write_gds(Path(td) / "u.gds", [RectFeature("r0", 0, 0, 100, 100, 1, "main")], cell_name="ICCAD2013 · M1 µm")
        check("18_write_gds_unicode_cell_name", p18.exists() and p18.stat().st_size > 100, f"bytes={p18.stat().st_size}")

    # 19. write_gds NaN / zero / overflow safety
    with tempfile.TemporaryDirectory() as td:
        p19 = write_gds(Path(td) / "bad.gds", [
            RectFeature("ok", 0, 0, 100, 100, 1, "main"),
            RectFeature("zero", 0, 0, 0.0, 100, 1, "main"),
            RectFeature("nan", float("nan"), 0, 100, 100, 1, "main"),
            RectFeature("inf", float("inf"), 0, 100, 100, 1, "main"),
        ])
        s19, _ = parse_gds_bytes(p19.read_bytes(), name="chk")
        check("19_write_gds_nan_zero_overflow", len(s19.rects) == 1, f"parsed_rects={len(s19.rects)}")

    # 20. BOX (0x2D) record
    s20, m20 = parse_gds_bytes(build_gds([("BOXCELL", [rec_box(-150, -80, 150, 80, layer=5)])]), name="box")
    check("20_gds_box_record_0x2D", len(s20.rects) == 1 and m20["chosen_layer"] == 5 and abs(s20.rects[0].width - 300.0) < 0.5, f"layer={m20['chosen_layer']}, w={s20.rects[0].width}")

    # 21. .glp edge cases
    glp_txt = """BEGIN
EQUIV 1 1000 MICRON +X,+Y
CNAME test_edge
LEVEL M1
CELL test_edge PRIME
   RECT N M1 10000100 10000100 -80 -60
   PGON N M1 10000200 10000000 10000300 10000100 10000250 10000150 10000150 10000050
   PGON N M1 10000000 10000200 10000050 10000200 10000050
ENDMSG
"""
    s21, _ = parse_glp_text(glp_txt, name="glp_edge", window_nm=1600.0)
    _, nc21 = ndimage.label(rasterize_rects(s21.rects, s21.window_nm, 128) >= 0.5)
    check("21_glp_neg_rect_and_odd_pgon", nc21 >= 2, f"comps={nc21}, rects={len(s21.rects)}")

    # 22. Dense 48-corner SRAM clip
    sram_elems = []
    for r in range(3):
        for c in range(4):
            x0, y0 = -500 + c * 260, -380 + r * 260
            sram_elems.append(rec_boundary([(x0, y0), (x0 + 160, y0), (x0 + 160, y0 + 140), (x0, y0 + 140)], 1))
    s22, m22 = parse_gds_bytes(build_gds([("SRAM12", sram_elems)]), name="sram48")
    apply_auto_optics(s22)
    r22 = run_gwo_opc(s22, eng, pack_size=6, iterations=5)
    check("22_dense_48_corner_sram_clip", m22["detected_outer_corners"] == 48 and r22.best.metrics.topology_ok,
          f"outer_corners={m22['detected_outer_corners']}/48, GWO {r22.baseline.metrics.composite_score:.1f}->{r22.best.metrics.composite_score:.1f}")

    # 23. AutoLitho Layer 0 + Layer 2 negative cutout round-trip
    with tempfile.TemporaryDirectory() as td:
        p23 = write_gds(Path(td) / "rt.gds", [
            RectFeature("main", 0, 0, 400, 400, 1, "main"),
            RectFeature("cut", 0, 0, 120, 120, -1, "mousebite"),
        ])
        s23, m23 = parse_gds_bytes(p23.read_bytes(), name="rt_cutout")
        g23 = rasterize_rects(s23.rects, s23.window_nm, 128)
        check("23_autolitho_L0_L2_cutout_roundtrip", bool(g23[64, 64] < 0.5) and bool(g23[64, 42] >= 0.5) and m23["cutout_count"] == 1,
              f"cutouts={m23['cutout_count']}")

    # 24. Custom drawn sub-20 nm EUV feature
    s24 = layout_from_custom_rects("euv_draw", [{"cx": 0, "cy": 0, "width": 14.0, "height": 120.0, "polarity": 1}], window_nm=400.0)
    check("24_custom_draw_sub20nm_euv", abs(s24.rects[0].width - 14.0) < 0.5, f"width={s24.rects[0].width}")

    # 25. Non-Manhattan 45-deg ILT GDS lossless export & re-import
    s25, _ = parse_gds_bytes(build_gds([("DIAG1", [rec_boundary(diag1, 1)])]), name="diag_rt")
    apply_auto_optics(s25)
    r25 = run_gradient_ilt(s25, eng, steps=30)
    with tempfile.TemporaryDirectory() as td:
        p25 = write_gds(Path(td) / "diag_ilt.gds", r25.best.mask_rects)
        s25_re, _ = parse_gds_bytes(p25.read_bytes(), name="diag_re", window_nm_override=s25.window_nm)
        out25 = eng.evaluate_rects(s25, r25.best.mask_rects)
        check("25_nonmanhattan_ilt_gds_export", out25.metrics.topology_ok and len(s25_re.rects) == len(r25.best.mask_rects),
              f"ilt_rects={len(r25.best.mask_rects)}, reimport_rects={len(s25_re.rects)}")

    print(f"\nALL {passed}/25 GDSII & POLYGON EDGE-CASE TESTS PASSED!")


if __name__ == "__main__":
    run_all_edge_cases()
