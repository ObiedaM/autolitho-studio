"""Regression Tests for OPC Anchor Detection (Corners + Line-Ends) and OpenILT Signoff Cap.

Verifies all v6.6 fixes:
  1. Thin 50-75 nm 193i 4-bar layout (exact & real M1_target10.png + legacy chamfered refresh):
     preserves ALL 16 outer corners + 8 E/W line-ends with 0 bridging shorts and strict MRC spacing.
  2. ICCAD-2013 M1_test1..M1_test10 (.glp): clean outer/inner corners and N/S/E/W line-ends;
     hammerhead + serif OPC produces 0 MRC/topology crashes (including tight-gap M1_test4).
  3. All 8 built-in BENCHMARK_LAYOUTS match hand-curated corner/line-end counts and exact normals.
  4. Square / near-square 2x2 contact via arrays (0.85 <= W/H <= 1.15): 0 false line-ends.
  5. Touching-rect interior seams & clip-border truncations are never falsely tagged as line-ends.
  6. Non-Manhattan 45-deg / curvilinear shapes fall back cleanly without staircase explosion.
  7. Complex curvilinear ILT mask preserves lossless fidelity at max_rects=400 (vs coarsening at 140),
     and backend/engines/openilt_bridge.py uses max_rects=400 in both run_openilt and signoff.
  8. GWO OPC on imported ICCAD M1_test4 runs end-to-end with automatic line_ends enabled.
"""

from __future__ import annotations

import inspect
import math
import re
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from backend.engines import openilt_bridge
from backend.engines.local_physics import LocalOpticalEngine, SimOutput
from backend.gds_io import (
    detect_opc_anchors,
    layout_from_custom_rects,
    parse_glp_text,
    parse_image_bytes,
)
from backend.layouts.library import (
    BENCHMARK_LAYOUTS,
    RectFeature,
    rasterize_rects,
    recommend_exposure_for_layout,
    rects_from_binary_mask,
)
from backend.metrics import evaluate_lithography
from backend.optimizers.opc_recipe import (
    OPCRecipe,
    _box_gap,
    _group_main_rects,
    _rect_box,
    apply_opc_recipe,
)
from backend.optimizers.solvers import run_gwo_opc

ICCAD_DIR = REPO / "backend" / "benchmarks" / "ICCAD2013"
M1_TARGET10_PNG = (
    REPO / "Test_Data_Pack" / "03_Mask_and_Target_Images_PNG_BMP" / "M1_target10.png"
)


def _apply_auto_optics(spec) -> None:
    rec = recommend_exposure_for_layout(spec)
    for k in (
        "wavelength_nm",
        "na",
        "immersion_index",
        "source_type",
        "sigma_outer",
        "sigma_inner",
        "pole_angle_deg",
        "source_rotation_deg",
        "polarization",
        "dose_nominal",
        "defocus_delta_nm",
        "dose_delta_pct",
    ):
        setattr(spec, k, rec[k])


def _verify_inter_net_mrc_spacing(
    layout,
    mask_rects: List[RectFeature],
) -> float:
    """Verify every chrome rect on distinct electrical nets satisfies MRC minimum Euclidean clearance."""
    pos_targets = [r for r in layout.rects if r.polarity > 0]
    target_boxes = [_rect_box(r) for r in pos_targets]
    groups, pair_gap, _ = _group_main_rects(pos_targets)
    rayleigh_nm = 0.5 * float(layout.wavelength_nm) / max(float(layout.na), 0.05)
    max_req_space = max(28.0, 0.65 * rayleigh_nm)

    # Assign each positive mask rect (excluding SRAFs) to its owning electrical net
    owned: List[Tuple[int, Tuple[float, float, float, float]]] = []
    for r in mask_rects:
        if r.polarity <= 0 or r.role == "sraf":
            continue
        box = _rect_box(r)
        best_d = 1e18
        best_g = 0
        for idx, tbox in enumerate(target_boxes):
            d = _box_gap(box, tbox)
            if d < best_d:
                best_d = d
                best_g = groups[idx]
        owned.append((best_g, box))

    min_inter_gap = 1e9
    for i in range(len(owned)):
        gi, bi = owned[i]
        for j in range(i + 1, len(owned)):
            gj, bj = owned[j]
            if gi == gj:
                continue
            d = _box_gap(bi, bj)
            key = (gi, gj) if gi < gj else (gj, gi)
            req = min(pair_gap[key] * 0.80, max_req_space) if key in pair_gap else max_req_space
            assert d >= req - 0.15, (
                f"MRC spacing violation between nets {gi} and {gj}: gap={d:.2f} nm < req={req:.2f} nm"
            )
            min_inter_gap = min(min_inter_gap, d)
    return min_inter_gap


def test_m1_target10_exact_4bar_50nm_and_75nm() -> None:
    """Thin 50 nm and 75 nm 4-bar 193i layouts keep all 16 outer corners, 8 E/W line-ends, 0 bridges & MRC spacing."""
    eng = LocalOpticalEngine(grid_size=128)
    for bar_h in (50.0, 75.0):
        spec = layout_from_custom_rects(
            f"m1_target10_{int(bar_h)}nm",
            [
                {"cx": 0.0, "cy": 187.5, "width": 250.0, "height": bar_h},
                {"cx": 0.0, "cy": 62.5, "width": 250.0, "height": bar_h},
                {"cx": 0.0, "cy": -62.5, "width": 250.0, "height": bar_h},
                {"cx": 0.0, "cy": -187.5, "width": 250.0, "height": bar_h},
            ],
            window_nm=1600.0,
        )
        assert len(spec.outer_corners) == 16, (
            f"Expected 16 outer corners on {bar_h}nm 4-bar layout, got {len(spec.outer_corners)}"
        )
        assert len(spec.inner_corners) == 0, f"Expected 0 inner corners, got {len(spec.inner_corners)}"
        assert len(spec.line_ends) == 8, (
            f"Expected 8 E/W line-ends on {bar_h}nm 4-bar layout, got {len(spec.line_ends)}"
        )

        # Verify pure Python types and symmetric outward normals (4 of each quadrant)
        normal_counts = {}
        for x, y, sx, sy in spec.outer_corners:
            assert type(x) is float and type(y) is float
            assert type(sx) is int and type(sy) is int
            assert sx in (-1, 1) and sy in (-1, 1)
            normal_counts[(sx, sy)] = normal_counts.get((sx, sy), 0) + 1
        assert normal_counts == {(-1, 1): 4, (1, 1): 4, (-1, -1): 4, (1, -1): 4}, normal_counts

        # Verify exact 4 East + 4 West line-ends with accurate span_nm
        dirs = [d for _, _, d, _ in spec.line_ends]
        assert dirs.count("E") == 4 and dirs.count("W") == 4, f"Expected 4E+4W line-ends, got {dirs}"
        for ex, ey, d, span in spec.line_ends:
            assert type(ex) is float and type(ey) is float and type(d) is str and type(span) is float
            assert abs(span - bar_h) <= 0.5, f"Expected span={bar_h}nm, got {span}nm"
            if d == "E":
                assert abs(ex - 125.0) <= 0.5
            else:
                assert abs(ex - (-125.0)) <= 0.5

        _apply_auto_optics(spec)
        recipe = OPCRecipe(
            edge_bias_nm=2.0,
            serif_size_nm=22.0,
            serif_offset_nm=4.0,
            hammerhead_ext_nm=24.0,
            hammerhead_flare_nm=10.0,
        )
        mask_rects = apply_opc_recipe(spec, recipe, enforce_mrc=True)
        n_serifs = sum(1 for r in mask_rects if r.role == "serif")
        n_hammers = sum(1 for r in mask_rects if r.role == "hammerhead")
        assert n_serifs >= 8, f"Expected serifs placed, got {n_serifs}"
        assert n_hammers == 8, f"Expected all 8 E/W hammerheads placed, got {n_hammers}"

        min_gap = _verify_inter_net_mrc_spacing(spec, mask_rects)
        out = eng.evaluate_rects(spec, mask_rects)
        assert out.metrics.bridging_count == 0, f"Bridging short on {bar_h}nm bars: {out.metrics.bridging_count}"
        assert out.metrics.pinching_count == 0, f"Pinching on {bar_h}nm bars: {out.metrics.pinching_count}"
        assert out.metrics.topology_ok, f"Topology failed on {bar_h}nm bars"
        assert min_gap >= 28.0


def test_m1_target10_real_png_and_legacy_chamfered_refresh() -> None:
    """Real M1_target10.png imports cleanly (16 outer, 8 E/W ends) AND legacy 1px-chamfered masks heal cleanly."""
    eng = LocalOpticalEngine(grid_size=128)

    # 1. Real M1_target10.png via parse_image_bytes (BOX downsampling eliminates bilinear chamfers)
    if M1_TARGET10_PNG.exists():
        spec, meta = parse_image_bytes(M1_TARGET10_PNG.read_bytes(), name="M1_target10", window_nm=1600.0)
        assert len(spec.rects) == 4, f"Expected 4 clean bars from BOX downscale, got {len(spec.rects)}"
        assert meta["detected_outer_corners"] == 16 and len(spec.outer_corners) == 16
        assert meta["detected_inner_corners"] == 0 and len(spec.inner_corners) == 0
        assert meta["detected_line_ends"] == 8 and len(spec.line_ends) == 8
        dirs = [d for _, _, d, _ in spec.line_ends]
        assert dirs.count("E") == 4 and dirs.count("W") == 4

    # 2. Simulated legacy bilinear-chamfered 4-bar mask (3 of 4 corners missing 1px per bar, as in saved custom_layouts.json)
    bw = np.zeros((128, 128), dtype=np.float32)
    for r0 in (46, 56, 66, 76):
        bw[r0 : r0 + 6, 54:74] = 1.0
        bw[r0, 54] = 0.0      # chamfer TL
        bw[r0, 73] = 0.0      # chamfer TR
        bw[r0 + 5, 54] = 0.0  # chamfer BL
    outer_c, inner_c, line_ends, _ = detect_opc_anchors(bw, 1600.0)
    assert len(outer_c) == 16, f"Chamfered 4-bar should still detect 16 outer corners, got {len(outer_c)}"
    assert len(inner_c) == 0, f"Chamfered 4-bar should have 0 false inner corners, got {len(inner_c)}"
    assert len(line_ends) == 8, f"Chamfered 4-bar should detect 8 E/W line-ends, got {len(line_ends)}"

    # Verify serifs + hammerheads stay attached and bridge-free on the legacy chamfered rects
    legacy_rects = rects_from_binary_mask(bw, 1600.0, max_rects=2000)
    spec_leg = layout_from_custom_rects(
        "m1_target10_legacy",
        [{"cx": r.cx, "cy": r.cy, "width": r.width, "height": r.height} for r in legacy_rects],
        window_nm=1600.0,
    )
    _apply_auto_optics(spec_leg)
    mask_rects = apply_opc_recipe(
        spec_leg,
        OPCRecipe(serif_size_nm=24.0, serif_offset_nm=4.0, hammerhead_ext_nm=22.0, hammerhead_flare_nm=8.0),
        enforce_mrc=True,
    )
    assert sum(1 for r in mask_rects if r.role == "serif") >= 12
    assert sum(1 for r in mask_rects if r.role == "hammerhead") == 8
    out = eng.evaluate_rects(spec_leg, mask_rects)
    assert out.metrics.bridging_count == 0 and out.metrics.topology_ok


def test_iccad2013_all_10_clips_anchors_and_hammerheads() -> None:
    """All 10 ICCAD-2013 M1_test1..10 clips detect clean corners & line_ends with 0 MRC/topology crashes."""
    eng = LocalOpticalEngine(grid_size=128)
    recipe_safe = OPCRecipe(
        serif_size_nm=22.0,
        serif_offset_nm=4.0,
        hammerhead_ext_nm=16.0,
        hammerhead_flare_nm=8.0,
        mousebite_size_nm=24.0,
        mousebite_offset_nm=4.0,
    )

    summary = []
    for i in range(1, 11):
        glp_path = ICCAD_DIR / f"M1_test{i}.glp"
        assert glp_path.exists(), f"Missing benchmark {glp_path}"
        spec, meta = parse_glp_text(glp_path.read_text(), name=f"M1_test{i}", window_nm=1600.0)
        assert 12 <= len(spec.outer_corners) <= 64, f"M1_test{i}: outer={len(spec.outer_corners)}"
        assert len(spec.inner_corners) <= 48, f"M1_test{i}: inner={len(spec.inner_corners)}"
        assert 6 <= len(spec.line_ends) <= 32, f"M1_test{i}: line_ends={len(spec.line_ends)}"
        assert meta["detected_line_ends"] == len(spec.line_ends)
        for ex, ey, d, span in spec.line_ends:
            assert d in ("N", "S", "E", "W") and span >= 10.0
            assert -800.0 <= ex <= 800.0 and -800.0 <= ey <= 800.0

        _apply_auto_optics(spec)
        mask_rects = apply_opc_recipe(spec, recipe_safe, enforce_mrc=True)
        n_ham = sum(1 for r in mask_rects if r.role == "hammerhead")
        assert n_ham >= 1, f"M1_test{i}: expected hammerheads generated"
        _verify_inter_net_mrc_spacing(spec, mask_rects)
        out = eng.evaluate_rects(spec, mask_rects)
        assert out.metrics.bridging_count == 0, (
            f"M1_test{i}: bridging_count={out.metrics.bridging_count} under safe hammerhead recipe"
        )
        assert out.metrics.topology_ok, f"M1_test{i}: topology_ok=False"
        summary.append((f"M1_test{i}", len(spec.outer_corners), len(spec.inner_corners), len(spec.line_ends)))

    # Tight tip-to-wire gap stress test on M1_test4 under aggressive hammerhead extension
    spec4, _ = parse_glp_text((ICCAD_DIR / "M1_test4.glp").read_text(), name="M1_test4", window_nm=1600.0)
    _apply_auto_optics(spec4)
    base4 = eng.evaluate_rects(spec4, spec4.rects)
    agg_rects = apply_opc_recipe(
        spec4,
        OPCRecipe(hammerhead_ext_nm=40.0, hammerhead_flare_nm=20.0),
        enforce_mrc=True,
    )
    _verify_inter_net_mrc_spacing(spec4, agg_rects)
    opt4 = eng.evaluate_rects(spec4, agg_rects)
    assert opt4.metrics.bridging_count == 0 and opt4.metrics.topology_ok, (
        "M1_test4 MRC guard must prevent tight line-end-to-wire bridging even at ext=40nm/flare=20nm"
    )
    assert opt4.metrics.epe_mean_nm < base4.metrics.epe_mean_nm, (
        f"M1_test4 hammerheads should reduce pullback EPE ({base4.metrics.epe_mean_nm:.2f} -> {opt4.metrics.epe_mean_nm:.2f})"
    )


def test_corner_normals_and_line_ends_match_all_builtin_benchmarks() -> None:
    """All 8 hand-curated BENCHMARK_LAYOUTS match exact outer/inner/line-end counts and corner normal signs."""
    for key, ref in BENCHMARK_LAYOUTS.items():
        bw = rasterize_rects(ref.rects, ref.window_nm, grid_size=128)
        oc, ic, le, _ = detect_opc_anchors(bw, ref.window_nm)
        assert len(oc) == len(ref.outer_corners), f"{key}: outer {len(oc)} != {len(ref.outer_corners)}"
        assert len(ic) == len(ref.inner_corners), f"{key}: inner {len(ic)} != {len(ref.inner_corners)}"
        assert len(le) == len(ref.line_ends), f"{key}: line_ends {len(le)} != {len(ref.line_ends)}"

    # Verify exact inner-corner open-quadrant normal signs on l_bend_elbow and t_junction
    l_spec = BENCHMARK_LAYOUTS["l_bend_elbow"]
    _, l_ic, l_le, _ = detect_opc_anchors(rasterize_rects(l_spec.rects, l_spec.window_nm, 128), l_spec.window_nm)
    assert len(l_ic) == 1 and (l_ic[0][2], l_ic[0][3]) == (1, 1), f"l_bend_elbow inner normal mismatch: {l_ic}"
    assert sorted(d for _, _, d, _ in l_le) == ["E", "N"]

    t_spec = BENCHMARK_LAYOUTS["t_junction"]
    _, t_ic, t_le, _ = detect_opc_anchors(rasterize_rects(t_spec.rects, t_spec.window_nm, 128), t_spec.window_nm)
    t_normals = sorted((sx, sy) for _, _, sx, sy in t_ic)
    assert t_normals == [(-1, -1), (1, -1)], f"t_junction inner normals mismatch: {t_normals}"
    assert sorted(d for _, _, d, _ in t_le) == ["E", "S", "W"]


def test_square_2x2_contact_via_array_no_false_line_ends() -> None:
    """Square and near-square (0.85 <= W/H <= 1.15) 2x2 contact via arrays must NOT be tagged as line-ends."""
    for label, win, cd_w, cd_h, off_x, off_y in [
        ("193i_110nm_sq", 1600.0, 110.0, 110.0, 175.0, 175.0),
        ("405nm_560nm_sq", 3200.0, 560.0, 560.0, 580.0, 580.0),
        # 8x9 pixels (100.0 x 112.5 nm, ratio = 0.889 inside [0.85, 1.15]) centered cleanly on pixel grid
        ("near_sq_ratio_0.89", 1600.0, 100.0, 112.5, 200.0, 206.25),
    ]:
        spec = layout_from_custom_rects(
            label,
            [
                {"cx": -off_x, "cy": off_y, "width": cd_w, "height": cd_h},
                {"cx": off_x, "cy": off_y, "width": cd_w, "height": cd_h},
                {"cx": -off_x, "cy": -off_y, "width": cd_w, "height": cd_h},
                {"cx": off_x, "cy": -off_y, "width": cd_w, "height": cd_h},
            ],
            window_nm=win,
        )
        assert len(spec.outer_corners) == 16, f"{label}: expected 16 outer corners, got {len(spec.outer_corners)}"
        assert len(spec.inner_corners) == 0
        assert spec.line_ends == [], f"{label}: contact vias falsely tagged as line_ends: {spec.line_ends}"


def test_interior_seams_and_clip_border_not_tagged_as_line_ends() -> None:
    """Touching-rect interior seams and clip-border wire truncations are excluded from line_ends."""
    # Two touching horizontal rects forming a single bar -> interior seam at x=0 must NOT appear as line-end
    joined = layout_from_custom_rects(
        "joined_bar",
        [
            {"cx": -100.0, "cy": 0.0, "width": 200.0, "height": 75.0},
            {"cx": 100.0, "cy": 0.0, "width": 200.0, "height": 75.0},
        ],
        window_nm=1600.0,
    )
    assert len(joined.outer_corners) == 4
    assert len(joined.line_ends) == 2
    assert sorted(d for _, _, d, _ in joined.line_ends) == ["E", "W"]

    # Full-height vertical bus exiting both top and bottom clip borders -> 0 physical line-ends
    bw_bus = np.zeros((128, 128), dtype=np.float32)
    bw_bus[:, 60:68] = 1.0
    _, _, le_bus, _ = detect_opc_anchors(bw_bus, 1600.0)
    assert le_bus == [], f"Clip-border wire exits must not be tagged as line-ends: {le_bus}"


def test_non_manhattan_diagonal_and_curvilinear_fallback() -> None:
    """45-degree diagonal bars and smooth circles/stars fall back cleanly without staircase corner explosion."""
    yy, xx = np.mgrid[0:128, 0:128]
    # 45-degree diagonal bar
    u = (xx - 64) + (yy - 64)
    v = (xx - 64) - (yy - 64)
    diag_bw = ((np.abs(u) <= 32) & (np.abs(v) <= 6)).astype(np.float32)
    oc_d, ic_d, le_d, _ = detect_opc_anchors(diag_bw, 1600.0)
    assert 2 <= len(oc_d) <= 12, f"Diagonal bar should not explode with staircase corners: {len(oc_d)}"
    assert le_d == [], f"45-deg diagonal bar should not emit axis-aligned N/S/E/W line_ends: {le_d}"

    # Smooth circle
    circ_bw = (((xx - 64) ** 2 + (yy - 64) ** 2) <= 22 ** 2).astype(np.float32)
    oc_c, ic_c, le_c, _ = detect_opc_anchors(circ_bw, 1600.0)
    assert len(oc_c) <= 8 and len(ic_c) == 0 and le_c == []


def test_complex_curvilinear_mask_max_rects_400_and_openilt_bridge() -> None:
    """Complex curvilinear mask stays lossless at max_rects=400 (coarsens at 140) and openilt_bridge uses 400."""
    # Build a realistic curvilinear ILT mask with wavy ring + corner serifs + curved assist arcs
    yy, xx = np.mgrid[0:128, 0:128]
    dx = xx - 64.0
    dy = yy - 64.0
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)
    r_inner = 16.0 + 3.5 * np.cos(4.0 * theta) + 2.0 * np.sin(8.0 * theta)
    r_outer = 30.0 + 4.5 * np.cos(4.0 * theta) + 2.2 * np.cos(12.0 * theta)
    sraf_arc = (np.abs(r - 44.0) <= 2.2) & (np.abs(np.sin(2.0 * theta)) > 0.35)
    curv_mask = (((r >= r_inner) & (r <= r_outer)) | sraf_arc).astype(np.float32)

    rects_140 = rects_from_binary_mask(curv_mask, 1600.0, threshold=0.5, max_rects=140)
    rects_400 = rects_from_binary_mask(curv_mask, 1600.0, threshold=0.5, max_rects=400)
    assert 140 < len(rects_400) <= 400, (
        f"Test curvilinear mask should require 141..400 stride-1 rects, got {len(rects_400)}"
    )
    assert len(rects_140) <= 140

    recon_140 = rasterize_rects(rects_140, 1600.0, 128)
    recon_400 = rasterize_rects(rects_400, 1600.0, 128)
    iou_140 = float(np.sum((curv_mask > 0.5) & (recon_140 > 0.5))) / float(
        np.sum((curv_mask > 0.5) | (recon_140 > 0.5))
    )
    iou_400 = float(np.sum((curv_mask > 0.5) & (recon_400 > 0.5))) / float(
        np.sum((curv_mask > 0.5) | (recon_400 > 0.5))
    )
    assert iou_400 == 1.0, f"max_rects=400 must preserve lossless bit-for-bit IoU=1.0, got {iou_400:.4f}"
    assert iou_400 > iou_140, f"Expected max_rects=400 ({iou_400:.4f}) to outperform 140 ({iou_140:.4f})"

    # Inspect backend/engines/openilt_bridge.py to verify max_rects=400 in BOTH run_openilt and signoff
    src = inspect.getsource(openilt_bridge)
    matches = re.findall(r"rects_from_binary_mask\([^)]*max_rects\s*=\s*(\d+)", src)
    assert matches == ["400", "400"], f"Expected both openilt_bridge calls to use max_rects=400, got {matches}"

    # Verify live OpenILTEngine.run_openilt_with_signoff preserves >140 curvilinear rects (no 140 truncation!)
    spec = layout_from_custom_rects(
        "curv_signoff",
        [{"cx": 0.0, "cy": 0.0, "width": 400.0, "height": 400.0}],
        window_nm=1600.0,
    )
    _apply_auto_optics(spec)
    eng_local = LocalOpticalEngine(grid_size=128)
    bridge = openilt_bridge.OpenILTEngine(runner_script=Path("dummy.py"), grid_size=128)

    base_dummy = eng_local.evaluate_rects(spec, spec.rects)
    opt_dummy = SimOutput(
        target=base_dummy.target,
        mask=curv_mask,
        aerial_nom=base_dummy.aerial_nom,
        wafer_nom=base_dummy.wafer_nom,
        wafer_min=base_dummy.wafer_min,
        wafer_max=base_dummy.wafer_max,
        metrics=base_dummy.metrics,
        mask_rects=rects_400,
    )
    bridge.run_openilt = lambda *a, **kw: (base_dummy, opt_dummy, {"engine": "MockOpenILT"})  # type: ignore[method-assign]
    _, _, meta = bridge.run_openilt_with_signoff(spec, signoff_engine=eng_local)
    assert meta["signoff_performed"] is True
    assert meta["signoff_rects"] == len(rects_400) > 140, (
        f"Signoff should pass all {len(rects_400)} curvilinear rects, got {meta['signoff_rects']}"
    )


def test_gwo_opc_with_detected_line_ends_on_iccad_m1_test4() -> None:
    """End-to-end GWO OPC on imported ICCAD M1_test4 runs cleanly with detected line_ends enabled."""
    eng = LocalOpticalEngine(grid_size=128)
    spec, _ = parse_glp_text((ICCAD_DIR / "M1_test4.glp").read_text(), name="M1_test4", window_nm=1600.0)
    assert len(spec.line_ends) == 6
    _apply_auto_optics(spec)
    res = run_gwo_opc(spec, eng, pack_size=6, iterations=5)
    assert res.best.metrics.topology_ok
    assert res.best.metrics.composite_score <= res.baseline.metrics.composite_score + 1e-6


def run_all() -> None:
    tests = [
        test_m1_target10_exact_4bar_50nm_and_75nm,
        test_m1_target10_real_png_and_legacy_chamfered_refresh,
        test_iccad2013_all_10_clips_anchors_and_hammerheads,
        test_corner_normals_and_line_ends_match_all_builtin_benchmarks,
        test_square_2x2_contact_via_array_no_false_line_ends,
        test_interior_seams_and_clip_border_not_tagged_as_line_ends,
        test_non_manhattan_diagonal_and_curvilinear_fallback,
        test_complex_curvilinear_mask_max_rects_400_and_openilt_bridge,
        test_gwo_opc_with_detected_line_ends_on_iccad_m1_test4,
    ]
    passed = 0
    for fn in tests:
        fn()
        passed += 1
        print(f"[PASS] {fn.__name__}")
    print(f"\nALL {passed}/{len(tests)} OPC ANCHOR & ILT SIGNOFF REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    run_all()
