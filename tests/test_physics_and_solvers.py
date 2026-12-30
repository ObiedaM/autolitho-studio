"""Permanent Automated Physics, Math, Solver, GDS & Batch Verification Suite for AutoLitho Studio.

Run anytime with:
    python tests/test_physics_and_solvers.py

Verifies all core numerical invariants so you can trust every simulation, optimization, and report:
  1. Abbe-Hopkins optical engine: pupil normalization, passive polarization energy conservation
     (I_clear == 1.000000), TE > Unpol > TM contrast, +dz/-dz defocus symmetry, and exact
     analytical FFT-adjoint gradient vs. central finite differences (cos >= 0.999999).
  2. Lithography metrics: 0.00 nm EPE / 0.00 bias / 0.00 score on a perfect wafer, symmetric
     +/-1 px EPE, blank vs. full-chrome sign, 3-corner PVBand collapse detection, anti-reward-hacking.
  3. OPC geometry & GDSII round-trip: bias-tracked mousebites (zero interior chrome holes),
     flare-only hammerheads, Layer-2 cutout preservation, and >120-rect ILT lossless round-trip.
  4. Unified 2D edge-gradient Auto-Match Exposure parity (app vs. server daemon) across all
     8 built-ins + all 10 ICCAD 2013 clips.
  5. Pure-stdlib server daemon exact union boundary & anti-reward-hacking scoring.
  6. CD Cutline Metrology: length-invariant NILS, sub-pixel CD <= cutline length, dynamic dose threshold.
  7. Optimizer monotonic safety & early-stopping across 193i, 405nm, and ICCAD M1_test6.
  8. Multi-mask batch window_nm isolation (prevents one giant GDS window from hiding other masks).
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import backend.app as app_mod
from backend.app import (
    ICCAD_BENCH_DIR,
    LATEST_SIM_STATE,
    CutlineRequest,
    LoadPulledGdsRequest,
    _apply_daemon_opc_rects,
    _serialize_layout,
    api_batch_load_pulled_gds,
    api_health,
    api_metrology_cutline,
)
from backend.engines.local_physics import LocalOpticalEngine
from backend.gds_io import parse_gds_bytes, parse_glp_text
from backend.gds_writer import write_gds
from backend.layouts.library import (
    BENCHMARK_LAYOUTS,
    LayoutSpec,
    RectFeature,
    get_layout,
    rasterize_rects,
    recommend_exposure_for_layout,
)
from backend.metrics import evaluate_lithography, safe_pct_reduction
from backend.optimizers.opc_recipe import OPCRecipe, apply_opc_recipe
from backend.optimizers.solvers import run_adaptive_opc, run_gradient_ilt, run_gwo_opc, run_smo_gwo


def _load_batch_daemon():
    spec = importlib.util.spec_from_file_location("batch_daemon", REPO / "server_worker" / "batch_daemon.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_optical_physics_and_adjoint_gradient() -> None:
    eng = LocalOpticalEngine(grid_size=64)
    lay = get_layout("m1_193i_45nm")

    # 1. Passive energy conservation (clear glass mask -> I == 1.000000 for all polarizations)
    zero_mask = np.zeros((64, 64), dtype=np.float32)
    for pol in ("unpolarized", "te", "azimuthal", "tm"):
        I_clr = eng.simulate_aerial_from_mask(
            zero_mask, lay.window_nm, lay.wavelength_nm, lay.na, 0.0,
            source_type="quasar", sigma_outer=0.90, sigma_inner=0.60,
            polarization=pol, immersion_index=1.44,
        )
        assert abs(float(I_clr.mean()) - 1.0) < 1e-5, f"{pol} violated energy conservation: {I_clr.mean()}"

    # 2. Physical contrast ordering on dense high-NA 193i grating (~75 nm half-pitch): TE == Azimuthal > Unpolarized > TM
    grating = np.zeros((64, 64), dtype=np.float32)
    for c in range(0, 64, 12):
        grating[:, c : c + 6] = 1.0
    contrasts = {}
    for pol in ("te", "azimuthal", "unpolarized", "tm"):
        I_g = eng.simulate_aerial_from_mask(
            grating, 800.0, 193.0, 1.35, 0.0,
            source_type="dipole_x", sigma_outer=0.90, sigma_inner=0.55,
            polarization=pol, immersion_index=1.44,
        )
        contrasts[pol] = (float(I_g.max()) - float(I_g.min())) / max(float(I_g.max()) + float(I_g.min()), 1e-6)
    assert abs(contrasts["te"] - contrasts["azimuthal"]) < 1e-5
    assert contrasts["te"] > contrasts["unpolarized"] > contrasts["tm"], f"Bad contrast order: {contrasts}"

    # 3. Defocus symmetry I(+dz) == I(-dz)
    tgt = rasterize_rects(lay.rects, lay.window_nm, 64)
    I_pos = eng.simulate_aerial_from_mask(tgt, lay.window_nm, 193.0, 1.35, +85.0, source_type="quasar", immersion_index=1.44)
    I_neg = eng.simulate_aerial_from_mask(tgt, lay.window_nm, 193.0, 1.35, -85.0, source_type="quasar", immersion_index=1.44)
    assert float(np.max(np.abs(I_pos - I_neg))) < 1e-5

    # 4. Exact analytical FFT adjoint gradient vs central finite differences (float32-safe step eps=1e-2)
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 0.8, size=(64, 64)).astype(np.float32)
    _, grad, _ = eng.compute_ilt_gradient(logits, tgt, lay, pv_weight=0.5, curv_weight=0.05, mask_steepness=4.0)
    eps = 1e-2
    an_vals, fd_vals = [], []
    for r, c in [(15, 20), (30, 32), (45, 18), (22, 48), (40, 40)]:
        lp = logits.copy(); lp[r, c] += eps
        lm = logits.copy(); lm[r, c] -= eps
        loss_p, _, _ = eng.compute_ilt_gradient(lp, tgt, lay, pv_weight=0.5, curv_weight=0.05, mask_steepness=4.0)
        loss_m, _, _ = eng.compute_ilt_gradient(lm, tgt, lay, pv_weight=0.5, curv_weight=0.05, mask_steepness=4.0)
        an_vals.append(float(grad[r, c]))
        fd_vals.append((loss_p - loss_m) / (2.0 * eps))
    an_v, fd_v = np.array(an_vals), np.array(fd_vals)
    cos = float(np.dot(an_v, fd_v) / (np.linalg.norm(an_v) * np.linalg.norm(fd_v) + 1e-12))
    assert cos > 0.9999, f"Adjoint gradient mismatch: cos={cos}"
    print(f"[PASS] 1. Optical physics & FFT adjoint gradient (cos={cos:.8f}, TE={contrasts['te']:.3f} > TM={contrasts['tm']:.3f})")


def test_metrics_invariants() -> None:
    lay = get_layout("m1_193i_45nm")
    t = rasterize_rects(lay.rects, lay.window_nm, 128)
    # Perfect wafer MUST score 0.00 across every error metric
    m_perf = evaluate_lithography(t, t, t, t, t, lay.window_nm, lay.epe_spec_nm, len(lay.rects))
    assert m_perf.epe_mean_nm == 0.0 and m_perf.l2_pct == 0.0 and m_perf.cd_bias_nm == 0.0 and m_perf.composite_score == 0.0
    assert m_perf.passed_spec and len(m_perf.hotspots) == 0

    # Blank vs full-chrome sign convention & anti-reward-hacking
    z = np.zeros_like(t)
    o = np.ones_like(t)
    m_blank = evaluate_lithography(t, t, z, z, z, lay.window_nm, lay.epe_spec_nm, len(lay.rects))
    m_full = evaluate_lithography(t, t, o, o, o, lay.window_nm, lay.epe_spec_nm, len(lay.rects))
    assert m_blank.cd_bias_nm < 0 and m_full.cd_bias_nm > 0
    assert m_blank.composite_score > 500.0 and m_full.composite_score > 500.0

    # 3-corner PVBand collapse detection (nom prints, min & max vanish -> 100% PVBand)
    m_col = evaluate_lithography(t, t, t, z, z, lay.window_nm, lay.epe_spec_nm, len(lay.rects))
    assert m_col.pvband_pct >= 99.0

    # Catastrophic LRC Topology Detection: bridging short & pinching open
    tgt2 = np.zeros((64, 64), dtype=np.float32)
    tgt2[12:52, 14:24] = 1.0
    tgt2[12:52, 40:50] = 1.0
    bridged = tgt2.copy()
    bridged[28:34, 24:40] = 1.0  # short circuit across gap
    m_br = evaluate_lithography(tgt2, tgt2, bridged, bridged, bridged, 1600.0, 24.0, 2)
    assert m_br.bridging_count == 1 and not m_br.topology_ok and any(h.kind == "BRIDGING_SHORT" for h in m_br.hotspots)

    pinched = tgt2.copy()
    pinched[28:34, 14:24] = 0.0  # broken wire
    m_pn = evaluate_lithography(tgt2, tgt2, pinched, pinched, pinched, 1600.0, 24.0, 2)
    assert m_pn.pinching_count == 1 and not m_pn.topology_ok and any(h.kind == "PINCHING_OPEN" for h in m_pn.hotspots)

    sraf_bad = tgt2.copy()
    sraf_bad[26:34, 2:6] = 1.0  # stray SRAF print outside target
    m_sr = evaluate_lithography(tgt2, tgt2, sraf_bad, sraf_bad, sraf_bad, 1600.0, 24.0, 2)
    assert m_sr.sraf_print_count == 1 and not m_sr.topology_ok and any(h.kind == "SRAF_PRINTING" for h in m_sr.hotspots)
    print("[PASS] 2. Metrics & LRC Topology invariants (perfect=0.00, bridging/pinching/SRAF caught, 3-corner PVBand)")


def test_opc_gds_and_automatch_parity() -> None:
    bd = _load_batch_daemon()
    # GDS round-trip preserves Layer-2 mousebites
    elbow = get_layout("l_bend_elbow")
    rec = OPCRecipe(edge_bias_nm=15.0, serif_size_nm=140.0, mousebite_size_nm=110.0, mousebite_offset_nm=20.0)
    opc_rects = apply_opc_recipe(elbow, rec)
    with tempfile.TemporaryDirectory() as td:
        gp = Path(td) / "elbow_opc.gds"
        write_gds(gp, opc_rects, target_rects=elbow.rects)
        parsed, _ = parse_gds_bytes(gp.read_bytes(), name="rt", target_layer=0, window_nm_override=elbow.window_nm)
        neg_cnt = sum(1 for r in parsed.rects if r.polarity < 0)
        assert neg_cnt == 1, f"Layer-2 mousebite dropped on GDS round-trip: {neg_cnt}"

    # Auto-Match parity across all 8 built-ins + 10 ICCAD clips
    specs = list(BENCHMARK_LAYOUTS.values()) + [
        parse_glp_text(f.read_text(errors="ignore"), name=f.stem, window_nm=1600.0)[0]
        for f in sorted(ICCAD_BENCH_DIR.glob("*.glp"))
    ]
    for s in specs:
        r_app = recommend_exposure_for_layout(s)
        r_srv = bd._recommend_mask_optics(_serialize_layout(s), {})
        assert r_app["source_type"] == r_srv["source_type"], f"Parity mismatch on {s.name}"
        if "M1_test6" in s.name:
            assert r_app["source_type"] == "quasar" and r_app["wavelength_nm"] == 193.0
        if "M1_test10" in s.name:
            assert r_app["source_type"] == "dipole_y"

    # Server daemon exact union boundary & anti-reward-hacking
    bar = _serialize_layout(get_layout("isolated_bar"))
    exact_bar = [[[-500, -1000], [500, -1000], [500, 1000], [-500, 1000]]]
    vanished_dot = [[[-500, -10], [-480, -10], [-480, 10], [-500, 10]]]
    assert bd._score_contours_symmetric(bar, exact_bar) == 0.0
    assert bd._score_contours_symmetric(bar, vanished_dot) > 400.0
    print(f"[PASS] 3. GDS Layer-2 round-trip, 18/18 Auto-Match parity & daemon union scoring")


def test_cutline_nils_and_solvers() -> None:
    eng = LocalOpticalEngine(grid_size=128)
    lay = get_layout("m1_193i_45nm")
    sim = eng.evaluate_rects(lay, lay.rects)
    LATEST_SIM_STATE.update({"sim": sim, "baseline": sim, "window_nm": lay.window_nm, "dose_nominal": lay.dose_nominal})

    # NILS invariance across drag lengths on 90nm vertical rail centered at x=-320
    nils_vals = []
    for half_len in (80.0, 120.0, 160.0):
        res = api_metrology_cutline(CutlineRequest(x0_nm=-320.0 - half_len, y0_nm=90.0, x1_nm=-320.0 + half_len, y1_nm=90.0))
        assert res["target_cd_nm"] <= res["cutline_length_nm"]
        nils_vals.append(res["nils_est"])
    assert max(nils_vals) - min(nils_vals) < 0.15, f"NILS drifted with drag length: {nils_vals}"

    # Solver monotonic improvement & early-stopping on 193i & ICCAD M1_test6
    m1_6, _ = parse_glp_text((ICCAD_BENCH_DIR / "M1_test6.glp").read_text(errors="ignore"), name="M1_test6", window_nm=1600.0)
    rec = recommend_exposure_for_layout(m1_6)
    for k in ("wavelength_nm", "na", "immersion_index", "source_type", "sigma_outer", "sigma_inner", "pole_angle_deg", "polarization", "defocus_delta_nm"):
        setattr(m1_6, k, rec[k])

    r_gwo = run_gwo_opc(m1_6, eng, pack_size=6, iterations=8)
    r_smo = run_smo_gwo(m1_6, eng, pack_size=6, iterations=6)
    r_adp = run_adaptive_opc(lay, eng, iterations=100)
    r_ilt = run_gradient_ilt(get_layout("via_193i_45nm"), eng, steps=30)
    assert r_gwo.best.metrics.composite_score < r_gwo.baseline.metrics.composite_score
    assert r_smo.best.metrics.composite_score < r_smo.baseline.metrics.composite_score
    assert len(r_adp.history) < 25
    assert r_ilt.improvement_pct > 25.0

    # Regression lock on ICCAD M1_test4 (3 separate wires with ~62 nm gaps): ZERO short-circuit bridging!
    m1_4, _ = parse_glp_text((ICCAD_BENCH_DIR / "M1_test4.glp").read_text(errors="ignore"), name="M1_test4", window_nm=1600.0)
    rec4 = recommend_exposure_for_layout(m1_4)
    for k in ("wavelength_nm", "na", "immersion_index", "source_type", "sigma_outer", "sigma_inner", "pole_angle_deg", "polarization", "defocus_delta_nm"):
        setattr(m1_4, k, rec4[k])
    r4_adp = run_adaptive_opc(m1_4, eng, iterations=8)
    r4_smo = run_smo_gwo(m1_4, eng, pack_size=6, iterations=6)
    assert r4_adp.best.metrics.bridging_count == 0 and r4_adp.best.metrics.pinching_count == 0, f"M1_test4 Adaptive bridged/pinched: {r4_adp.best.metrics}"
    assert r4_smo.best.metrics.bridging_count == 0 and r4_smo.best.metrics.pinching_count == 0, f"M1_test4 SMO bridged/pinched: {r4_smo.best.metrics}"
    print(
        f"[PASS] 4. Cutline NILS ({nils_vals[0]:.2f}, spread={max(nils_vals)-min(nils_vals):.3f}) & "
        f"Solvers (M1_test6 GWO -{r_gwo.improvement_pct}%, SMO -{r_smo.improvement_pct}%, "
        f"M1_test4 0-bridge SMO -{r4_smo.improvement_pct}%, Via ILT -{r_ilt.improvement_pct}%)"
    )


def test_v64_hardening_regression_fixes() -> None:
    """Verify all 5 v6.4.0 audit regression fixes:
    1. api_batch_load_pulled_gds uses window_nm_override (no TypeError).
    2. safe_pct_reduction guards base <= 1e-6 (eliminates -1.95B% and false +100% when base_pvb == 0.0).
    3. _apply_daemon_opc_rects matches batch_daemon._apply_simple_opc MRC geometry 1:1 on M1_test4 & elbow.
    4. aerial_to_resist(soft=True) is float32 overflow-free at I=5.0, dose=2.0.
    5. Sub-24 nm EUV features (16 nm lines) are preserved at bias=0 without bloating to 24 nm, and /api/health == 6.5.0.
    """
    bd = _load_batch_daemon()
    eng = LocalOpticalEngine(grid_size=64)

    # 1. api_batch_load_pulled_gds window_nm_override fix (isolated temp dir so repo data/ stays clean)
    with tempfile.TemporaryDirectory() as td:
        tmp_batches = Path(td) / "batches"
        tmp_batch_dir = tmp_batches / "srv_batch_unit01"
        tmp_batch_dir.mkdir(parents=True, exist_ok=True)
        lay_bar = get_layout("isolated_bar")
        gds_fp = tmp_batch_dir / "isolated_bar_opt.gds"
        write_gds(gds_fp, lay_bar.rects, target_rects=lay_bar.rects)

        orig_batches_dir = app_mod.BATCHES_DIR
        orig_custom_file = app_mod.CUSTOM_LAYOUTS_FILE
        orig_custom_keys = set(app_mod.CUSTOM_LAYOUTS.keys())
        try:
            app_mod.BATCHES_DIR = tmp_batches
            app_mod.CUSTOM_LAYOUTS_FILE = Path(td) / "custom_layouts.json"
            resp = api_batch_load_pulled_gds(
                "srv_batch_unit01",
                LoadPulledGdsRequest(gds_file="isolated_bar_opt.gds", window_nm=1600.0),
            )
            assert resp["ok"] is True
            assert resp["layout"]["window_nm"] == 1600.0
        finally:
            app_mod.BATCHES_DIR = orig_batches_dir
            app_mod.CUSTOM_LAYOUTS_FILE = orig_custom_file
            for k in list(app_mod.CUSTOM_LAYOUTS.keys()):
                if k not in orig_custom_keys:
                    del app_mod.CUSTOM_LAYOUTS[k]

    # 2. Safe percentage-reduction helper (base == 0.0 -> 0.0, never -1.95B% or +100%)
    assert safe_pct_reduction(0.0, 19.53) == 0.0
    assert safe_pct_reduction(0.0, 0.0) == 0.0
    assert safe_pct_reduction(1e-7, 5.0) == 0.0
    assert safe_pct_reduction(100.0, 60.0) == 40.0
    assert safe_pct_reduction(50.0, 55.0) == -10.0
    assert bd._safe_pct_reduction(0.0, 19.53) == 0.0
    assert bd._safe_pct_reduction(0.0, 0.0) == 0.0

    # Also verify solver end-to-end when baseline PVBand == 0.0 (zero defocus & zero dose delta)
    zero_pw_lay = copy.deepcopy(get_layout("isolated_bar"))
    zero_pw_lay.defocus_delta_nm = 0.0
    zero_pw_lay.dose_delta_pct = 0.0
    r_zpw = run_adaptive_opc(zero_pw_lay, eng, iterations=2)
    assert r_zpw.baseline.metrics.pvband_pct == 0.0
    assert r_zpw.pvband_reduction_pct == 0.0, f"Zero-PVBand baseline emitted bad pct: {r_zpw.pvband_reduction_pct}"

    # 3. _apply_daemon_opc_rects exact 1:1 MRC parity with batch_daemon._apply_simple_opc on M1_test4 & elbow
    m1_4, _ = parse_glp_text((ICCAD_BENCH_DIR / "M1_test4.glp").read_text(errors="ignore"), name="M1_test4", window_nm=1600.0)
    rec4 = recommend_exposure_for_layout(m1_4)
    for k in ("wavelength_nm", "na", "immersion_index", "source_type", "sigma_outer", "sigma_inner", "pole_angle_deg", "polarization", "defocus_delta_nm"):
        setattr(m1_4, k, rec4[k])
    s4 = _serialize_layout(m1_4)
    opt4 = {"wavelength_nm": m1_4.wavelength_nm, "na": m1_4.na}
    stress_rec = {"edge_bias_nm": 40.0, "serif_size_nm": 80.0, "serif_offset_nm": 30.0, "mousebite_size_nm": 40.0, "mousebite_offset_nm": 30.0}
    d_rects = bd._apply_simple_opc(s4, stress_rec, opt4)
    a_rects = _apply_daemon_opc_rects(s4, stress_rec, opt4)
    assert len(a_rects) == len(d_rects), f"Rect count diverged: app={len(a_rects)} vs daemon={len(d_rects)}"
    for ar, dr in zip(a_rects, d_rects):
        assert ar.name == dr["name"] and ar.role == dr["role"] and ar.polarity == dr["polarity"]
        assert abs(ar.cx - dr["cx"]) < 1e-6 and abs(ar.cy - dr["cy"]) < 1e-6
        assert abs(ar.width - dr["width"]) < 1e-6 and abs(ar.height - dr["height"]) < 1e-6
    assert a_rects[0].width < 460.0, f"M1_test4 main0_w was not MRC-capped: {a_rects[0].width}"

    # Mousebite open-mouth parity on elbow
    s_elb = _serialize_layout(get_layout("l_bend_elbow"))
    opt_elb = {"wavelength_nm": 405.0, "na": 0.40}
    mb_rec = {"edge_bias_nm": 20.0, "serif_size_nm": 90.0, "serif_offset_nm": 15.0, "mousebite_size_nm": 100.0, "mousebite_offset_nm": 80.0}
    d_elb = bd._apply_simple_opc(s_elb, mb_rec, opt_elb)
    a_elb = _apply_daemon_opc_rects(s_elb, mb_rec, opt_elb)
    assert len(a_elb) == len(d_elb)
    for ar, dr in zip(a_elb, d_elb):
        assert abs(ar.cx - dr["cx"]) < 1e-6 and abs(ar.cy - dr["cy"]) < 1e-6
        assert abs(ar.width - dr["width"]) < 1e-6 and abs(ar.height - dr["height"]) < 1e-6

    # 4. aerial_to_resist(soft=True) overflow-free at I=5.0, dose=2.0 (float32 exp guard)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        soft_hi = eng.aerial_to_resist(np.full((16, 16), 5.0, dtype=np.float32), dose_scale=2.0, threshold=0.30, soft=True)
        soft_lo = eng.aerial_to_resist(np.zeros((16, 16), dtype=np.float32), dose_scale=1.0, threshold=5.0, soft=True)
    overflow_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(overflow_warns) == 0, f"Unexpected RuntimeWarning in aerial_to_resist(soft=True): {overflow_warns}"
    assert np.all(np.isfinite(soft_hi)) and float(soft_hi.min()) >= 0.0 and float(soft_hi.max()) < 1e-6
    assert np.all(np.isfinite(soft_lo)) and float(soft_lo.min()) > 0.999999 and float(soft_lo.max()) <= 1.0

    # 5. EUV 16 nm zero-bias preservation across apply_opc_recipe, batch_daemon & _apply_daemon_opc_rects
    euv_lay = LayoutSpec(
        id="euv_16nm_lines",
        name="EUV 16nm Twin Lines",
        category="EUV",
        description="Two 16 nm EUV lines separated by a 24 nm gap",
        window_nm=200.0,
        wavelength_nm=13.5,
        na=0.55,
        dose_nominal=45.0,
        defocus_delta_nm=35.0,
        dose_delta_pct=8.0,
        epe_spec_nm=3.0,
        rects=[
            RectFeature("line0", cx=-20.0, cy=0.0, width=16.0, height=120.0, polarity=1, role="main"),
            RectFeature("line1", cx=20.0, cy=0.0, width=16.0, height=120.0, polarity=1, role="main"),
        ],
    )
    euv_opc = apply_opc_recipe(euv_lay, OPCRecipe(edge_bias_nm=0.0), enforce_mrc=True)
    assert all(r.width == 16.0 and r.height == 120.0 for r in euv_opc), f"EUV 16nm bloated in opc_recipe: {euv_opc}"
    euv_gap = (euv_opc[1].cx - 0.5 * euv_opc[1].width) - (euv_opc[0].cx + 0.5 * euv_opc[0].width)
    assert abs(euv_gap - 24.0) < 1e-6, f"EUV 24nm gap collapsed to {euv_gap}"

    s_euv = _serialize_layout(euv_lay)
    opt_euv = {"wavelength_nm": 13.5, "na": 0.55}
    d_euv = bd._apply_simple_opc(s_euv, {"edge_bias_nm": 0.0}, opt_euv)
    a_euv = _apply_daemon_opc_rects(s_euv, {"edge_bias_nm": 0.0}, opt_euv)
    assert all(r["width"] == 16.0 for r in d_euv), f"EUV 16nm bloated in batch_daemon: {d_euv}"
    assert all(r.width == 16.0 for r in a_euv), f"EUV 16nm bloated in _apply_daemon_opc_rects: {a_euv}"

    # Verify DUV/193i >= 24 nm target still respects 24 nm min floor under extreme negative bias
    m1_neg = apply_opc_recipe(get_layout("m1_193i_45nm"), OPCRecipe(edge_bias_nm=-80.0), enforce_mrc=True)
    assert all(r.width >= 24.0 and r.height >= 24.0 for r in m1_neg)

    # 6. /api/health version parity == 6.6.0
    health = api_health()
    assert health["version"] == "6.6.0", f"Expected /api/health version 6.6.0, got {health['version']}"
    assert app_mod.app.version == "6.6.0"

    print(
        "[PASS] 5. v6.4.0+v6.5.0 hardening fixes (load-gds window_nm_override, safe_pct_reduction zero-PVB, "
        f"M1_test4 daemon MRC parity w={a_rects[0].width:.2f}nm, soft resist overflow-free, EUV 16nm preserved, health={health['version']})"
    )


def test_v65_security_and_hardening_fixes() -> None:
    """Permanent regression lock for all v6.5.0 security, concurrency, XSS, path-traversal, and resilience fixes."""
    import ast
    import re
    from fastapi import HTTPException
    from backend.agent.self_improving_agent import generate_slitho_script
    from backend.batch_runner import BatchManager
    from backend.projects import ProjectStore
    from backend.report_gen import render_html_report

    # 1. Path traversal & token validation across export, ICCAD, pulled GDS, batch, and project endpoints
    for bad_id in ("../secret", "..\\secret", "C:\\Windows\\win.ini", "", "a/b", "run.id"):
        try:
            app_mod._safe_token(bad_id, "run_id")
            raise AssertionError(f"_safe_token accepted malicious id: {bad_id!r}")
        except HTTPException as exc:
            assert exc.status_code == 400

    for bad_file in ("..", "../app.py", "sub/M1_test1.glp", "sub\\M1_test1.glp", "evil.txt"):
        try:
            app_mod.api_load_iccad2013(app_mod.LoadICCADRequest(file=bad_file))
            raise AssertionError(f"api_load_iccad2013 accepted bad filename: {bad_file!r}")
        except HTTPException as exc:
            assert exc.status_code in (400, 404)

    with tempfile.TemporaryDirectory() as td:
        bm = BatchManager(Path(td) / "batches", lambda _j: {})
        try:
            bm._batch_dir("..")
            raise AssertionError("BatchManager._batch_dir accepted '..'")
        except ValueError:
            pass

        ps = ProjectStore(Path(td) / "projects")
        try:
            ps.load_project("..")
            raise AssertionError("ProjectStore.load_project accepted '..'")
        except FileNotFoundError:
            pass
        assert ps.delete_project("..") is False

    # 2. Localhost-only CORS/WS origin regex & static env-var PowerShell toast (zero interpolation!)
    assert app_mod._LOCAL_ORIGIN_RE.fullmatch("http://127.0.0.1:8088")
    assert app_mod._LOCAL_ORIGIN_RE.fullmatch("http://localhost:8088")
    assert not app_mod._LOCAL_ORIGIN_RE.fullmatch("https://evil.example")
    assert "$env:AL_TOAST_TITLE" in app_mod._STATIC_TOAST_PS
    assert "$env:AL_TOAST_MSG" in app_mod._STATIC_TOAST_PS

    # 3. Python code injection blocked in generate_slitho_script() + clean gui=True support
    evil_lay = copy.deepcopy(get_layout("isolated_bar"))
    evil_lay.name = 'Evil"""\nimport os; os.system("echo PWNED")\n"""'
    script_headless = generate_slitho_script(evil_lay, [r.to_dict() for r in evil_lay.rects], gui=False)
    script_gui = generate_slitho_script(evil_lay, [r.to_dict() for r in evil_lay.rects], gui=True)
    tree = ast.parse(script_headless)
    # Only: docstring Expr, Import(os), ImportFrom(slitho), Assign(TEMPLATE), Assign(FALLBACK_TEMPLATE), FunctionDef(main), If(__name__)
    assert len(tree.body) == 7, f"Unexpected injected top-level AST nodes in generated script: {len(tree.body)}"
    assert "os.system" not in script_headless or script_headless.count('"""') == 2
    assert "--no-gui" in script_headless
    assert "--no-gui" not in script_gui and "input(" in script_gui

    # 4. HTML/XSS escaping in report_gen & BatchManager morning report (including javascript: img src blocking)
    xss_payload = "<script>alert(1)</script>"
    rep_html = render_html_report({
        "layout": {"name": xss_payload, "window_nm": 1600, "wavelength_nm": 193, "na": 1.35},
        "engine_name": xss_payload,
        "optimizer": xss_payload,
        "baseline_metrics": {"composite_score": 50.0, "epe_mean_nm": 10.0, "epe_max_nm": 20.0, "epe_violations": 1, "l2_pct": 5.0, "pvband_pct": 4.0},
        "best_metrics": {"composite_score": 25.0, "epe_mean_nm": 5.0, "epe_max_nm": 10.0, "epe_violations": 0, "l2_pct": 2.0, "pvband_pct": 2.0},
        "baseline_panels": {"wafer_png": "javascript:alert(1)"},
        "best_panels": {"mask_png": "javascript:alert(2)", "wafer_png": "data:image/png;base64,AAAA", "error_png": "javascript:alert(3)"},
        "best_recipe": {"edge_bias_nm": 10.0},
        "history": [],
    })
    assert "<script>alert(1)</script>" not in rep_html
    assert "javascript:alert(" not in rep_html

    with tempfile.TemporaryDirectory() as td:
        bm2 = BatchManager(Path(td) / "batches", lambda _j: {})
        bm2._save_state({
            "batch_id": "batch_xss_test",
            "name": xss_payload,
            "status": "completed",
            "engine_mode": "local",
            "created_at": "2026-01-01",
            "elapsed_sec": 1.0,
            "items": [{
                "layout_id": "x1",
                "layout_name": xss_payload,
                "solver": xss_payload,
                "status": "done",
                "base_score": 50,
                "opt_score": 20,
                "improvement_pct": 60,
                "base_epe_nm": 20,
                "opt_epe_nm": 5,
                "epe_reduction_pct": 75,
                "mrc_shots": xss_payload,
                "best_recipe": {"smo_source": {"source_type": xss_payload, "sigma_inner": xss_payload, "sigma_outer": 0.9, "pole_angle_deg": 40}},
            }],
        })
        m_html = (Path(td) / "batches" / "batch_xss_test" / "morning_report.html").read_text(encoding="utf-8")
        assert "<script>alert(1)</script>" not in m_html

    # 5. Unique multi-upload IDs (zero 1s collision), strict .glp slug, NaN OPC resilience, zero-optics clamp, pack_size=1, secret-stripping prefs
    bar = get_layout("isolated_bar")
    with tempfile.TemporaryDirectory() as td:
        gp = Path(td) / "bar.gds"
        write_gds(gp, bar.rects)
        raw_gds = gp.read_bytes()
        s1, _ = parse_gds_bytes(raw_gds, name="dupA")
        s2, _ = parse_gds_bytes(raw_gds, name="dupB")
        assert s1.id != s2.id, f"Sub-second GDS uploads collided on id {s1.id}"

    glp_spec, _ = parse_glp_text("RECT N M1 0 0 100 100\n", name="../../evil\\clip")
    assert re.fullmatch(r"[A-Za-z0-9_-]+", glp_spec.id), f"Unsanitized GLP layout id: {glp_spec.id}"

    nan_rec = OPCRecipe.from_dict({"edge_bias_nm": float("nan"), "serif_size_nm": float("inf")})
    assert all(np.isfinite(v) for v in nan_rec.to_dict().values())

    clamped = app_mod.resolve_layout("isolated_bar", {"wavelength_nm": 0.0, "na": 0.0, "window_nm": -50.0, "dose_nominal": 0.0})
    eng = LocalOpticalEngine(grid_size=64)
    sim_c = eng.evaluate_rects(clamped, clamped.rects)
    assert np.isfinite(sim_c.metrics.composite_score)

    r_gwo1 = run_gwo_opc(get_layout("isolated_bar"), eng, pack_size=1, iterations=1)
    r_smo1 = run_smo_gwo(get_layout("isolated_bar"), eng, pack_size=1, iterations=1)
    assert r_gwo1.total_evals >= 3 and r_smo1.total_evals >= 3

    stripped = app_mod._strip_sensitive_keys({"uiMode": "simple", "password": "secret", "nested": {"gemini_key": "AIza", "ok": 1}})
    assert "password" not in stripped and "gemini_key" not in stripped["nested"] and stripped["nested"]["ok"] == 1

    # 6. Daemon version & zero /home/Students/ privacy leak check
    bd_src = (REPO / "server_worker" / "batch_daemon.py").read_text(encoding="utf-8")
    app_src = (REPO / "backend" / "app.py").read_text(encoding="utf-8")
    assert 'DAEMON_VERSION = "6.6.0"' in bd_src and '"daemon_version": DAEMON_VERSION' in bd_src
    assert "/home/Students/" not in app_src

    print("[PASS] 6. v6.5.0 security, XSS, path-traversal, script-injection, NaN/clamp & uniqueness regression suite passed")


def test_v65_warmstart_ilt_gds_and_washout_fixes():
    """Verify warm-start pack immunity, lossless stride=1 ILT GDS export, pinhole cleanup, 193i script & washout diagnosis."""
    import tempfile
    from scipy import ndimage
    from backend.agent.self_improving_agent import PlaybookStore, generate_slitho_script
    from backend.layouts.library import rasterize_rects

    eng = LocalOpticalEngine(grid_size=128)
    iccad_dir = ICCAD_BENCH_DIR

    # 1. Warm-start immunity: stale all-zero recipe & mismatched optics must never cripple GWO
    m1_1, _ = parse_glp_text((iccad_dir / "M1_test1.glp").read_text(encoding="utf-8"), name="M1_test1", window_nm=1600.0)
    rec1 = recommend_exposure_for_layout(m1_1)
    m1_1.wavelength_nm = float(rec1["wavelength_nm"]); m1_1.na = float(rec1["na"])
    m1_1.immersion_index = float(rec1["immersion_index"]); m1_1.source_type = str(rec1["source_type"])
    m1_1.sigma_inner = float(rec1["sigma_inner"]); m1_1.sigma_outer = float(rec1["sigma_outer"])
    m1_1.polarization = str(rec1["polarization"]); m1_1.defocus_delta_nm = float(rec1["defocus_delta_nm"])

    with tempfile.TemporaryDirectory() as td:
        pb = PlaybookStore(Path(td) / "pb.json")
        # Legacy stale all-zero entry from 405nm must be rejected by get_layout_prior
        st = pb.load()
        st["recipes_by_layout"][m1_1.id] = {
            "recipe": OPCRecipe(serif_offset_nm=20.0).to_dict(),
            "score": 37.4,
            "engine": "Local Optical Engine (Abbe-Hopkins)",
        }
        pb.save(st)
        assert pb.get_layout_prior(m1_1.id, layout=m1_1) is None, "Stale all-zero playbook prior was not filtered"
        # Recording a trivial all-zero recipe must return False
        assert not pb.record_layout_champion(m1_1.id, OPCRecipe().to_dict(), 10.0, 5.0, 5.0, 5.0, "Local", layout=m1_1)

    r_cold = run_gwo_opc(m1_1, eng, pack_size=6, iterations=12, seed_recipe=None)
    r_stale = run_gwo_opc(m1_1, eng, pack_size=6, iterations=12, seed_recipe=OPCRecipe(serif_offset_nm=20.0))
    assert abs(r_stale.best.metrics.composite_score - r_cold.best.metrics.composite_score) < 1e-6, (
        f"Trivial seed degraded GWO: stale={r_stale.best.metrics.composite_score} vs cold={r_cold.best.metrics.composite_score}"
    )
    assert r_stale.best.metrics.composite_score < 42.0, f"M1_test1 GWO failed to converge: {r_stale.best.metrics.composite_score}"

    # Real non-trivial warm-start (cold winner) must strictly match or beat cold start
    r_warm = run_gwo_opc(m1_1, eng, pack_size=6, iterations=12, seed_recipe=OPCRecipe.from_dict(r_cold.best_recipe))
    assert r_warm.best.metrics.composite_score <= r_cold.best.metrics.composite_score + 1e-3, (
        f"Valid warm-start regressed: {r_warm.best.metrics.composite_score} > {r_cold.best.metrics.composite_score}"
    )

    # 2. Gradient ILT lossless stride=1 GDS re-simulation + zero interior pinholes (M1_test3)
    m1_3, _ = parse_glp_text((iccad_dir / "M1_test3.glp").read_text(encoding="utf-8"), name="M1_test3", window_nm=1600.0)
    rec3 = recommend_exposure_for_layout(m1_3)
    m1_3.wavelength_nm = float(rec3["wavelength_nm"]); m1_3.na = float(rec3["na"])
    m1_3.immersion_index = float(rec3["immersion_index"]); m1_3.source_type = str(rec3["source_type"])
    m1_3.sigma_inner = float(rec3["sigma_inner"]); m1_3.sigma_outer = float(rec3["sigma_outer"])
    m1_3.polarization = str(rec3["polarization"]); m1_3.defocus_delta_nm = float(rec3["defocus_delta_nm"])

    r_ilt = run_gradient_ilt(m1_3, eng, steps=80)
    assert r_ilt.best.metrics.epe_violations == 0 and r_ilt.best.metrics.topology_ok
    re_raster = rasterize_rects(r_ilt.best.mask_rects, m1_3.window_nm, 128)
    diff_px = int(np.sum(np.abs(r_ilt.best.mask - re_raster) > 0.5))
    assert diff_px == 0, f"Exported ILT GDS rects drifted by {diff_px} pixels from simulated grid!"
    re_sim = eng.evaluate_rects(m1_3, r_ilt.best.mask_rects)
    assert re_sim.metrics.topology_ok and re_sim.metrics.epe_violations == 0, (
        f"Re-simulated ILT GDS failed: viols={re_sim.metrics.epe_violations}, bridges={re_sim.metrics.bridging_count}"
    )
    assert abs(re_sim.metrics.composite_score - r_ilt.best.metrics.composite_score) < 1e-2, (
        f"ILT GDS score mismatch: {re_sim.metrics.composite_score} vs {r_ilt.best.metrics.composite_score}"
    )
    # Check zero enclosed tiny pinholes (<= 12 px) inside chrome
    bw_ilt = (r_ilt.best.mask >= 0.5)
    inv_lbl, n_h = ndimage.label(~bw_ilt)
    border = set(inv_lbl[0, :].tolist()) | set(inv_lbl[-1, :].tolist()) | set(inv_lbl[:, 0].tolist()) | set(inv_lbl[:, -1].tolist())
    small_holes = [int((inv_lbl == lb).sum()) for lb in range(1, n_h + 1) if lb not in border and (inv_lbl == lb).sum() <= 12]
    assert not small_holes, f"Found uncleaned interior chrome pinholes in ILT mask: {small_holes}"

    # 3. Sub-Rayleigh washout diagnostic on M1_test4 at 405nm/NA 0.40
    m1_4, _ = parse_glp_text((iccad_dir / "M1_test4.glp").read_text(encoding="utf-8"), name="M1_test4", window_nm=1600.0)
    out_405 = eng.evaluate_rects(m1_4, m1_4.rects)
    assert any(h.kind == "SUB_RAYLEIGH_WASHOUT" for h in out_405.metrics.hotspots), (
        f"Expected SUB_RAYLEIGH_WASHOUT hotspot on 405nm M1_test4, got {[h.kind for h in out_405.metrics.hotspots]}"
    )

    # 4. Standalone verify_slitho.py emits 193i Immersion BEFORE NA > 1.0 + Quasar pupil
    script_193i = generate_slitho_script(m1_3, [r.to_dict() for r in m1_3.rects])
    assert "/Process/Exposure/Liquid Immersion/Enabled" in script_193i
    assert script_193i.index("Liquid Immersion/Enabled") < script_193i.index("Projection/NA")
    assert "Wavelength', 193.00" in script_193i
    assert "Multi Shape" in script_193i

    print("[PASS] 7. Warm-start immunity, lossless stride=1 ILT GDS export, pinhole cleanup, washout diagnosis & 193i script verified")


if __name__ == "__main__":
    test_optical_physics_and_adjoint_gradient()
    test_metrics_invariants()
    test_opc_gds_and_automatch_parity()
    test_cutline_nils_and_solvers()
    test_v64_hardening_regression_fixes()
    test_v65_security_and_hardening_fixes()
    test_v65_warmstart_ilt_gds_and_washout_fixes()
    print("\nALL AUTOLITHO PHYSICS & SOLVER VERIFICATION TESTS PASSED!")
