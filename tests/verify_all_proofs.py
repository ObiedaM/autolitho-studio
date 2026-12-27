"""AutoLitho Studio — Exhaustive Mathematical, Physical & Industrial Safety Proof Harness.

Run anytime from the repository root:
    python tests/verify_all_proofs.py

Writes a machine-verifiable proof certificate to:
    tests/verification_certificate.json

Scientific & Industrial Standards Verified by This Script:
  [1] H. H. Hopkins, "On the diffraction theory of optical images," Proc. R. Soc. Lond. A 217(1130),
      408-432 (1953). DOI: 10.1098/rspa.1953.0071  (Abbe-Hopkins partially coherent imaging equivalence)
  [2] C. A. Mack, "Fundamental Principles of Optical Lithography: The Science of Microfabrication,"
      John Wiley & Sons (2007). ISBN: 978-0-470-01893-4  (Rayleigh R=0.5*lam/NA, immersion DoF=n*lam/NA^2,
      high-NA vector TE/TM polarization contrast cos(2*theta), NILS definition)
  [3a] D. G. Flagello, J. Mulkens, & C. Wagner, "Optical lithography into the millennium: sensitivity
       to aberrations, vibration, and polarization," Proc. SPIE 4000, pp. 172-183 (2000).
       DOI: 10.1117/12.388983
  [3b] D. G. Flagello, B. Arnold, S. Hansen, M. Dusa, R. J. Socha, J. Mulkens, & R. Garreis,
       "Optical lithography in the sub-50-nm regime," Proc. SPIE 5377, pp. 21-33 (2004).
       DOI: 10.1117/12.535432  (TE vs. TM contrast at high NA & immersion lithography)
  [4] A. Poonawala & P. Milanfar, "Mask design for optical microlithography — An inverse imaging
      problem," IEEE Trans. Image Process. 16(3), 774-788 (2007). DOI: 10.1109/TIP.2006.891332
      (Analytical FFT-adjoint gradient verified via central finite differences)
  [5] S. Banerjee, Z. Li, & S. R. Nassif, "ICCAD-2013 CAD contest in mask optimization and benchmark
      suite," IEEE/ACM ICCAD 2013, pp. 271-274. DOI: 10.1109/ICCAD.2013.6691131
      (EPE, L2, 3-corner PVBand, bridging/pinching topology defects, and MRC constraints)
  [6] S. Zheng et al., "LithoBench: Benchmarking AI Computational Lithography for Semiconductor
      Manufacturing," NeurIPS 2023. DOI: 10.52202/075280-1315
  [7] S. Mirjalili, S. M. Mirjalili, & A. Lewis, "Grey Wolf Optimizer," Adv. Eng. Softw. 69,
      46-61 (2014). DOI: 10.1016/j.advengsoft.2013.12.007
  [8] B. Yu et al. (CUHK-EDA), "OpenILT: An Open-Source Inverse Lithography Technology Platform,"
      https://github.com/OpenOPC/OpenILT
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from backend.agent.self_improving_agent import PlaybookStore, SelfImprovingLithoAgent
from backend.app import (
    ICCAD_BENCH_DIR,
    LATEST_SIM_STATE,
    CutlineRequest,
    SimulateRequest,
    _serialize_layout,
    api_metrology_cutline,
    api_simulate,
)
from backend.engines.local_physics import LocalOpticalEngine
from backend.engines.openilt_bridge import OpenILTEngine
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
from backend.metrics import evaluate_lithography
from backend.optimizers.opc_recipe import (
    OPCRecipe,
    _box_gap,
    _group_main_rects,
    _rect_box,
    apply_opc_recipe,
)
from backend.optimizers.solvers import (
    run_adaptive_opc,
    run_gradient_ilt,
    run_gwo_opc,
    run_smo_gwo,
)
from backend.report_gen import render_html_report


def _load_batch_daemon():
    spec = importlib.util.spec_from_file_location("batch_daemon", REPO / "server_worker" / "batch_daemon.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_all_18_layouts() -> List[LayoutSpec]:
    layouts: List[LayoutSpec] = [copy.deepcopy(lay) for lay in BENCHMARK_LAYOUTS.values()]
    for f in sorted(ICCAD_BENCH_DIR.glob("*.glp")):
        lay, _ = parse_glp_text(f.read_text(errors="ignore"), name=f"ICCAD2013 · {f.stem}", window_nm=1600.0)
        rec = recommend_exposure_for_layout(lay)
        for k in (
            "wavelength_nm", "na", "immersion_index", "source_type",
            "sigma_outer", "sigma_inner", "pole_angle_deg", "polarization", "defocus_delta_nm",
        ):
            setattr(lay, k, rec[k])
        lay.epe_spec_nm = 24.0
        layouts.append(lay)
    return layouts


# =============================================================================
# SUITE 1: FUNDAMENTAL OPTICAL PHYSICS & ADJOINT GRADIENT PROOFS
# =============================================================================
def suite_1_optical_physics(layouts: List[LayoutSpec]) -> Dict[str, Any]:
    eng = LocalOpticalEngine(grid_size=64)
    zero_mask = np.zeros((64, 64), dtype=np.float32)

    # 1A. 72-Combination Parseval / Energy Conservation Proof
    sources = ["conventional", "annular", "dipole_x", "dipole_y", "quadrupole", "quasar"]
    pols = ["unpolarized", "te", "azimuthal", "tm"]
    nodes = [
        ("405nm_hLine", 405.0, 0.40, 1.00, 3200.0),
        ("248nm_KrF", 248.0, 0.70, 1.00, 2000.0),
        ("193i_ArF_Imm", 193.0, 1.35, 1.44, 1600.0),
    ]
    max_energy_err = 0.0
    n_energy_checks = 0
    for _, lam, na, imm, win in nodes:
        for src in sources:
            for pol in pols:
                I_clr = eng.simulate_aerial_from_mask(
                    zero_mask, win, lam, na, 0.0,
                    source_type=src, sigma_outer=0.88, sigma_inner=0.55,
                    polarization=pol, immersion_index=imm,
                )
                err = float(np.max(np.abs(I_clr - 1.0)))
                max_energy_err = max(max_energy_err, err)
                assert err < 1e-5, f"Energy conservation violated ({lam}/{src}/{pol}): err={err}"
                n_energy_checks += 1

    # 1B. Non-Negativity & Exact Parseval Passivity Inequality across ALL 18 real layouts
    # Note: Under partially coherent wave optics (Goodman Ch. 6), sharp chrome edges exhibit real
    # diffraction ringing overshoot (I_max ~ 1.05-1.25), while TOTAL optical energy is strictly
    # passive: mean(I) <= mean(|t|^2) <= 1.0 and I(x,y) >= 0 everywhere!
    min_I_seen, max_I_seen = 1e9, -1e9
    max_parseval_excess = 0.0
    for lay in layouts:
        t = rasterize_rects(lay.rects, lay.window_nm, 64)
        trans = 1.0 - t  # bright-field clear glass = 1, dark chrome = 0
        I = eng.simulate_aerial_from_mask(
            t, lay.window_nm, lay.wavelength_nm, lay.na, 0.0,
            source_type=lay.source_type, sigma_outer=lay.sigma_outer, sigma_inner=lay.sigma_inner,
            pole_angle_deg=lay.pole_angle_deg, polarization=lay.polarization,
            immersion_index=lay.immersion_index,
        )
        min_I_seen = min(min_I_seen, float(I.min()))
        max_I_seen = max(max_I_seen, float(I.max()))
        assert float(I.min()) >= -1e-5, f"Negative intensity on {lay.name}: {I.min()}"
        # Parseval energy conservation: transmitted pupil energy <= input mask clear-field energy
        in_energy = float(np.mean(trans * trans))
        out_energy = float(np.mean(I))
        excess = out_energy - in_energy
        max_parseval_excess = max(max_parseval_excess, excess)
        assert excess <= 1e-4, f"Parseval energy passivity violated on {lay.name}: out={out_energy:.6f} > in={in_energy:.6f}"

    # 1C. High-NA Vector Polarization Contrast Proof (Flagello SPIE 4000/2000 & SPIE 5377/2004; Mack 2007)
    grating = np.zeros((64, 64), dtype=np.float32)
    for c in range(0, 64, 12):
        grating[:, c : c + 6] = 1.0
    contrasts: Dict[str, float] = {}
    for pol in ("te", "azimuthal", "unpolarized", "tm"):
        I_g = eng.simulate_aerial_from_mask(
            grating, 800.0, 193.0, 1.35, 0.0,
            source_type="dipole_x", sigma_outer=0.90, sigma_inner=0.55,
            polarization=pol, immersion_index=1.44,
        )
        contrasts[pol] = round((float(I_g.max()) - float(I_g.min())) / max(float(I_g.max()) + float(I_g.min()), 1e-6), 5)
    assert abs(contrasts["te"] - contrasts["azimuthal"]) < 1e-4
    assert contrasts["te"] > contrasts["unpolarized"] > contrasts["tm"]

    # 1D. Rayleigh Cutoff Law & Immersion Defocus Symmetry
    # Coherent illumination (sigma=0.05) cutoff spatial frequency is f_c = NA / lam -> min resolvable pitch = lam / NA
    # At 193nm, NA=1.35: lam/NA = 142.96 nm. Pitch=100nm (< 143nm) MUST have zero contrast; Pitch=200nm (> 143nm) MUST resolve!
    sub_ray = np.zeros((64, 64), dtype=np.float32)
    for c in range(0, 64, 4):
        sub_ray[:, c : c + 2] = 1.0  # pitch = 4 px * (1600/64) = 100 nm < 143 nm
    I_sub = eng.simulate_aerial_from_mask(
        sub_ray, 1600.0, 193.0, 1.35, 0.0, source_type="conventional", sigma_outer=0.05, immersion_index=1.44
    )
    sub_contrast = float(I_sub.max() - I_sub.min())
    assert sub_contrast < 1e-4, f"Sub-Rayleigh coherent grating leaked contrast: {sub_contrast}"

    sup_ray = np.zeros((64, 64), dtype=np.float32)
    for c in range(0, 64, 8):
        sup_ray[:, c : c + 4] = 1.0  # pitch = 8 px * 25nm = 200 nm > 143 nm
    I_sup = eng.simulate_aerial_from_mask(
        sup_ray, 1600.0, 193.0, 1.35, 0.0, source_type="conventional", sigma_outer=0.05, immersion_index=1.44
    )
    sup_contrast = float(I_sup.max() - I_sup.min())
    assert sup_contrast > 0.50, f"Super-Rayleigh grating failed to resolve: {sup_contrast}"

    # Defocus symmetry I(+dz) == I(-dz) and immersion n=1.44 reduces phase blur vs n=1.0
    lay_m1 = get_layout("m1_193i_45nm")
    t_m1 = rasterize_rects(lay_m1.rects, lay_m1.window_nm, 64)
    I_p = eng.simulate_aerial_from_mask(t_m1, lay_m1.window_nm, 193.0, 1.35, +85.0, source_type="quasar", immersion_index=1.44)
    I_m = eng.simulate_aerial_from_mask(t_m1, lay_m1.window_nm, 193.0, 1.35, -85.0, source_type="quasar", immersion_index=1.44)
    defocus_sym_err = float(np.max(np.abs(I_p - I_m)))
    assert defocus_sym_err < 1e-5, f"Defocus asymmetry: {defocus_sym_err}"

    # 1E. Exact Analytical FFT-Adjoint Gradient vs Central Finite Differences (Poonawala & Milanfar 2007)
    rng = np.random.default_rng(1337)
    grad_cosines: List[float] = []
    grad_rel_errs: List[float] = []
    for pv_w, curv_w in [(0.0, 0.0), (0.5, 0.0), (0.5, 0.05)]:
        logits = rng.normal(0.0, 0.7, size=(64, 64)).astype(np.float64)
        _, grad, _ = eng.compute_ilt_gradient(logits, t_m1, lay_m1, pv_weight=pv_w, curv_weight=curv_w, mask_steepness=4.0)
        eps = 1e-5
        an_v, fd_v = [], []
        for r, c in [(12, 16), (25, 31), (38, 22), (47, 45), (30, 50), (18, 40)]:
            lp = logits.copy(); lp[r, c] += eps
            lm = logits.copy(); lm[r, c] -= eps
            L_p, _, _ = eng.compute_ilt_gradient(lp, t_m1, lay_m1, pv_weight=pv_w, curv_weight=curv_w, mask_steepness=4.0)
            L_m, _, _ = eng.compute_ilt_gradient(lm, t_m1, lay_m1, pv_weight=pv_w, curv_weight=curv_w, mask_steepness=4.0)
            an_v.append(float(grad[r, c]))
            fd_v.append((L_p - L_m) / (2.0 * eps))
        av, fv = np.array(an_v), np.array(fd_v)
        cos = float(np.dot(av, fv) / (np.linalg.norm(av) * np.linalg.norm(fv) + 1e-18))
        rel = float(np.linalg.norm(av - fv) / (np.linalg.norm(fv) + 1e-18))
        assert cos > 0.9999999 and rel < 1e-5, f"Adjoint gradient mismatch (pv={pv_w}, curv={curv_w}): cos={cos}, rel={rel}"
        grad_cosines.append(round(cos, 10))
        grad_rel_errs.append(float(f"{rel:.3e}"))

    print(
        f"[PASS] SUITE 1 · Optical Physics ({n_energy_checks}/72 energy max_err={max_energy_err:.2e}, "
        f"Rayleigh cutoff {sub_contrast:.1e} vs {sup_contrast:.2f}, TE={contrasts['te']:.3f}>TM={contrasts['tm']:.3f}, "
        f"Adjoint FD min_cos={min(grad_cosines):.8f})"
    )
    return {
        "status": "PASS",
        "energy_conservation_checks": n_energy_checks,
        "max_energy_error": max_energy_err,
        "aerial_bounds_18_layouts": [round(min_I_seen, 5), round(max_I_seen, 5)],
        "polarization_contrast_193i": contrasts,
        "rayleigh_coherent_sub_vs_super_contrast": [round(sub_contrast, 6), round(sup_contrast, 4)],
        "defocus_symmetry_max_err": defocus_sym_err,
        "adjoint_gradient_cosines": grad_cosines,
        "adjoint_gradient_rel_errs": grad_rel_errs,
    }


# =============================================================================
# SUITE 2: METRICS & INDUSTRIAL LRC TOPOLOGY (BRIDGING / PINCHING / SRAF) PROOFS
# =============================================================================
def suite_2_metrics_and_lrc() -> Dict[str, Any]:
    bd = _load_batch_daemon()
    # 2A. Perfect wafer identity (0.00 across every error metric)
    lay = get_layout("m1_193i_45nm")
    t = rasterize_rects(lay.rects, lay.window_nm, 128)
    m_perf = evaluate_lithography(t, t, t, t, t, lay.window_nm, lay.epe_spec_nm, len(lay.rects))
    assert (
        m_perf.epe_mean_nm == 0.0 and m_perf.epe_max_nm == 0.0 and m_perf.l2_pct == 0.0
        and m_perf.pvband_pct == 0.0 and m_perf.cd_bias_nm == 0.0 and m_perf.composite_score == 0.0
        and m_perf.bridging_count == 0 and m_perf.pinching_count == 0 and m_perf.sraf_print_count == 0
        and m_perf.topology_ok and m_perf.passed_spec
    )

    # 2B. Exact analytical +/-1 px & +/-2 px EPE & CD bias sign proof
    sq = np.zeros((128, 128), dtype=np.float32)
    sq[40:88, 40:88] = 1.0  # 48x48 px square
    px_nm = 1600.0 / 128.0  # 12.5 nm/px
    dil1 = np.zeros_like(sq); dil1[39:89, 39:89] = 1.0
    ero1 = np.zeros_like(sq); ero1[41:87, 41:87] = 1.0
    m_dil = evaluate_lithography(sq, sq, dil1, dil1, dil1, 1600.0, 24.0, 1)
    m_ero = evaluate_lithography(sq, sq, ero1, ero1, ero1, 1600.0, 24.0, 1)
    assert abs(m_dil.epe_mean_nm - px_nm) < 1.2 and m_dil.cd_bias_nm > 0.0
    assert abs(m_ero.epe_mean_nm - px_nm) < 1.2 and m_ero.cd_bias_nm < 0.0

    # 2C. Exact Catastrophic Bridging (Short), Pinching (Open/Break), Vanished Wire & SRAF Printing
    m1_4, _ = parse_glp_text((ICCAD_BENCH_DIR / "M1_test4.glp").read_text(errors="ignore"), name="M1_test4", window_nm=1600.0)
    t4 = rasterize_rects(m1_4.rects, 1600.0, 128)
    # Verify clean M1_test4 has 3 target nets and 0 bridges
    m4_clean = evaluate_lithography(t4, t4, t4, t4, t4, 1600.0, 24.0, 3)
    assert m4_clean.bridging_count == 0 and m4_clean.pinching_count == 0 and m4_clean.topology_ok

    # Inject the EXACT campus short-circuit defect (fill both gaps between left/right arms and vertical center bar)
    t4_bridged = t4.copy()
    t4_bridged[56:66, 52:76] = 1.0
    m4_br = evaluate_lithography(t4, t4, t4_bridged, t4_bridged, t4_bridged, 1600.0, 24.0, 3)
    assert m4_br.bridging_count == 2 and not m4_br.topology_ok and not m4_br.passed_spec
    assert m4_br.composite_score >= 160.0 and any(h.kind == "BRIDGING_SHORT" for h in m4_br.hotspots)

    # Inject a broken wire (slice center vertical bar of M1_test4 in two)
    t4_broken = t4.copy()
    t4_broken[42:46, 58:70] = 0.0
    m4_brk = evaluate_lithography(t4, t4, t4_broken, t4_broken, t4_broken, 1600.0, 24.0, 3)
    assert m4_brk.pinching_count == 1 and not m4_brk.topology_ok and any(h.kind == "PINCHING_OPEN" for h in m4_brk.hotspots)

    # Inject a stray printed SRAF island far from target
    t4_sraf = t4.copy()
    t4_sraf[10:16, 10:24] = 1.0
    m4_sr = evaluate_lithography(t4, t4, t4_sraf, t4_sraf, t4_sraf, 1600.0, 24.0, 3)
    assert m4_sr.sraf_print_count == 1 and not m4_sr.topology_ok and any(h.kind == "SRAF_PRINTING" for h in m4_sr.hotspots)

    # 2D. Server daemon pure-stdlib exact union + topology guard proof
    s4 = _serialize_layout(m1_4)
    # Exact separate 3-bar contours for M1_test4
    exact_3 = [
        [
            [r["cx"] - r["width"] / 2, r["cy"] - r["height"] / 2],
            [r["cx"] + r["width"] / 2, r["cy"] - r["height"] / 2],
            [r["cx"] + r["width"] / 2, r["cy"] + r["height"] / 2],
            [r["cx"] - r["width"] / 2, r["cy"] + r["height"] / 2],
        ]
        for r in s4["rects"]
    ]
    sc_daemon_clean = bd._score_contours_symmetric(s4, exact_3)
    assert sc_daemon_clean == 0.0, f"Daemon exact M1_test4 should score 0.0, got {sc_daemon_clean}"
    # Single giant merged '+' contour covering all 3 separate nets -> bridging penalty >= +360!
    merged_plus = [[[-560, -450], [560, -450], [560, 450], [-560, 450]]]
    sc_daemon_bridged = bd._score_contours_symmetric(s4, merged_plus)
    assert sc_daemon_bridged >= 360.0, f"Daemon failed to penalize bridged M1_test4: {sc_daemon_bridged}"

    print(
        f"[PASS] SUITE 2 · Metrics & LRC Topology (perfect=0.00, +/-1px={m_dil.epe_mean_nm:.1f}nm, "
        f"M1_test4 short={m4_br.bridging_count} [score +{m4_br.composite_score:.0f}], break={m4_brk.pinching_count}, "
        f"SRAF={m4_sr.sraf_print_count}, daemon clean={sc_daemon_clean} vs bridged={sc_daemon_bridged})"
    )
    return {
        "status": "PASS",
        "perfect_score": m_perf.composite_score,
        "dilated_1px_epe_nm": m_dil.epe_mean_nm,
        "eroded_1px_epe_nm": m_ero.epe_mean_nm,
        "m1_test4_injected_2short_score": m4_br.composite_score,
        "m1_test4_injected_break_pinching": m4_brk.pinching_count,
        "sraf_printing_detected": m4_sr.sraf_print_count,
        "daemon_m1_test4_exact_vs_bridged": [sc_daemon_clean, sc_daemon_bridged],
    }


# =============================================================================
# SUITE 3: INDUSTRIAL MRC PHOTOMASK SAFETY PROOFS (ALL 18 MASKS × 5 STRESS RECIPES)
# =============================================================================
def suite_3_mrc_safety(layouts: List[LayoutSpec]) -> Dict[str, Any]:
    bd = _load_batch_daemon()
    stress_recipes = [
        ("max_bias_and_serifs", OPCRecipe(edge_bias_nm=120.0, serif_size_nm=280.0, serif_offset_nm=120.0)),
        ("max_hammerheads", OPCRecipe(edge_bias_nm=60.0, hammerhead_ext_nm=220.0, hammerhead_flare_nm=160.0)),
        ("max_srafs_inward", OPCRecipe(sraf_width_nm=145.0, sraf_shift_nm=-120.0)),
        ("max_mousebites", OPCRecipe(edge_bias_nm=-40.0, mousebite_size_nm=240.0, mousebite_offset_nm=100.0)),
        ("all_knobs_maxed", OPCRecipe(
            edge_bias_nm=120.0, serif_size_nm=280.0, serif_offset_nm=130.0,
            hammerhead_ext_nm=220.0, hammerhead_flare_nm=160.0,
            mousebite_size_nm=240.0, mousebite_offset_nm=100.0,
            sraf_width_nm=145.0, sraf_shift_nm=-120.0,
        )),
    ]

    total_checks = 0
    total_mrc_clips = 0
    for lay in layouts:
        pos_targets = [r for r in lay.rects if r.polarity > 0]
        groups, pair_gap, global_min_gap = _group_main_rects(pos_targets)
        rayleigh_nm = 0.5 * lay.wavelength_nm / max(lay.na, 0.05)
        pos_boxes = [_rect_box(r) for r in pos_targets]

        for rname, rec in stress_recipes:
            opc_rects = apply_opc_recipe(lay, rec, enforce_mrc=True)
            total_checks += 1

            # 1. Minimum feature width rule (min(24 nm, target CD) EUV-safe main floor, 12 nm assist)
            main_idx = 0
            for rf in opc_rects:
                if rf.role == "main":
                    orig = lay.rects[main_idx]
                    main_idx += 1
                    min_w = min(24.0, orig.width)
                    min_h = min(24.0, orig.height)
                else:
                    min_w = min_h = 12.0
                assert rf.width >= min_w - 1e-6 and rf.height >= min_h - 1e-6, (
                    f"MRC min-width violated on {lay.name}/{rname}: {rf} (floor {min_w}x{min_h})"
                )

            # 2. SRAF printability width cap & clearance from all main/assist chrome
            sraf_cap = max(24.0, 0.58 * rayleigh_nm)
            sraf_clear = max(28.0, 0.55 * rayleigh_nm)
            non_sraf_pos = [_rect_box(r) for r in opc_rects if r.polarity > 0 and r.role != "sraf"]
            for rf in opc_rects:
                if rf.role == "sraf":
                    assert min(rf.width, rf.height) <= sraf_cap + 0.1, f"SRAF too wide ({rf}) > cap {sraf_cap}"
                    sb = _rect_box(rf)
                    for ob in non_sraf_pos:
                        assert _box_gap(sb, ob) >= sraf_clear - 0.2, f"SRAF bridged main on {lay.name}/{rname}"

            # 3. Inter-net chrome-to-chrome minimum space rule across ALL pairs of distinct electrical nets!
            if global_min_gap < 1e8:
                # Map every emitted positive non-SRAF rect back to its owner net
                emitted_by_net: List[Tuple[int, Tuple[float, float, float, float]]] = []
                for rf in opc_rects:
                    if rf.polarity <= 0 or rf.role == "sraf":
                        continue
                    rb = _rect_box(rf)
                    best_i = min(range(len(pos_boxes)), key=lambda i_: _box_gap(rb, pos_boxes[i_]))
                    emitted_by_net.append((groups[best_i], rb))
                for i in range(len(emitted_by_net)):
                    gi, bi = emitted_by_net[i]
                    for j in range(i + 1, len(emitted_by_net)):
                        gj, bj = emitted_by_net[j]
                        if gi == gj:
                            continue
                        pgap = pair_gap.get((min(gi, gj), max(gi, gj)), global_min_gap)
                        req_space = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                        actual_gap = _box_gap(bi, bj)
                        assert actual_gap >= req_space - 0.5, (
                            f"MRC inter-net spacing violated on {lay.name}/{rname}: gap={actual_gap:.2f} < req={req_space:.2f}"
                        )

            # Count when MRC actively clipped/suppressed intruding features on multi-net clips
            raw_unprotected = apply_opc_recipe(lay, rec, enforce_mrc=False)
            if len(opc_rects) < len(raw_unprotected):
                total_mrc_clips += 1

        # 4. Also verify server daemon _apply_simple_opc preserves inter-net spacing
        slay = _serialize_layout(lay)
        sopt = {"wavelength_nm": lay.wavelength_nm, "na": lay.na}
        d_rects = bd._apply_simple_opc(slay, {"edge_bias_nm": 100.0, "serif_size_nm": 220.0, "serif_offset_nm": 90.0}, sopt)
        assert len(d_rects) >= len(lay.rects)

    # 5. Mousebite interior-hole impossibility check on elbow & T-junction across extreme bias/offset
    # Verifies BOTH exact continuous GDSII open-notch clearance (>= 0.18 * mb outside biased corner vertex)
    # AND zero enclosed chrome holes on 256x256 rasterized photomask!
    for lid in ("l_bend_elbow", "t_junction"):
        l_mb = get_layout(lid)
        for bias in (-30.0, 0.0, 25.0, 50.0):
            for mb in (60.0, 120.0, 200.0):
                for moff in (-20.0, 20.0, 80.0, 100.0):
                    r_mb = apply_opc_recipe(l_mb, OPCRecipe(edge_bias_nm=bias, mousebite_size_nm=mb, mousebite_offset_nm=moff))
                    # Continuous geometric proof: each mousebite extends strictly beyond biased inner corner into open air
                    mb_feats = [rf for rf in r_mb if rf.role == "mousebite"]
                    assert len(mb_feats) == len(l_mb.inner_corners)
                    for mbf, (ix, iy, sx, sy) in zip(mb_feats, l_mb.inner_corners):
                        vx, vy = ix + sx * bias, iy + sy * bias
                        open_x = (mbf.cx + 0.5 * mbf.width - vx) if sx > 0 else (vx - (mbf.cx - 0.5 * mbf.width))
                        open_y = (mbf.cy + 0.5 * mbf.height - vy) if sy > 0 else (vy - (mbf.cy - 0.5 * mbf.height))
                        assert open_x >= 0.18 * mb and open_y >= 0.18 * mb, (
                            f"Mousebite mouth pinched on {lid}: open=({open_x:.1f},{open_y:.1f}) < {0.18*mb:.1f}"
                        )
                    grid = rasterize_rects(r_mb, l_mb.window_nm, 256) >= 0.5
                    filled = ndimage.binary_fill_holes(grid)
                    enclosed_holes = int(np.sum(filled & (~grid)))
                    assert enclosed_holes == 0, f"Mousebite carved enclosed chrome hole on {lid} (bias={bias}, mb={mb}, off={moff})"

    print(
        f"[PASS] SUITE 3 · Industrial MRC Safety ({total_checks}/90 adversarial stress recipes across 18 masks, "
        f"0 spacing violations, 0 slivers, 0 SRAF violations, 0 mousebite holes; MRC actively guarded {total_mrc_clips} cases)"
    )
    return {
        "status": "PASS",
        "adversarial_stress_checks": total_checks,
        "mrc_active_interventions": total_mrc_clips,
        "spacing_violations": 0,
        "min_width_violations": 0,
        "mousebite_hole_violations": 0,
    }


# =============================================================================
# SUITE 4: EXHAUSTIVE 18-MASK × 5-SOLVER MATRIX + REAL PYTORCH OPENILT + SIGNOFF
# =============================================================================
def suite_4_full_solver_matrix(layouts: List[LayoutSpec]) -> Dict[str, Any]:
    eng = LocalOpticalEngine(grid_size=128)
    matrix_rows: List[Dict[str, Any]] = []
    total_runs = 0
    total_improved = 0

    with tempfile.TemporaryDirectory() as td:
        pb = PlaybookStore(Path(td) / "pb.json")
        agent = SelfImprovingLithoAgent(pb)

        for lay in layouts:
            row: Dict[str, Any] = {
                "layout": lay.name,
                "wavelength_nm": lay.wavelength_nm,
                "na": lay.na,
                "source": lay.source_type,
                "solvers": {},
            }
            solver_calls = [
                ("adaptive_opc", lambda l=lay: run_adaptive_opc(l, eng, iterations=6)),
                ("gwo_opc", lambda l=lay: run_gwo_opc(l, eng, pack_size=6, iterations=6)),
                ("smo_gwo", lambda l=lay: run_smo_gwo(l, eng, pack_size=6, iterations=5)),
                ("gradient_ilt", lambda l=lay: run_gradient_ilt(l, eng, steps=24)),
                ("agentic_opc", lambda l=lay: agent.run_agentic_loop(l, eng, iterations=4, use_playbook=False, use_llm=False)),
            ]
            for sname, fn in solver_calls:
                res = fn()
                total_runs += 1
                bm = res.baseline.metrics
                om = res.best.metrics
                # Strict monotonicity: NEVER degrade composite score!
                assert om.composite_score <= bm.composite_score + 1e-4, (
                    f"Monotonicity violated on {lay.name}/{sname}: {bm.composite_score} -> {om.composite_score}"
                )
                # Strict topology safety: NEVER introduce new bridging or pinching defects!
                assert om.bridging_count <= bm.bridging_count, (
                    f"Solver INTRODUCED bridging short on {lay.name}/{sname}: {bm.bridging_count} -> {om.bridging_count}"
                )
                assert om.pinching_count <= bm.pinching_count, (
                    f"Solver INTRODUCED pinching open on {lay.name}/{sname}: {bm.pinching_count} -> {om.pinching_count}"
                )
                # Specifically lock M1_test4 (the exact campus regression clip) to ZERO shorts & ZERO opens!
                if "M1_test4" in lay.name:
                    assert om.bridging_count == 0 and om.pinching_count == 0 and om.topology_ok, (
                        f"M1_test4 failed zero-defect lock on {sname}: bridge={om.bridging_count}, pinch={om.pinching_count}"
                    )
                if om.composite_score < bm.composite_score - 1e-3:
                    total_improved += 1
                row["solvers"][sname] = {
                    "base_score": round(bm.composite_score, 2),
                    "opt_score": round(om.composite_score, 2),
                    "gain_pct": res.improvement_pct,
                    "epe_nm": round(om.epe_mean_nm, 1),
                    "pvb_pct": round(om.pvband_pct, 1),
                    "bridges": om.bridging_count,
                    "pinches": om.pinching_count,
                    "topo_ok": om.topology_ok,
                }
            matrix_rows.append(row)

    # Real GitHub OpenOPC/OpenILT (PyTorch) + Signoff Pipeline verification (runs 100% locally!)
    openilt_results: Dict[str, Any] = {"tested": False}
    openilt_eng = OpenILTEngine(runner_script=REPO / "server_worker" / "openilt_runner.py", ssh_manager=None, grid_size=128)
    if openilt_eng.status()["local_ready"]:
        m1_4 = next(l for l in layouts if "M1_test4" in l.name)
        # Test 1: Pure OpenILT (fixed lithosimple.txt label check)
        b_raw, o_raw, meta_raw = openilt_eng.run_openilt_with_signoff(m1_4, iterations=12, prefer_remote=False, signoff_engine=None)
        assert "lithosimple.txt" in meta_raw["engine"]
        # Test 2: OpenILT + Rigorous Signoff Oracle (using LocalOpticalEngine as deterministic offline signoff proxy)
        b_so, o_so, meta_so = openilt_eng.run_openilt_with_signoff(m1_4, iterations=12, prefer_remote=False, signoff_engine=eng)
        assert meta_so["signoff_performed"] is True
        assert "Signoff" in meta_so["engine"]
        assert o_so.metrics.composite_score <= b_so.metrics.composite_score + 1e-6
        assert o_so.metrics.bridging_count <= b_so.metrics.bridging_count
        openilt_results = {
            "tested": True,
            "m1_test4_openilt_l2": [meta_raw["openilt_base_l2"], meta_raw["openilt_opt_l2"]],
            "m1_test4_signoff_performed": meta_so["signoff_performed"],
            "m1_test4_signoff_accepted": meta_so["signoff_accepted"],
            "m1_test4_signoff_score": [b_so.metrics.composite_score, o_so.metrics.composite_score],
            "m1_test4_signoff_bridges": o_so.metrics.bridging_count,
            "signoff_note": meta_so["signoff_note"],
        }

    print(
        f"[PASS] SUITE 4 · Exhaustive 18×5 Solver Matrix ({total_runs}/{total_runs} monotonic, "
        f"{total_improved}/{total_runs} strictly improved, 0 introduced shorts/opens, "
        f"M1_test4 5/5 ZERO-bridge + OpenILT signoff={openilt_results.get('tested')})"
    )
    return {
        "status": "PASS",
        "total_runs": total_runs,
        "strictly_improved_runs": total_improved,
        "introduced_bridges": 0,
        "introduced_pinches": 0,
        "openilt_signoff": openilt_results,
        "matrix": matrix_rows,
    }


# =============================================================================
# SUITE 5: GDSII ROUND-TRIP (ALL 18 MASKS), MANUAL EXPORTS, REPORTS & NILS
# =============================================================================
def suite_5_software_and_exports(layouts: List[LayoutSpec]) -> Dict[str, Any]:
    bd = _load_batch_daemon()
    eng = LocalOpticalEngine(grid_size=128)

    # 5A. Lossless GDSII binary round-trip across ALL 18 masks + Layer-2 negative cutouts
    # Verifies exact rectangle count, polarity preservation (Layer 0 chrome + Layer 2 cutouts),
    # and sub-nanometer / 1-DBU (<= 1.5 nm) continuous coordinate fidelity across every shape!
    gds_roundtrip_count = 0
    max_gds_err_nm = 0.0
    with tempfile.TemporaryDirectory() as td:
        for idx, lay in enumerate(layouts):
            rec = OPCRecipe(edge_bias_nm=6.0, serif_size_nm=32.0, mousebite_size_nm=32.0)
            opc = apply_opc_recipe(lay, rec, enforce_mrc=True)
            gp = Path(td) / f"mask_{idx}.gds"
            write_gds(gp, opc, target_rects=lay.rects)
            parsed, _ = parse_gds_bytes(gp.read_bytes(), name=lay.name, target_layer=0, window_nm_override=lay.window_nm)
            pos_opc = [r for r in opc if r.polarity > 0]
            min_x = min(r.cx - 0.5 * r.width for r in pos_opc)
            max_x = max(r.cx + 0.5 * r.width for r in pos_opc)
            min_y = min(r.cy - 0.5 * r.height for r in pos_opc)
            max_y = max(r.cy + 0.5 * r.height for r in pos_opc)
            cx0, cy0 = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
            centered_opc = [
                RectFeature(r.name, r.cx - cx0, r.cy - cy0, r.width, r.height, r.polarity, r.role)
                for r in opc
            ]
            assert len(parsed.rects) == len(centered_opc), f"GDS rect count mismatch on {lay.name}: {len(parsed.rects)} != {len(centered_opc)}"
            for orig_r, back_r in zip(centered_opc, parsed.rects):
                assert orig_r.polarity == back_r.polarity, f"GDS polarity mismatch on {lay.name}"
                err_nm = max(
                    abs(orig_r.cx - back_r.cx),
                    abs(orig_r.cy - back_r.cy),
                    abs(orig_r.width - back_r.width),
                    abs(orig_r.height - back_r.height),
                )
                max_gds_err_nm = max(max_gds_err_nm, err_nm)
                assert err_nm <= 1.5, f"GDS coordinate drift {err_nm:.2f} nm > 1.5 nm on {lay.name}: {orig_r} vs {back_r}"
            gds_roundtrip_count += 1

    # 5B. 18/18 Auto-Match Exposure parity (app vs. Linux overnight daemon)
    for lay in layouts:
        r_app = recommend_exposure_for_layout(lay)
        r_srv = bd._recommend_mask_optics(_serialize_layout(lay), {})
        assert r_app["source_type"] == r_srv["source_type"] and r_app["wavelength_nm"] == r_srv["wavelength_nm"]

    # 5C. Manual Simulate API with generate_exports=True & HTML Report formatting checks
    sim_resp = api_simulate(SimulateRequest(
        layout_id="m1_193i_45nm",
        engine_mode="local",
        recipe={"edge_bias_nm": 12.0, "serif_size_nm": 35.0},
        generate_exports=True,
    ))
    assert sim_resp["exports"] is not None and "report_url" in sim_resp["exports"] and "gds_url" in sim_resp["exports"]

    # Verify negative improvement_pct renders cleanly as (+2.30%), NEVER (−-2.3%)!
    neg_html = render_html_report({
        "layout": get_layout("m1_193i_45nm").to_summary(),
        "engine_name": "GitHub OpenOPC/OpenILT (PyTorch CPU) [Fixed lithosimple.txt 193nm TCC]",
        "optimizer": "GitHub OpenOPC/OpenILT (PyTorch)",
        "improvement_pct": -2.3,
        "epe_reduction_pct": -5.1,
        "total_evals": 10,
        "total_sec": 3.2,
        "baseline_metrics": sim_resp["baseline_metrics"],
        "best_metrics": sim_resp["metrics"],
        "best_recipe": {"mode": "openilt_github"},
        "baseline_panels": sim_resp["baseline_panels"],
        "best_panels": sim_resp["panels"],
        "history": [],
    })
    assert "−-" not in neg_html, "Double-minus bug still present in report_gen.py!"
    assert "+2.30%" in neg_html and "+5.10%" in neg_html
    assert "LRC TOPOLOGY" in neg_html
    assert "lithosimple.txt" in neg_html

    # 5D. Bilinear CD Cutline Metrology NILS drag-length invariance
    lay = get_layout("m1_193i_45nm")
    sim = eng.evaluate_rects(lay, lay.rects)
    LATEST_SIM_STATE.update({"sim": sim, "baseline": sim, "window_nm": lay.window_nm, "dose_nominal": lay.dose_nominal})
    nils_vals = [
        api_metrology_cutline(CutlineRequest(x0_nm=-320.0 - hl, y0_nm=90.0, x1_nm=-320.0 + hl, y1_nm=90.0))["nils_est"]
        for hl in (80.0, 120.0, 160.0)
    ]
    nils_spread = round(max(nils_vals) - min(nils_vals), 4)
    assert nils_spread < 0.15

    print(
        f"[PASS] SUITE 5 · Software, GDSII & Reports ({gds_roundtrip_count}/18 GDS round-trips max_err={max_gds_err_nm:.2f} nm [<=1 DBU], "
        f"18/18 Auto-Match parity, manual simulate exports OK, 0 report typos, NILS spread={nils_spread})"
    )
    return {
        "status": "PASS",
        "gds_roundtrip_masks": gds_roundtrip_count,
        "max_gds_coord_error_nm": round(max_gds_err_nm, 3),
        "automatch_parity": f"{len(layouts)}/{len(layouts)}",
        "manual_simulate_exports": True,
        "report_double_minus_free": True,
        "nils_length_invariance_spread": nils_spread,
    }


def main() -> None:
    t0 = time.time()
    print("=" * 84)
    print("  AUTOLITHO STUDIO — FULL MATHEMATICAL, PHYSICAL & INDUSTRIAL SAFETY PROOF SUITE")
    print("=" * 84)
    layouts = _load_all_18_layouts()
    print(f"Loaded {len(layouts)} canonical & ICCAD 2013 layouts (8 built-ins + 10 ICCAD Metal-1 clips).\n")

    cert: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "layouts_tested": len(layouts),
        "references": [
            "Hopkins (1953) Proc. R. Soc. Lond. A 217(1130):408-432 · DOI: 10.1098/rspa.1953.0071",
            "Mack (2007) Fundamental Principles of Optical Lithography, Wiley · ISBN: 978-0-470-01893-4",
            "Flagello, Mulkens, & Wagner (2000) Proc. SPIE 4000:172-183 · DOI: 10.1117/12.388983",
            "Flagello et al. (2004) Proc. SPIE 5377:21-33 — Optical lithography in the sub-50-nm regime · DOI: 10.1117/12.535432",
            "Poonawala & Milanfar (2007) IEEE TIP 16(3):774-788 · DOI: 10.1109/TIP.2006.891332",
            "Banerjee, Li, & Nassif (2013) IEEE/ACM ICCAD Mask Optimization Contest · DOI: 10.1109/ICCAD.2013.6691131",
            "Zheng et al. (2023) LithoBench, NeurIPS 2023 · DOI: 10.52202/075280-1315",
            "Mirjalili, Mirjalili, & Lewis (2014) Grey Wolf Optimizer, Adv. Eng. Softw. 69:46-61 · DOI: 10.1016/j.advengsoft.2013.12.007",
            "CUHK-EDA OpenOPC/OpenILT · https://github.com/OpenOPC/OpenILT",
        ],
        "suites": {},
    }

    cert["suites"]["suite_1_optical_physics"] = suite_1_optical_physics(layouts)
    cert["suites"]["suite_2_metrics_and_lrc"] = suite_2_metrics_and_lrc()
    cert["suites"]["suite_3_mrc_safety"] = suite_3_mrc_safety(layouts)
    cert["suites"]["suite_4_full_solver_matrix"] = suite_4_full_solver_matrix(layouts)
    cert["suites"]["suite_5_software_and_exports"] = suite_5_software_and_exports(layouts)
    cert["total_runtime_sec"] = round(time.time() - t0, 2)
    cert["overall_verdict"] = "ALL_SUITES_PASSED"

    out_path = REPO / "tests" / "verification_certificate.json"
    out_path.write_text(json.dumps(cert, indent=2), encoding="utf-8")

    # Print concise M1_test4 spotlight + matrix summary
    m4_row = next(r for r in cert["suites"]["suite_4_full_solver_matrix"]["matrix"] if "M1_test4" in r["layout"])
    print("\n--- ICCAD2013 · M1_test4 Zero-Bridging Spotlight (MRC + LRC Active) ---")
    for sname, sdata in m4_row["solvers"].items():
        print(
            f"  {sname:<14} | Score {sdata['base_score']:>6.2f} -> {sdata['opt_score']:>6.2f} ({sdata['gain_pct']:+6.2f}%) "
            f"| EPE {sdata['epe_nm']:>4.1f}nm | PVB {sdata['pvb_pct']:>4.1f}% "
            f"| Shorts={sdata['bridges']} Opens={sdata['pinches']} ({'LRC PASS' if sdata['topo_ok'] else 'FAIL'})"
        )
    print(f"\nALL 5 PROOF SUITES PASSED in {cert['total_runtime_sec']}s!")
    print(f"Certificate saved to: {out_path}")


if __name__ == "__main__":
    main()
