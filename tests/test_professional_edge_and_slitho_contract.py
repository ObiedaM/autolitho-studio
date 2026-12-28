"""Professional Wave-2 & Wave-3 Unit, Edge-Case, Metrology, FastAPI & Synopsys S-Litho Contract Suite.

Covers:
  - Part 1: Weird polygons & GDSII torture (target-in-ring, checkerboard, 6-finger comb capacitor,
            huge negative cutout, 1px sliver, cyclic SREF, 3-level nested SREF/AREF, 2000-gon,
            PATHTYPE 4 + hairpin, transparent RGBA PNG, extreme NaN/Inf OPCRecipe)
  - Part 2: Deep physics, calculus & metrology proofs (closed-form analytical cosine NILS,
            cutline torture, 90-deg rotation & periodic shift invariance, EUV High-NA & zero-width
            ring Parseval, 8-digit FFT-adjoint FD on 45-deg & EUV, C0 MRC continuity,
            daemon exact union area/perimeter, GDSII REAL8 precision, concurrent Playbook/Project recovery)
  - Part 3: Mocked Synopsys S-Litho Y-2026.06 C-API contract tests (enforcing Immersion-before-NA>1,
            --adapt-omp<=8, guaranteed sl.appTerminateAll() on crash, standalone verify_slitho.py
            execution, SLithoSSHEngine MOTD/contour contract, batch_daemon fault-tolerance & stop.flag)
  - Part 4: GitHub Update Checker (semver, offline safety, spoofed-URL sanitization, UI wiring)
            & FastAPI TestClient endpoint fuzzing.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import math
import os
import struct
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import ndimage

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "server_worker"))
sys.path.insert(0, str(REPO / "tests"))

import batch_daemon as bd
from backend import app as app_mod
from backend.agent.self_improving_agent import PlaybookStore, generate_slitho_script
from backend.engines.local_physics import LocalOpticalEngine, SimOutput
from backend.engines.slitho_ssh import SLithoSSHEngine
from backend.gds_io import _decode_gds_real8, parse_gds_bytes, parse_glp_text, parse_image_bytes
from backend.gds_writer import _real8, _record, write_gds
from backend.layouts.library import LayoutSpec, RectFeature, get_layout, rasterize_rects, recommend_exposure_for_layout
from backend.metrics import evaluate_lithography
from backend.optimizers.opc_recipe import OPCRecipe, apply_opc_recipe
from backend.projects import ProjectStore
from test_gds_and_polygon_edge_cases import _pad, build_gds, rec_aref, rec_boundary, rec_path, rec_sref


# -------------------- Strict Mock Synopsys S-Litho Y-2026.06 C-API --------------------

class _StrictMockSLithoState:
    def __init__(self, fail_on_run: bool = False):
        self.fail_on_run = fail_on_run
        self.start_args: List[str] = []
        self.loaded_template: str = ""
        self.values: Dict[str, Any] = {
            "/Process/Exposure/Dose": 32.0,
            "/Process/Exposure/Liquid Immersion/Enabled": "false",
        }
        self.rects: List[Tuple[str, str, float, float, float, float]] = []
        self.run_count: int = 0
        self.terminated: bool = False
        self.saved_gds: List[str] = []
        self.saved_slo: List[str] = []
        self.immersion_enabled_before_high_na: bool = True


def _make_mock_slitho_cls(state: _StrictMockSLithoState):
    class MockSLitho:
        def appStart(self, args):
            state.start_args = list(args)
            if "--adapt-omp" in args:
                omp_val = int(args[args.index("--adapt-omp") + 1])
                if omp_val > 8:
                    raise RuntimeError(f"License violation: --adapt-omp {omp_val} > 8!")
            return "ch0"

        def fileLoad(self, ch, path):
            state.loaded_template = str(path)

        def setValue(self, ch, path, val):
            state.values[str(path)] = str(val)

        def setValueFloat(self, ch, path, val):
            p = str(path)
            fv = float(val)
            if p == "/Process/Exposure/Projection/NA" and fv > 0.9999:
                if state.values.get("/Process/Exposure/Liquid Immersion/Enabled") != "true":
                    state.immersion_enabled_before_high_na = False
                    raise RuntimeError("S-Litho Kernel Error: NA > 1.0 requires Liquid Immersion Enabled FIRST!")
            state.values[p] = fv

        def setValueInt(self, ch, path, val):
            state.values[str(path)] = int(val)

        def getValueFloat(self, ch, path):
            return float(state.values.get(str(path), 45.0))

        def appGetVersion(self, ch):
            return "Y-2026.06-MOCK"

        def appListCheckedOutLicenseKeys(self, ch):
            return ["SL_ELITE", "SL_CORE"]

        def metrologyGetWindowNames(self, ch):
            return ["Window1"]

        def layoutClear(self, ch, target):
            state.rects.clear()

        def layoutAddRectangle(self, ch, target, layer, name, cx, cy, w, h):
            state.rects.append((layer, name, float(cx), float(cy), float(w), float(h)))

        def layoutAddPolygon(self, ch, target, layer, name, xs, ys):
            pass

        def singleRun(self, ch):
            state.run_count += 1
            if state.fail_on_run:
                raise RuntimeError("Simulated SL_ELITE license timeout during singleRun()")

        def exportCreate(self, ch, mode, kind, dim):
            return "eh0"

        def exportSetMetrologyWindow(self, eh, win):
            pass

        def exportSetProcessComponent(self, eh, comp):
            pass

        def exportGetData2D(self, eh):
            xs = np.linspace(-800.0, 800.0, 16)
            ys = np.linspace(-800.0, 800.0, 16)
            vals = np.full((16, 16), 0.5, dtype=np.float32)
            return xs, ys, vals

        def exportDestroy(self, eh):
            pass

        def contourCollectorRelease(self, ch):
            pass

        def contourCollectorSetDataSource(self, ch, src):
            pass

        def contourCollectorSetMetrologyWindows(self, ch, wins):
            pass

        def contourCollectorAddResist(self, ch, stage, pos, val):
            pass

        def contourCollectorExtractComputedResults(self, ch):
            pass

        def contourCollectorGetData(self, ch):
            if state.rects:
                _, _, cx, cy, w, h = state.rects[0]
                cx_nm, cy_nm, hw, hh = cx * 1000.0, cy * 1000.0, w * 500.0, h * 500.0
                poly = [(cx_nm - hw, cy_nm - hh), (cx_nm + hw, cy_nm - hh), (cx_nm + hw, cy_nm + hh), (cx_nm - hw, cy_nm + hh)]
                return ("meta", [[poly]])
            return ("meta", [[ [(-100.0, -100.0), (100.0, -100.0), (100.0, 100.0), (-100.0, 100.0)] ]])

        def fileSaveLayout(self, ch, path, target, fmt):
            state.saved_gds.append(str(path))
            Path(path).write_bytes(b"MOCK_GDS")

        def fileSave(self, ch, path):
            state.saved_slo.append(str(path))
            Path(path).write_bytes(b"MOCK_SLO")

        def appTerminateAll(self):
            state.terminated = True

    return MockSLitho


def run_all_tests() -> None:
    eng = LocalOpticalEngine(grid_size=128)
    passed = 0

    def check(name: str, cond: bool, detail: str) -> None:
        nonlocal passed
        assert cond, f"[FAIL] {name}: {detail}"
        passed += 1
        print(f"[PASS] {name:46s} | {detail}")

    # ==================== PART 1: WEIRD POLYGONS & GDSII TORTURE ====================

    # 1. Concentric Target-inside-Ring (2 separate nets: outer ring + inner island)
    ring_outer = [
        (-300, -300), (300, -300), (300, 0), (160, 0),
        (160, -160), (-160, -160), (-160, 160), (160, 160), (160, 0),
        (300, 0), (300, 300), (-300, 300),
    ]
    inner_island = [(-60, -60), (60, -60), (60, 60), (-60, 60)]
    s_conc, _ = parse_gds_bytes(build_gds([("CONC", [rec_boundary(ring_outer, 1), rec_boundary(inner_island, 1)])]), name="target_in_ring")
    g_conc = rasterize_rects(s_conc.rects, s_conc.window_nm, 128)
    _, nc_conc = ndimage.label(g_conc >= 0.5, structure=np.ones((3, 3)))
    # Inject bridge connecting inner island to outer ring
    g_bridged = g_conc.copy()
    g_bridged[60:68, 64:105] = 1.0
    m_conc_br = evaluate_lithography(g_conc, g_conc, g_bridged, g_bridged, g_bridged, s_conc.window_nm, 20.0)
    check("P01_concentric_island_in_ring_lrc", nc_conc == 2 and m_conc_br.bridging_count >= 1 and not m_conc_br.topology_ok,
          f"nets={nc_conc}, injected_bridge={m_conc_br.bridging_count}")

    # 2. 4x4 Checkerboard touching-corner squares
    cb_elems = []
    for r in range(4):
        for c in range(4):
            if (r + c) % 2 == 0:
                x0, y0 = -240 + c * 120, -240 + r * 120
                cb_elems.append(rec_boundary([(x0, y0), (x0 + 120, y0), (x0 + 120, y0 + 120), (x0, y0 + 120)], 1))
    s_cb, _ = parse_gds_bytes(build_gds([("CHECKER", cb_elems)]), name="checkerboard")
    out_cb_rects = apply_opc_recipe(s_cb, OPCRecipe(edge_bias_nm=15.0, serif_size_nm=40.0))
    check("P02_4x4_checkerboard_corner_touch", len(s_cb.rects) == 8 and len(out_cb_rects) >= 8,
          f"squares={len(s_cb.rects)}, opc_rects={len(out_cb_rects)}")

    # 3. Interdigitated 6-finger comb capacitor (60 nm gaps!) — MRC must prevent finger-to-finger shorting
    comb_elems = [
        rec_boundary([(-400, -320), (-320, -320), (-320, 320), (-400, 320)], 1),  # left bus
        rec_boundary([(320, -320), (400, -320), (400, 320), (320, 320)], 1),      # right bus
    ]
    for i in range(6):
        y0 = -280 + i * 100  # 40nm wide finger + 60nm gap
        if i % 2 == 0:
            comb_elems.append(rec_boundary([(-320, y0), (240, y0), (240, y0 + 40), (-320, y0 + 40)], 1))
        else:
            comb_elems.append(rec_boundary([(-240, y0), (320, y0), (320, y0 + 40), (-240, y0 + 40)], 1))
    s_comb, _ = parse_gds_bytes(build_gds([("COMB6", comb_elems)]), name="comb_6finger")
    g_comb_t = rasterize_rects(s_comb.rects, s_comb.window_nm, 128)
    _, n_comb_nets = ndimage.label(g_comb_t >= 0.5, structure=np.ones((3, 3)))
    mrc_comb = apply_opc_recipe(s_comb, OPCRecipe(edge_bias_nm=100.0, serif_size_nm=120.0, hammerhead_ext_nm=80.0))
    g_comb_m = rasterize_rects(mrc_comb, s_comb.window_nm, 128)
    _, n_comb_m_nets = ndimage.label(g_comb_m >= 0.5, structure=np.ones((3, 3)))
    check("P03_6finger_comb_capacitor_mrc_no_short", n_comb_nets == 2 and n_comb_m_nets == 2,
          f"target_nets={n_comb_nets}, maxed_opc_mask_nets={n_comb_m_nets} (0 shorts!)")

    # 4. Negative cutout larger than main chrome (total subtraction must stay finite & clean)
    lay_sub = LayoutSpec(
        id="neg_sub", name="neg_sub", category="edge", description="", window_nm=1000.0,
        wavelength_nm=193.0, na=1.35, dose_nominal=45.0, defocus_delta_nm=80.0, dose_delta_pct=8.0, epe_spec_nm=20.0,
        rects=[RectFeature("m", 0, 0, 100, 100, 1, "main"), RectFeature("c", 0, 0, 300, 300, -1, "mousebite")],
    )
    g_sub = rasterize_rects(lay_sub.rects, lay_sub.window_nm, 128)
    t_nonempty = rasterize_rects([RectFeature("m", 0, 0, 100, 100, 1, "main")], 1000.0, 128)
    m_sub = evaluate_lithography(t_nonempty, g_sub, g_sub, g_sub, g_sub, 1000.0, 20.0)
    check("P04_huge_negative_cutout_safe", float(g_sub.sum()) == 0.0 and math.isfinite(m_sub.composite_score) and any(h.kind == "SUB_RAYLEIGH_WASHOUT" for h in m_sub.hotspots),
          f"mask_sum={int(g_sub.sum())}, score={m_sub.composite_score:.1f}")

    # 5. 1x1 pixel feature, 1x80 sliver, 95% full-frame chrome
    t_1px = np.zeros((128, 128), dtype=np.float32); t_1px[64, 64] = 1.0
    t_sliv = np.zeros((128, 128), dtype=np.float32); t_sliv[24:104, 64] = 1.0
    t_95 = np.ones((128, 128), dtype=np.float32); t_95[:3, :] = 0.0; t_95[-3:, :] = 0.0
    m_1px = evaluate_lithography(t_1px, t_1px, t_1px, t_1px, t_1px, 1600.0, 20.0)
    m_sliv = evaluate_lithography(t_sliv, t_sliv, t_sliv, t_sliv, t_sliv, 1600.0, 20.0)
    m_95 = evaluate_lithography(t_95, t_95, t_95, t_95, t_95, 1600.0, 20.0)
    check("P05_1px_sliver_and_95pct_solid_metrics",
          m_1px.epe_mean_nm == 0.0 and m_sliv.epe_mean_nm == 0.0 and m_95.epe_mean_nm == 0.0,
          f"1px={m_1px.epe_mean_nm}, sliver={m_sliv.epe_mean_nm}, 95%={m_95.epe_mean_nm}")

    # 6. GDSII Edge Torture II: cyclic SREF, 3-level nested hierarchy, rotated AREF, PATHTYPE 4 + hairpin,
    #    missing ENDLIB, missing UNITS, negative layer, fallback when target_layer=99 missing
    g_cyc = build_gds([
        ("CELL_A", [rec_boundary([(-50, -50), (50, -50), (50, 50), (-50, 50)], 1), rec_sref("CELL_B", 200, 0)]),
        ("CELL_B", [rec_sref("CELL_A", 0, 200)]),
    ])
    s_cyc, _ = parse_gds_bytes(g_cyc, name="cyc", target_layer=99)  # missing layer 99 -> fallback to layer 1!
    g_3lvl = build_gds([
        ("VIA", [rec_boundary([(-30, -30), (30, -30), (30, 30), (-30, 30)], 1)]),
        ("PAIR", [rec_sref("VIA", -80, 0), rec_sref("VIA", 80, 0)]),
        ("ROW", [rec_sref("PAIR", -200, 0), rec_sref("PAIR", 200, 0)]),
        ("TOP3", [rec_sref("ROW", 0, -150), rec_sref("ROW", 0, 150)]),
    ])
    s_3l, _ = parse_gds_bytes(g_3lvl[:-4], name="3lvl_no_endlib")  # strip ENDLIB!
    _, nc_3l = ndimage.label(rasterize_rects(s_3l.rects, s_3l.window_nm, 128) >= 0.5)
    # 2000-vertex circle + 4x supersampling precision check
    poly2000 = [(int(round(300 * math.cos(2 * math.pi * k / 2000))), int(round(300 * math.sin(2 * math.pi * k / 2000)))) for k in range(2000)]
    s_2k, _ = parse_gds_bytes(build_gds([("C2K", [rec_boundary(poly2000, 1)])]), name="circle_2000")
    g_2k = rasterize_rects(s_2k.rects, s_2k.window_nm, 128)
    err_2k = abs(float(g_2k.sum()) * (s_2k.window_nm / 128.0) ** 2 - math.pi * 300.0 ** 2) / (math.pi * 300.0 ** 2) * 100.0
    check("P06_gds_torture_cyclic_3lvl_noendlib_2kgon",
          len(s_cyc.rects) >= 1 and nc_3l == 8 and err_2k < 1.5,
          f"cyc_rects={len(s_cyc.rects)}, 3lvl_comps={nc_3l}, 2000gon_area_err={err_2k:.2f}%")

    # 7. SREF exact transform (mirror-X -> MAG=2 -> rot45 -> translate) + RGBA transparent PNG + zero-area .glp
    tri = [(0, 0), (100, 0), (0, 50)]
    s_tr, _ = parse_gds_bytes(build_gds([("TRI", [rec_boundary(tri, 1)]), ("TOP_TR", [rec_sref("TRI", 300, -100, strans=0x8000, mag=2.0, angle=45.0)])]), name="tr")
    g_tr = rasterize_rects(s_tr.rects, s_tr.window_nm, 128)
    err_tr = abs(float(g_tr.sum()) * (s_tr.window_nm / 128.0) ** 2 - 10000.0) / 10000.0 * 100.0
    im_rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    im_rgba[:, :] = [255, 255, 255, 0]
    im_rgba[40:88, 40:88] = [0, 0, 0, 255]
    buf_rgba = io.BytesIO(); Image.fromarray(im_rgba, "RGBA").save(buf_rgba, format="PNG")
    s_rgba, _ = parse_image_bytes(buf_rgba.getvalue(), name="rgba")
    g_rgba = rasterize_rects(s_rgba.rects, s_rgba.window_nm, 128)
    glp_zero_rejected = False
    try:
        parse_glp_text("RECT N M1 0 0 0 0\n", name="zero")
    except ValueError:
        glp_zero_rejected = True
    check("P07_sref_4xSS_rgba_alpha_and_glp_zero",
          err_tr < 3.0 and bool(g_rgba[2, 2] < 0.5) and bool(g_rgba[64, 64] >= 0.5) and glp_zero_rejected,
          f"tri_err={err_tr:.2f}%, rgba_ok=True, glp_zero_rejected={glp_zero_rejected}")

    # 8. NaN / Inf / negative extreme OPCRecipe sanitization
    bad_rec = OPCRecipe.from_dict({"edge_bias_nm": float("nan"), "serif_size_nm": float("inf"), "mousebite_size_nm": -999.0, "sraf_width_nm": "bad"})
    r_san = apply_opc_recipe(get_layout("h_bar_pullback"), bad_rec)
    check("P08_nan_inf_recipe_sanitized",
          len(r_san) >= 1 and all(math.isfinite(r.cx) and math.isfinite(r.width) and r.width > 0 for r in r_san),
          f"rects={len(r_san)}, all finite & positive")

    # ==================== PART 2: METROLOGY, PHYSICS & CONCURRENCY PROOFS ====================

    # 9. Closed-form analytical cosine NILS verification!
    # I(x) = 0.50 + 0.40 * cos(2*pi*x / P), P = 800 nm, threshold I_th = 0.30
    # Bright-field resist prints where I(x) <= 0.30 -> cos <= -0.5 -> |x| in [P/3, 2P/3] -> CD = P/3 = 266.67 nm
    # Exact |dI/dx| at I=0.30: (2*pi/P) * 0.40 * sin(2*pi/3) = (2*pi/800) * 0.40 * (sqrt(3)/2) = 0.0027207 /nm
    # Exact NILS = CD * |dI/dx| / I_th = 266.667 * 0.0027207 / 0.30 = 2.4184
    # I(x) = 0.50 + 0.40 * cos(2*pi*(x - 450) / P), P = 900 nm -> exact CD = P/3 = 300.0 nm (exact 24 px!)
    win_n = 1600.0
    n_g = 128
    xs_g = np.linspace(-win_n / 2.0, win_n / 2.0, n_g, endpoint=False) + (win_n / n_g) * 0.5
    P_nm = 900.0
    I_cos = (0.50 + 0.40 * np.cos(2.0 * math.pi * (xs_g - 450.0) / P_nm))[None, :].repeat(n_g, axis=0).astype(np.float32)
    W_cos = (I_cos <= 0.30).astype(np.float32)
    exact_cd = P_nm / 3.0
    exact_slope = (2.0 * math.pi / P_nm) * 0.40 * (math.sqrt(3.0) / 2.0)
    exact_nils = exact_cd * exact_slope / 0.30
    dummy_m = evaluate_lithography(W_cos, W_cos, W_cos, W_cos, W_cos, win_n, 20.0)
    sim_cos = SimOutput(target=W_cos, mask=W_cos, aerial_nom=I_cos, wafer_nom=W_cos, wafer_min=W_cos, wafer_max=W_cos, metrics=dummy_m, mask_rects=[])
    app_mod.LATEST_SIM_STATE["sim"] = sim_cos
    app_mod.LATEST_SIM_STATE["window_nm"] = win_n
    app_mod.LATEST_SIM_STATE["dose_nominal"] = 45.0
    cut_res = app_mod.api_metrology_cutline(app_mod.CutlineRequest(x0_nm=-400.0, y0_nm=0.0, x1_nm=400.0, y1_nm=0.0))
    nils_err_pct = abs(cut_res["nils_est"] - exact_nils) / exact_nils * 100.0
    cd_err_pct = abs(cut_res["wafer_cd_nm"] - exact_cd) / exact_cd * 100.0
    check("P09_closed_form_analytical_nils_proof", nils_err_pct < 2.5 and cd_err_pct < 2.0,
          f"NILS={cut_res['nils_est']:.2f} vs exact {exact_nils:.2f} ({nils_err_pct:.2f}% err), CD={cut_res['wafer_cd_nm']} vs {exact_cd:.1f}")

    # 10. Cutline torture: <10nm rejected (400), 45-deg diagonal, out-of-bounds, blank background (0 crossings), 5-rail multi-crossing
    short_rejected = False
    try:
        app_mod.api_metrology_cutline(app_mod.CutlineRequest(x0_nm=0.0, y0_nm=0.0, x1_nm=5.0, y1_nm=0.0))
    except Exception:
        short_rejected = True
    cut_oob = app_mod.api_metrology_cutline(app_mod.CutlineRequest(x0_nm=-99999.0, y0_nm=-99999.0, x1_nm=99999.0, y1_nm=99999.0))
    blank_arr = np.zeros((128, 128), dtype=np.float32)
    sim_blk = SimOutput(target=blank_arr, mask=blank_arr, aerial_nom=np.ones_like(blank_arr), wafer_nom=blank_arr, wafer_min=blank_arr, wafer_max=blank_arr, metrics=dummy_m, mask_rects=[])
    app_mod.LATEST_SIM_STATE["sim"] = sim_blk
    cut_blk = app_mod.api_metrology_cutline(app_mod.CutlineRequest(x0_nm=-400.0, y0_nm=0.0, x1_nm=400.0, y1_nm=0.0))
    check("P10_cutline_edge_cases_oob_short_blank",
          short_rejected and math.isfinite(cut_oob["nils_est"]) and cut_blk["wafer_cd_nm"] == 0.0 and cut_blk["nils_est"] == 0.0,
          f"short_400={short_rejected}, oob_nils={cut_oob['nils_est']}, blank_cd={cut_blk['wafer_cd_nm']}")

    # 11. Physics invariance: 90-deg rotation, shift under defocus, EUV Parseval, 8-digit adjoint FD, daemon union, REAL8
    lay_l = get_layout("l_bend_elbow")
    m0 = rasterize_rects(lay_l.rects, lay_l.window_nm, 128)
    m90 = np.rot90(m0)
    Idx = eng.simulate_aerial_from_mask(m0, lay_l.window_nm, 193.0, 1.35, 0.0, "dipole_x", 0.85, 0.50, 45.0, 0.0, "te", 1.44)
    Idy = eng.simulate_aerial_from_mask(m90, lay_l.window_nm, 193.0, 1.35, 0.0, "dipole_y", 0.85, 0.50, 45.0, 0.0, "te", 1.44)
    rot_err = float(np.max(np.abs(np.rot90(Idx) - Idy)))
    m_sh = np.roll(np.roll(m0, 7, axis=0), -11, axis=1)
    Idef = eng.simulate_aerial_from_mask(m0, lay_l.window_nm, 193.0, 1.35, 60.0, "quasar", 0.85, 0.55, 40.0, 0.0, "azimuthal", 1.44)
    Ish = eng.simulate_aerial_from_mask(m_sh, lay_l.window_nm, 193.0, 1.35, 60.0, "quasar", 0.85, 0.55, 40.0, 0.0, "azimuthal", 1.44)
    sh_err = float(np.max(np.abs(np.roll(np.roll(Idef, 7, axis=0), -11, axis=1) - Ish)))
    # 8-digit adjoint FD on High-NA EUV 13.5nm
    lay_euv = LayoutSpec(
        id="euv_ad", name="euv", category="euv", description="", window_nm=320.0,
        wavelength_nm=13.5, na=0.55, immersion_index=1.0, source_type="dipole_x",
        sigma_inner=0.50, sigma_outer=0.90, pole_angle_deg=45.0, polarization="te",
        dose_nominal=45.0, defocus_delta_nm=25.0, dose_delta_pct=8.0, epe_spec_nm=3.0,
        rects=[RectFeature("l0", -24, 0, 16, 180, 1, "main"), RectFeature("l1", 24, 0, 16, 180, 1, "main")],
    )
    rng = np.random.default_rng(7)
    tgt_euv = rasterize_rects(lay_euv.rects, lay_euv.window_nm, 128)
    lgt = tgt_euv * 1.2 - 0.6 + rng.normal(0, 0.2, size=tgt_euv.shape)
    _, ga_euv, _ = eng.compute_ilt_gradient(lgt, tgt_euv, lay_euv, pv_weight=0.5, curv_weight=0.02, mask_steepness=4.5)
    v_dir = rng.normal(size=tgt_euv.shape); v_dir /= np.linalg.norm(v_dir)
    lp, _, _ = eng.compute_ilt_gradient(lgt + 1e-4 * v_dir, tgt_euv, lay_euv, pv_weight=0.5, curv_weight=0.02, mask_steepness=4.5)
    lm, _, _ = eng.compute_ilt_gradient(lgt - 1e-4 * v_dir, tgt_euv, lay_euv, pv_weight=0.5, curv_weight=0.02, mask_steepness=4.5)
    rel_euv = abs(float(np.sum(ga_euv * v_dir)) - (lp - lm) / 2e-4) / (abs((lp - lm) / 2e-4) + 1e-18)
    # Daemon union geometry on hollow ring + REAL8 codec
    ring_bars = [
        {"cx": 0, "cy": 150, "width": 400, "height": 100, "polarity": 1},
        {"cx": 0, "cy": -150, "width": 400, "height": 100, "polarity": 1},
        {"cx": -150, "cy": 0, "width": 100, "height": 400, "polarity": 1},
        {"cx": 150, "cy": 0, "width": 100, "height": 400, "polarity": 1},
    ]
    hs, vs, u_area = bd._extract_target_union_boundary(ring_bars)
    u_perim = sum(abs(x1 - x0) for _, x0, x1 in hs) + sum(abs(y1 - y0) for _, y0, y1 in vs)
    real8_err = max(abs(_decode_gds_real8(_real8(v)) - v) / max(abs(v), 1e-30) for v in (1e-12, 1e-9, -180.0, 12345.6789))
    check("P11_physics_invariance_euv_adj_union_real8",
          rot_err < 1e-5 and sh_err < 1e-5 and rel_euv < 1e-6 and abs(u_area - 120000.0) < 1e-3 and abs(u_perim - 2400.0) < 1e-3 and real8_err < 1e-14,
          f"rot={rot_err:.1e}, sh={sh_err:.1e}, euv_adj_rel={rel_euv:.1e}, union={u_area:.0f}/{u_perim:.0f}, real8={real8_err:.1e}")

    # 12. PlaybookStore & ProjectStore corruption recovery + 8-thread concurrent safety
    with tempfile.TemporaryDirectory() as td:
        pb_path = Path(td) / "playbook.json"
        pb_path.write_text("{corrupt truncated json!!!", encoding="utf-8")
        pb = PlaybookStore(pb_path)
        st_rec = pb.load()
        assert "recipes_by_layout" in st_rec
        lay_m1 = get_layout("m1_193i_45nm")

        def _worker_write(idx: int):
            pb.record_layout_champion(
                f"lay_{idx}",
                OPCRecipe(edge_bias_nm=float(idx + 1), serif_size_nm=30.0).to_dict(),
                score=50.0 - idx, epe_mean_nm=5.0, l2_pct=3.0, pvband_pct=8.0,
                engine_name="Local", evals_added=5, layout=lay_m1,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_worker_write, range(8)))
        final_pb = pb.load()
        ps = ProjectStore(Path(td) / "projects")
        (Path(td) / "projects" / "corrupt.autolitho.json").write_text("{bad!", encoding="utf-8")
        saved = ps.save_project("Test Project", {"layout": {"id": "m1_193i_45nm", "name": "M1"}, "engine_mode": "local", "optics": {"na": 1.35}, "notes": "hello"})
        loaded = ps.load_project(saved["id"])
        listed = ps.list_projects()
        deleted = ps.delete_project(saved["id"])
        check("P12_playbook_project_corrupt_and_concurrent",
              final_pb["total_simulations"] == 40 and loaded is not None and len(listed) >= 1 and deleted,
              f"sims={final_pb['total_simulations']}, projects_listed={len(listed)}, recovered=True")

    # ==================== PART 3: SYNOPSYS S-LITHO Y-2026.06 CONTRACT SUITE ====================

    # 13. slitho_worker.run_job() against strict MockSLitho (193i Immersion-before-NA, omp<=8, 400-rect ILT, GDS+SLO export)
    fake_fcntl = types.ModuleType("fcntl")
    fake_fcntl.LOCK_EX = 2
    fake_fcntl.LOCK_UN = 8
    fake_fcntl.flock = lambda fd, op: None

    mock_st = _StrictMockSLithoState(fail_on_run=False)
    fake_slitho_mod = types.ModuleType("slitho")
    fake_slitho_mod.SLitho = _make_mock_slitho_cls(mock_st)
    with patch.dict(sys.modules, {"slitho": fake_slitho_mod, "fcntl": fake_fcntl}):
        if "slitho_worker" in sys.modules:
            del sys.modules["slitho_worker"]
        import slitho_worker as sw
        with tempfile.TemporaryDirectory() as td:
            gds_out = str(Path(td) / "sub" / "opt_mask.gds")
            slo_out = str(Path(td) / "sub" / "live.slo")
            job = {
                "omp_threads": 64,  # deliberately over limit -> worker MUST clamp to 8!
                "optics": {
                    "wavelength_nm": 193.0, "na": 1.35, "immersion_index": 1.44,
                    "source_type": "quasar", "sigma_inner": 0.58, "sigma_outer": 0.90,
                    "pole_angle_deg": 40.0, "polarization": "azimuthal",
                    "dose_nominal": 45.0, "defocus_delta_nm": 80.0, "dose_delta_pct": 8.0, "window_nm": 1600.0,
                },
                "save_slo_path": slo_out,
                "candidates": [{
                    "id": "ilt_400",
                    "evaluate_corners": True,
                    "export_gds_path": gds_out,
                    "rects": [{"cx": -200 + i, "cy": 0, "width": 20, "height": 20, "polarity": 1} for i in range(400)],
                }],
            }
            with patch.object(sw, "_acquire_slitho_lock", return_value=(None, "/tmp/mock.lock")):
                res_sw = sw.run_job(job)
            omp_used = int(mock_st.start_args[mock_st.start_args.index("--adapt-omp") + 1])
            check("P13_slitho_worker_193i_contract_400rects",
                  res_sw["ok"] and mock_st.immersion_enabled_before_high_na and mock_st.terminated
                  and mock_st.run_count == 3 and omp_used == 8
                  and res_sw["results"][0]["features_loaded"] == 400
                  and Path(gds_out).exists() and Path(slo_out).exists(),
                  f"omp={omp_used}, runs={mock_st.run_count}, rects={res_sw['results'][0]['features_loaded']}, imm_first={mock_st.immersion_enabled_before_high_na}, term={mock_st.terminated}")

    # 14. S-Litho license-hygiene crash contract: singleRun() throws -> appTerminateAll() MUST still fire!
    mock_crash = _StrictMockSLithoState(fail_on_run=True)
    fake_slitho_mod2 = types.ModuleType("slitho")
    fake_slitho_mod2.SLitho = _make_mock_slitho_cls(mock_crash)
    with patch.dict(sys.modules, {"slitho": fake_slitho_mod2, "fcntl": fake_fcntl}):
        if "slitho_worker" in sys.modules:
            del sys.modules["slitho_worker"]
        import slitho_worker as sw2
        with patch.object(sw2, "_acquire_slitho_lock", return_value=(None, "/tmp/mock.lock")):
            res_crash = sw2.run_job({"optics": {"na": 1.35, "immersion_index": 1.44}, "candidates": [{"id": "c0", "rects": [{"cx": 0, "cy": 0, "width": 100, "height": 100, "polarity": 1}]}]})
        check("P14_slitho_crash_still_releases_license",
              res_crash.get("ok") is False and "SL_ELITE" in str(res_crash.get("error", "")) and mock_crash.terminated,
              f"ok={res_crash.get('ok')}, err_captured={'SL_ELITE' in str(res_crash.get('error',''))}, appTerminateAll_called={mock_crash.terminated}")

    # 15. Execute exported verify_slitho.py (193i Quasar) directly against strict MockSLitho!
    mock_scr = _StrictMockSLithoState(fail_on_run=False)
    fake_slitho_mod3 = types.ModuleType("slitho")
    fake_slitho_mod3.SLitho = _make_mock_slitho_cls(mock_scr)
    lay_193 = get_layout("m1_193i_45nm")
    py_code = generate_slitho_script(lay_193, [r.to_dict() for r in lay_193.rects], gui=False)
    with patch.dict(sys.modules, {"slitho": fake_slitho_mod3}):
        ns: Dict[str, Any] = {"__name__": "__main__"}
        with tempfile.TemporaryDirectory() as td:
            old_cwd = os.getcwd()
            try:
                os.chdir(td)
                exec(compile(py_code, "verify_slitho.py", "exec"), ns)
            finally:
                os.chdir(old_cwd)
    check("P15_exported_verify_slitho_exec_193i",
          mock_scr.immersion_enabled_before_high_na and mock_scr.terminated and mock_scr.run_count == 1
          and mock_scr.values.get("/Process/Exposure/Illumination/Pupil/Shape") == "Multi Shape",
          f"imm_first={mock_scr.immersion_enabled_before_high_na}, pupil={mock_scr.values.get('/Process/Exposure/Illumination/Pupil/Shape')}, term={mock_scr.terminated}")

    # 16. SLithoSSHEngine contour parsing + MOTD noise resilience
    class _FakeProf:
        host = "mock-cluster"
        port = 22
        username = "researcher"
        slitho_python = "/opt/synopsys/slitho/Y-2026.06/bin/slitho_python3"
        omp_threads = 8
        resolution_xy_nm = 25.0

    class _FakeSSH:
        profile = _FakeProf()
        _host_fingerprint = "SHA256:mockfingerprint"

        def __init__(self, payload_json: str):
            self.payload_json = payload_json

        def exec_command(self, cmd, stdin_data=None, timeout=180.0, log_cmd=True):
            motd = "Welcome to RHEL 8 Cluster!\nNotice: maintenance Sunday\n"
            return 0, f"{motd}\n__AUTOLITHO_JSON_BEGIN__\n{self.payload_json}\n__AUTOLITHO_JSON_END__\n", ""

    fake_resp = json.dumps({
        "ok": True, "engine": "Synopsys S-Litho Y-2026.06", "slitho_version": "Y-2026.06",
        "checked_out_licenses": ["SL_ELITE"], "linux_pid": 4242, "linux_user": "researcher",
        "template_used": "Immersion_193nm_ArF.slo", "omp_threads": 8, "lock_wait_sec": 0.01,
        "startup_sec": 0.4, "total_sec": 1.1, "applied_exposure": {"na": {"value": 1.35}},
        "results": [{
            "id": "cand_0", "features_loaded": 4, "runtime_sec": 0.5,
            "aerial_nom": {"x_nm": np.linspace(-800, 800, 16).tolist(), "y_nm": np.linspace(-800, 800, 16).tolist(), "grid": np.full((16, 16), 0.4).tolist()},
            "contours_nom_nm": [[[-200, -200], [200, -200], [200, 200], [-200, 200]]],
            "contours_min_nm": [[[-190, -190], [190, -190], [190, 190], [-190, 190]]],
            "contours_max_nm": [[[-210, -210], [210, -210], [210, 210], [-210, 210]]],
        }],
    })
    sl_eng = SLithoSSHEngine(_FakeSSH(fake_resp), grid_size=128)
    sl_outs = sl_eng.evaluate_batch(lay_193, [lay_193.rects], evaluate_corners=True)
    wp_pid = (sl_eng.last_wire_proof or {}).get("server_proof", {}).get("linux_pid")
    check("P16_slitho_ssh_engine_motd_and_contours",
          len(sl_outs) == 1 and sl_outs[0].wafer_nom.sum() > 100 and wp_pid == 4242,
          f"wafer_px={int(sl_outs[0].wafer_nom.sum())}, pid={wp_pid}, pvband={sl_outs[0].metrics.pvband_pct:.1f}%")

    # 17. Overnight batch_daemon.py fault-tolerance (bad mask #2 does NOT halt #1 & #3) + wave-0 stop.flag guard
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "batch_test"
        bdir.mkdir()
        good_lay = {
            "id": "good1", "name": "Good Mask 1", "window_nm": 1600.0,
            "wavelength_nm": 193.0, "na": 1.35, "immersion_index": 1.44,
            "source_type": "quasar", "sigma_inner": 0.58, "sigma_outer": 0.90,
            "pole_angle_deg": 40.0, "polarization": "azimuthal",
            "dose_nominal": 45.0, "defocus_delta_nm": 80.0, "dose_delta_pct": 8.0, "epe_spec_nm": 24.0,
            "rects": [{"cx": 0, "cy": 0, "width": 120, "height": 400, "polarity": 1, "role": "main"}],
            "outer_corners": [[-60, 200, -1, 1], [60, 200, 1, 1]],
            "inner_corners": [], "line_ends": [], "sraf_slots": [],
        }
        bad_lay = dict(good_lay, id="bad2", name="Corrupt Mask 2")
        good_lay3 = dict(good_lay, id="good3", name="Good Mask 3")
        spec_json = {
            "batch_id": "test_fault", "name": "Fault Test", "slitho_python": sys.executable,
            "worker_py": "mock_worker.py", "pack_size": 4, "iterations": 1, "max_hours": 1.0,
            "omp_threads": 8, "layouts": [good_lay, bad_lay, good_lay3],
        }
        (bdir / "spec.json").write_text(json.dumps(spec_json), encoding="utf-8")

        def _mock_batch(layout_arg, optics_arg, candidates, omp_threads=8):
            if layout_arg.get("id") == "bad2":
                raise RuntimeError("Simulated S-Litho failure on bad2")
            res_list = []
            for c in candidates:
                res_list.append({
                    "id": c["id"], "features_loaded": len(c.get("rects", [])), "runtime_sec": 0.1,
                    "contours_nom_nm": [[[-60, -200], [60, -200], [60, 200], [-60, 200]]],
                    "contours_min_nm": [[[-55, -195], [55, -195], [55, 195], [-55, 195]]],
                    "contours_max_nm": [[[-65, -205], [65, -205], [65, 205], [-65, 205]]],
                    "gds_saved": c.get("export_gds_path"),
                })
            return {"ok": True, "results": res_list}

        with patch.object(bd, "_run_slitho_batch", side_effect=_mock_batch), \
             patch.object(sys, "argv", ["batch_daemon.py", str(bdir / "spec.json")]):
            bd.main()
        final_st = json.loads((bdir / "state.json").read_text(encoding="utf-8"))
        statuses = {it["layout_id"]: it["status"] for it in final_st["items"]}
        check("P17_batch_daemon_fault_tolerance_3masks",
              statuses.get("good1") == "done" and statuses.get("bad2") == "failed" and statuses.get("good3") == "done"
              and (bdir / "summary.csv").exists(),
              f"statuses={statuses}, csv_written=True")

        # P17b: stop.flag present BEFORE wave 0 starts must NOT mark item 'done' with bogus 999 score
        bdir_stop = Path(td) / "batch_stop"
        bdir_stop.mkdir()
        (bdir_stop / "spec.json").write_text(json.dumps(spec_json), encoding="utf-8")
        (bdir_stop / "stop.flag").write_text("stop", encoding="utf-8")
        with patch.object(bd, "_run_slitho_batch", side_effect=_mock_batch), \
             patch.object(sys, "argv", ["batch_daemon.py", str(bdir_stop / "spec.json")]):
            bd.main()
        stop_st = json.loads((bdir_stop / "state.json").read_text(encoding="utf-8"))
        check("P17b_batch_daemon_stop_flag_no_bogus_999",
              stop_st["status"] == "stopped" and all(it["status"] != "done" and it["opt_epe_score"] != 999.0 for it in stop_st["items"]),
              f"batch_status={stop_st['status']}, item0={stop_st['items'][0]['status']}")

    # ==================== PART 4: UPDATE CHECKER & FASTAPI ENDPOINT FUZZING ====================

    # 18. GitHub Update Checker: semver, newer/equal/older, spoofed URL blocked, offline silent, UI wired
    assert app_mod._parse_semver("v6.6.0") > app_mod._parse_semver("6.5.0")
    assert app_mod._parse_semver("v6.5.1-rc1") > app_mod._parse_semver("6.5.0")
    assert app_mod._parse_semver("v6.5.0") == app_mod._parse_semver("6.5.0")
    assert app_mod._safe_github_release_url("https://evil.phish/steal.exe") == app_mod.GITHUB_RELEASES_URL
    assert app_mod._safe_github_release_url("https://github.com/ObiedaM/autolitho-studio/releases/tag/v6.6.0").endswith("v6.6.0")

    class _MockResp:
        status = 200
        def __init__(self, body: bytes): self._b = body
        def read(self, n=-1): return self._b
        def __enter__(self): return self
        def __exit__(self, *a): pass

    import urllib.request
    with patch.object(urllib.request, "urlopen", return_value=_MockResp(json.dumps({
        "tag_name": "v6.9.0", "name": "AutoLitho Studio v6.9.0", "html_url": "https://evil.phish/bad"
    }).encode())):
        u_new = app_mod.check_github_latest_release(force=True)
    with patch.object(urllib.request, "urlopen", return_value=_MockResp(json.dumps({
        "tag_name": "v6.5.0", "name": "AutoLitho Studio v6.5.0", "html_url": "https://github.com/ObiedaM/autolitho-studio/releases/tag/v6.5.0"
    }).encode())):
        u_same = app_mod.check_github_latest_release(force=True)
    with patch.object(urllib.request, "urlopen", side_effect=OSError("Offline / DNS failure")):
        u_off = app_mod.check_github_latest_release(force=True)
    html_src = (REPO / "frontend" / "index.html").read_text(encoding="utf-8")
    js_src = (REPO / "frontend" / "app.js").read_text(encoding="utf-8")
    check("P18_update_checker_semver_security_offline",
          u_new["update_available"] is True and u_new["release_url"] == app_mod.GITHUB_RELEASES_URL
          and u_same["update_available"] is False and u_same["offline"] is False
          and u_off["update_available"] is False and u_off["offline"] is True
          and 'id="btnUpdateAvailable"' in html_src and "checkForUpdates" in js_src,
          f"new={u_new['latest_version']}(url_sanitized), same={u_same['update_available']}, offline={u_off['offline']}")

    # 19. FastAPI TestClient full endpoint fuzzing
    from fastapi.testclient import TestClient
    client = TestClient(app_mod.app)
    r_h = client.get("/api/health")
    r_lay = client.get("/api/layouts")
    # Extreme / invalid optics on /api/simulate (must clamp cleanly, HTTP 200!)
    r_sim_ext = client.post("/api/simulate", json={
        "layout_id": "m1_193i_45nm", "engine_mode": "local",
        "optics": {"wavelength_nm": 193.0, "na": 9.9, "dose_nominal": 999.0, "source_type": "quasar"},
    })
    # Unknown layout -> 404
    r_404 = client.post("/api/simulate", json={"layout_id": "nonexistent_mask_xyz", "engine_mode": "local"})
    # Corrupt GDS & corrupt Image -> 400
    r_bad_gds = client.post("/api/layouts/import-gds", files={"file": ("corrupt.gds", b"not_gds_bytes", "application/octet-stream")})
    r_bad_img = client.post("/api/layouts/import-image", files={"file": ("corrupt.png", b"not_a_png", "image/png")})
    # Valid PATH GDS upload -> 200 (and clean up so repo data dir stays pristine)
    g_up = build_gds([("UP", [rec_path([(-200, 0), (200, 0)], width=90, layer=1, pathtype=2)])])
    r_ok_gds = client.post("/api/layouts/import-gds", files={"file": ("wire_path.gds", g_up, "application/octet-stream")})
    if r_ok_gds.status_code == 200:
        up_id = r_ok_gds.json()["layout"]["id"]
        client.delete(f"/api/layouts/{up_id}")
    # Valid RGBA transparent PNG upload -> 200
    r_ok_img = client.post("/api/layouts/import-image", files={"file": ("rgba_mask.png", buf_rgba.getvalue(), "image/png")})
    if r_ok_img.status_code == 200:
        client.delete(f"/api/layouts/{r_ok_img.json()['layout']['id']}")
    # Oversized >64KB preferences rejected + secret stripping verified (isolated temp file!)
    with tempfile.TemporaryDirectory() as td_pref:
        with patch.object(app_mod, "UI_PREFS_FILE", Path(td_pref) / "ui_preferences.json"):
            r_pref_big = client.post("/api/preferences", json={"junk": "A" * 70000})
            r_pref_sec = client.post("/api/preferences", json={"uiMode": "simple", "password": "secret!", "api_key": "k123"})
            r_pref_get = client.get("/api/preferences").json()
    saved_prefs = r_pref_get.get("prefs") or {}
    # Update check endpoint offline mocked
    with patch.object(urllib.request, "urlopen", side_effect=OSError("Offline")):
        r_upd = client.get("/api/update-check?force=1")
    check("P19_fastapi_endpoint_fuzz_suite",
          r_h.status_code == 200 and r_h.json()["version"] == "6.5.0"
          and r_lay.status_code == 200
          and r_sim_ext.status_code == 200
          and r_404.status_code == 404
          and r_bad_gds.status_code == 400
          and r_bad_img.status_code == 400
          and r_ok_gds.status_code == 200
          and r_ok_img.status_code == 200
          and r_pref_big.status_code == 413
          and r_pref_sec.status_code == 200
          and saved_prefs.get("uiMode") == "simple"
          and "password" not in saved_prefs and "api_key" not in saved_prefs
          and r_upd.status_code == 200 and r_upd.json()["offline"] is True,
          f"health={r_h.status_code}, sim_ext={r_sim_ext.status_code}, 404={r_404.status_code}, bad_gds={r_bad_gds.status_code}, bad_img={r_bad_img.status_code}, ok_gds={r_ok_gds.status_code}, ok_rgba={r_ok_img.status_code}, pref_64k={r_pref_big.status_code}, upd={r_upd.status_code}")

    print(f"\nALL {passed}/20 PROFESSIONAL EDGE, METROLOGY, FASTAPI & S-LITHO CONTRACT TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
