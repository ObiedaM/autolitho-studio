"""Permanent Comprehensive v6.6.0 Regression Test Suite for AutoLitho Studio.

Run anytime from repo root:
    python tests/test_v66_full_regression.py

Covers every v6.6.0 engineering guarantee end-to-end:
  (a) batch_daemon.py best_score = float("inf") anti-fake-gain check (base_score > 999 -> 0.0%, never 97%!)
  (b) 0-rect empty layout skip (status == "skipped", 0 S-Litho evals) + (layout_id, solver) deduplication
  (c) batch_daemon.py Mode A (full_parity) & Mode B (stdlib_fallback) multi-solver Masks x Solvers matrix
      (agentic_opc, adaptive_opc, gwo_opc, smo_gwo, gradient_ilt) with evaluate_corners=True & False,
      verifying M1_test1 strictly improves (> 0%, never 0% stall), native S-Litho metrics & clearance,
      plus crash & SIGTERM license cleanup (flock LOCK_UN + appTerminateAll)
  (d) slitho_worker.py per-candidate optics override caching (13D SMO) + immersion <-> dry NA ordering
  (e) server_sync.py + scripts/deploy_server.py --stage offline manifest + mock delta SFTP sync (N -> 0 -> 1)
      + webhook/SMTP home delivery + notify_secret.json wipe + air-gap timeout resilience + SSRF/HTTP 400 rejection
  (f) LocalOpticalEngine bounded LRU cache keeping 13D SMO peak tracemalloc heap < 30 MB
  (g) opc_recipe.py O(M log M) MRC speedup on 409-rect gcd_45nm.gds + exact bit-for-bit equivalence
  (h) metrics.py >= 25 nm EDT near-bridge guard (1px lobe fires NEAR_BRIDGE_MARGIN, 2px clean, EUV 16nm safe,
      M1_test4 13D SMO clearance healthy)
  (i) app.py + batch_runner.py native S-Litho morning report preservation (never clobbered by local preview,
      SKIPPED excluded from averages, 999.0 bar clamped) + v1->v2 custom_layouts.json anchor auto-upgrade
      (M1_target10 -> 16 outer corners / 8 line-ends) + sensitive notification key stripping.
"""

from __future__ import annotations

import copy
import gc
import io
import json
import math
import os
import posixpath
import signal
import sys
import tempfile
import time
import tracemalloc
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "server_worker"))

import batch_daemon as bd
from backend import app as app_mod
from backend import server_sync
from backend.batch_runner import BatchManager
from backend.engines.local_physics import LocalOpticalEngine
from backend.gds_io import _trace_orthogonal_boundary_loops, parse_gds_bytes, parse_glp_text
from backend.layouts.library import (
    LayoutSpec,
    RectFeature,
    get_layout,
    rasterize_rects,
    recommend_exposure_for_layout,
    rects_from_binary_mask,
)
from backend.metrics import evaluate_lithography
from backend.optimizers.opc_recipe import (
    OPCRecipe,
    _box_gap,
    _clip_box_away_from_obstacle,
    _max_safe_bias_for_pair,
    _rect_box,
    apply_opc_recipe,
)
from backend.optimizers.solvers import run_smo_gwo
from scripts import deploy_server

ICCAD_DIR = REPO / "backend" / "benchmarks" / "ICCAD2013"
GCD_45NM_GDS = REPO / "Test_Data_Pack" / "02_OpenILT_Published_GDS_and_ICCAD2013" / "gcd_45nm.gds"


def _load_iccad(stem: str) -> LayoutSpec:
    spec, _ = parse_glp_text((ICCAD_DIR / f"{stem}.glp").read_text(encoding="utf-8"), name=stem, window_nm=1600.0)
    rec = recommend_exposure_for_layout(spec)
    for k in (
        "wavelength_nm", "na", "immersion_index", "source_type",
        "sigma_outer", "sigma_inner", "pole_angle_deg", "source_rotation_deg",
        "polarization", "dose_nominal", "defocus_delta_nm", "dose_delta_pct",
    ):
        setattr(spec, k, rec[k])
    return spec


def _binary_grid_to_contours_nm(bw: np.ndarray, window_nm: float) -> List[List[List[float]]]:
    """Convert a 2D binary wafer grid into exact closed nm polygons using directed boundary loop tracing."""
    h, w = bw.shape
    px_x = window_nm / float(w)
    px_y = window_nm / float(h)
    half = window_nm * 0.5
    loops = _trace_orthogonal_boundary_loops(bw >= 0.5)
    polys: List[List[List[float]]] = []
    for pts in loops:
        # Collapse collinear grid steps for compact polygons
        verts: List[List[float]] = []
        n = len(pts)
        for i in range(n):
            p0, p1, p2 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
            if (p1[0] - p0[0], p1[1] - p0[1]) != (p2[0] - p1[0], p2[1] - p1[1]):
                verts.append([round(-half + p1[1] * px_x, 2), round(half - p1[0] * px_y, 2)])
        if len(verts) >= 3:
            polys.append(verts)
    return polys


def _make_physics_slitho_mock(grid_size: int = 64):
    """Real optical-physics mock for batch_daemon._run_slitho_batch using LocalOpticalEngine."""
    eng = LocalOpticalEngine(grid_size=grid_size)
    call_log: List[Dict[str, Any]] = []

    def _mock_run_slitho_batch(layout_arg, optics_arg, candidates, omp_threads=8, **kwargs):
        call_log.append({
            "layout_id": layout_arg.get("id"),
            "n_cands": len(candidates),
            "eval_corners": [bool(c.get("evaluate_corners", True)) for c in candidates],
            "has_optics": [bool(c.get("optics")) for c in candidates],
        })
        win_nm = float(optics_arg.get("window_nm") or layout_arg.get("window_nm") or 1600.0)
        base_lay = LayoutSpec(
            id=str(layout_arg.get("id", "m")),
            name=str(layout_arg.get("name", "m")),
            category="mock",
            description="",
            window_nm=win_nm,
            wavelength_nm=float(optics_arg.get("wavelength_nm") or layout_arg.get("wavelength_nm") or 193.0),
            na=float(optics_arg.get("na") or layout_arg.get("na") or 1.35),
            immersion_index=float(optics_arg.get("immersion_index") or layout_arg.get("immersion_index") or 1.44),
            source_type=str(optics_arg.get("source_type") or layout_arg.get("source_type") or "quasar"),
            sigma_outer=float(optics_arg.get("sigma_outer") or layout_arg.get("sigma_outer") or 0.90),
            sigma_inner=float(optics_arg.get("sigma_inner") or layout_arg.get("sigma_inner") or 0.58),
            pole_angle_deg=float(optics_arg.get("pole_angle_deg") or layout_arg.get("pole_angle_deg") or 40.0),
            polarization=str(optics_arg.get("polarization") or layout_arg.get("polarization") or "azimuthal"),
            dose_nominal=float(optics_arg.get("dose_nominal") or layout_arg.get("dose_nominal") or 45.0),
            defocus_delta_nm=float(optics_arg.get("defocus_delta_nm") or layout_arg.get("defocus_delta_nm") or 80.0),
            dose_delta_pct=float(optics_arg.get("dose_delta_pct") or layout_arg.get("dose_delta_pct") or 8.0),
            epe_spec_nm=float(layout_arg.get("epe_spec_nm") or 24.0),
            rects=[
                RectFeature(
                    name=str(r.get("name", f"r{i}")),
                    cx=float(r["cx"]), cy=float(r["cy"]),
                    width=float(r["width"]), height=float(r["height"]),
                    polarity=int(r.get("polarity", 1)), role=str(r.get("role", "main")),
                )
                for i, r in enumerate(layout_arg.get("rects", []))
            ],
        )
        results = []
        for c in candidates:
            c_lay = copy.deepcopy(base_lay)
            c_opt = c.get("optics")
            if isinstance(c_opt, dict):
                for k in ("source_type", "sigma_outer", "sigma_inner", "pole_angle_deg", "polarization", "na", "immersion_index"):
                    if c_opt.get(k) is not None:
                        setattr(c_lay, k, c_opt[k])
            c_rects = [
                RectFeature(
                    name=str(r.get("name", f"c{i}")),
                    cx=float(r["cx"]), cy=float(r["cy"]),
                    width=float(r["width"]), height=float(r["height"]),
                    polarity=int(r.get("polarity", 1)), role=str(r.get("role", "main")),
                )
                for i, r in enumerate(c.get("rects", []))
            ]
            sim = eng.evaluate_rects(c_lay, c_rects)
            c_nom = _binary_grid_to_contours_nm(sim.wafer_nom, win_nm)
            if bool(c.get("evaluate_corners", True)):
                c_min = _binary_grid_to_contours_nm(sim.wafer_min, win_nm)
                c_max = _binary_grid_to_contours_nm(sim.wafer_max, win_nm)
            else:
                c_min = c_nom
                c_max = c_nom
            gds_p = c.get("export_gds_path")
            if gds_p:
                Path(gds_p).parent.mkdir(parents=True, exist_ok=True)
                Path(gds_p).write_bytes(b"MOCK_SLITHO_GDS")
            results.append({
                "id": c["id"],
                "features_loaded": len(c_rects),
                "runtime_sec": 0.02,
                "contours_nom_nm": c_nom,
                "contours_min_nm": c_min,
                "contours_max_nm": c_max,
                "gds_saved": gds_p,
            })
        return {"ok": True, "host": "mock-campus-linux", "results": results}

    return _mock_run_slitho_batch, call_log


# =============================================================================
# (a) Anti-Fake-Gain >999 Baseline Regression (Both Mode A & Mode B)
# =============================================================================
def test_a_anti_fake_gain_over_999_both_modes() -> None:
    """When baseline composite_score > 999 (total washout) and no candidate improves, gain MUST be 0.0% (never 97%!)."""
    m1_1 = _load_iccad("M1_test1")
    ser = app_mod._serialize_layout(m1_1)

    def _washout_slitho(layout_arg, optics_arg, candidates, omp_threads=8, **kwargs):
        results = []
        for c in candidates:
            gds_p = c.get("export_gds_path")
            if gds_p:
                Path(gds_p).write_bytes(b"MOCK_GDS")
            results.append({
                "id": c["id"], "features_loaded": len(c.get("rects", [])), "runtime_sec": 0.01,
                "contours_nom_nm": [], "contours_min_nm": [], "contours_max_nm": [],
                "gds_saved": gds_p,
            })
        return {"ok": True, "host": "mock-linux", "results": results}

    for mode_label, force_stdlib in (("ModeA_full_parity", False), ("ModeB_stdlib_fallback", True)):
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            spec = {
                "batch_id": f"wash_{mode_label}",
                "name": f"Washout {mode_label}",
                "core_dir": str(REPO),
                "force_stdlib_fallback": force_stdlib,
                "solvers": ["gwo_opc"],
                "iterations": 1,
                "pack_size": 4,
                "yield_pause_sec": 0.0,
                "layouts": [ser],
            }
            (bdir / "batch_spec.json").write_text(json.dumps(spec), encoding="utf-8")
            with patch.object(bd, "_run_slitho_batch", side_effect=_washout_slitho), \
                 patch.object(sys, "argv", ["batch_daemon.py", str(bdir / "batch_spec.json")]):
                bd.main()
            st = json.loads((bdir / "state.json").read_text(encoding="utf-8"))
            it = st["items"][0]
            assert it["status"] == "done", f"{mode_label}: unexpected status {it['status']}"
            assert float(it["base_score"]) > 999.0, f"{mode_label}: expected >999 washout baseline, got {it['base_score']}"
            assert float(it["opt_score"]) == float(it["base_score"]), (
                f"{mode_label}: opt_score {it['opt_score']} != base_score {it['base_score']} on unimproved washout!"
            )
            assert float(it["improvement_pct"]) == 0.0 and float(it["gain_pct"]) == 0.0, (
                f"{mode_label}: FAKE GAIN leaked on >999 baseline: {it['improvement_pct']}%"
            )
            assert float(it["opt_score"]) != 999.0
    print("[PASS] (a) Anti-fake-gain >999 baseline guard verified in BOTH Mode A & Mode B (0.0% gain, never 97%!)")


# =============================================================================
# (b) 0-Rect Empty Layout Skip + (layout_id, solver) Deduplication
# =============================================================================
def test_b_empty_layout_skip_and_dedup() -> None:
    """Empty 0-rect & negative-only layouts skip with 0 S-Litho evals; duplicate (layout_id, solver) pairs deduplicated."""
    bar = app_mod._serialize_layout(get_layout("isolated_bar"))
    empty_lay = dict(bar, id="empty_zero", name="Empty 0-shape Mask", rects=[])
    neg_only = dict(bar, id="neg_only", name="Neg-Only Mask", rects=[{"cx": 0, "cy": 0, "width": 50, "height": 50, "polarity": -1, "role": "mousebite"}])
    mock_fn, call_log = _make_physics_slitho_mock(grid_size=64)

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        spec = {
            "batch_id": "dedup_skip_test",
            "name": "Dedup + Empty Skip",
            "core_dir": str(REPO),
            "force_stdlib_fallback": True,
            "solvers": ["gwo_opc", "adaptive_opc", "gwo_opc"],
            "iterations": 1,
            "pack_size": 4,
            "yield_pause_sec": 0.0,
            "layouts": [empty_lay, bar, bar, neg_only],
        }
        (bdir / "batch_spec.json").write_text(json.dumps(spec), encoding="utf-8")
        with patch.object(bd, "_run_slitho_batch", side_effect=mock_fn), \
             patch.object(sys, "argv", ["batch_daemon.py", str(bdir / "batch_spec.json")]):
            bd.main()
        st = json.loads((bdir / "state.json").read_text(encoding="utf-8"))
        assert st["deduped_count"] == 2, f"Expected 2 deduped (layout_id, solver) jobs, got {st['deduped_count']}"
        assert len(st["items"]) == 6, f"Expected 3 unique layouts x 2 unique solvers = 6 items, got {len(st['items'])}"
        skipped_ids = {it["layout_id"] for it in st["items"] if it["status"] == "skipped"}
        assert skipped_ids == {"empty_zero", "neg_only"}
        for it in st["items"]:
            if it["layout_id"] in ("empty_zero", "neg_only"):
                assert it["status"] == "skipped" and it["total_evals"] == 0
            else:
                assert it["status"] == "done" and it["total_evals"] > 0
        # Confirm mock S-Litho was NEVER invoked for empty layouts
        called_lids = {c["layout_id"] for c in call_log}
        assert "empty_zero" not in called_lids and "neg_only" not in called_lids
    print(f"[PASS] (b) Empty layout skip (0 S-Litho evals) + deduplication (deduped_count={st['deduped_count']})")


# =============================================================================
# (c) Mode A & Mode B Multi-Solver Matrix + M1_test1 Improvement + Crash License Cleanup
# =============================================================================
def test_c_mode_a_and_mode_b_multi_solver_and_crash_cleanup() -> None:
    """Verify Mode A & Mode B Masks x Solvers matrix on M1_test1 (corners True/False) + flock/appTerminateAll cleanup."""
    m1_1 = _load_iccad("M1_test1")
    ser1 = app_mod._serialize_layout(m1_1)

    # 1. Mode A (full_parity) across ALL 5 solvers (evaluate_corners=True)
    # Also assert exact pixel-center contour rasterization (0 +1px bloat!)
    from backend.engines.slitho_ssh import _rasterize_contours
    exact_sq = [[[-100.0, -100.0], [100.0, -100.0], [100.0, 100.0], [-100.0, 100.0]]]
    assert int(_rasterize_contours(exact_sq, 1600.0, 128).sum()) == 256, "Contour rasterizer bloated 16x16 square!"

    mock_a, calls_a = _make_physics_slitho_mock(grid_size=128)
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        spec_a = {
            "batch_id": "mode_a_5solvers",
            "name": "Mode A 5 Solvers",
            "core_dir": str(REPO),
            "force_stdlib_fallback": False,
            "solvers": ["agentic_opc", "adaptive_opc", "gwo_opc", "smo_gwo", "gradient_ilt"],
            "evaluate_corners": True,
            "iterations": 2,
            "pack_size": 4,
            "yield_pause_sec": 0.0,
            "layouts": [ser1],
        }
        (bdir / "batch_spec.json").write_text(json.dumps(spec_a), encoding="utf-8")
        with patch.object(bd, "_run_slitho_batch", side_effect=mock_a), \
             patch.object(sys, "argv", ["batch_daemon.py", str(bdir / "batch_spec.json")]):
            bd.main()
        st_a = json.loads((bdir / "state.json").read_text(encoding="utf-8"))
        assert st_a["runtime_mode"] == "full_parity" and st_a["metrics_source"] == "native_slitho"
        assert len(st_a["items"]) == 5
        gains_a = {}
        for it in st_a["items"]:
            assert it["status"] == "done", f"Mode A {it['solver']} failed: {it.get('error')}"
            assert it["metrics_source"] == "native_slitho"
            assert float(it["improvement_pct"]) > 0.0, f"Mode A {it['solver']} stalled at {it['improvement_pct']}%"
            assert it["min_wafer_clearance_nm"] is not None
            assert it["gds_path"] and Path(it["gds_path"]).is_file()
            gains_a[it["solver"]] = it["improvement_pct"]

    # 2. Mode A with evaluate_corners=False -> fast nominal waves + MANDATORY final 3-corner signoff!
    mock_af, calls_af = _make_physics_slitho_mock(grid_size=128)
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        spec_af = {
            "batch_id": "mode_a_fast_nom",
            "name": "Mode A Fast Nominal",
            "core_dir": str(REPO),
            "force_stdlib_fallback": False,
            "solvers": ["gwo_opc"],
            "evaluate_corners": False,
            "iterations": 2,
            "pack_size": 4,
            "yield_pause_sec": 0.0,
            "layouts": [ser1],
        }
        (bdir / "batch_spec.json").write_text(json.dumps(spec_af), encoding="utf-8")
        with patch.object(bd, "_run_slitho_batch", side_effect=mock_af), \
             patch.object(sys, "argv", ["batch_daemon.py", str(bdir / "batch_spec.json")]):
            bd.main()
        st_af = json.loads((bdir / "state.json").read_text(encoding="utf-8"))
        assert st_af["items"][0]["status"] == "done" and float(st_af["items"][0]["improvement_pct"]) > 0.0
        # Confirm search waves used evaluate_corners=False and final signoff used evaluate_corners=True!
        assert any(all(not f for f in c["eval_corners"]) for c in calls_af[:-1])
        assert all(calls_af[-1]["eval_corners"])

    # 3. Mode B (stdlib_fallback) across ALL 5 solvers (evaluate_corners=False -> final 3-corner signoff)
    mock_b, calls_b = _make_physics_slitho_mock(grid_size=128)
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        spec_b = {
            "batch_id": "mode_b_5solvers",
            "name": "Mode B 5 Solvers",
            "core_dir": str(REPO),
            "force_stdlib_fallback": True,
            "solvers": ["agentic_opc", "adaptive_opc", "gwo_opc", "smo_gwo", "gradient_ilt"],
            "evaluate_corners": False,
            "iterations": 2,
            "pack_size": 4,
            "yield_pause_sec": 0.0,
            "layouts": [ser1],
        }
        (bdir / "batch_spec.json").write_text(json.dumps(spec_b), encoding="utf-8")
        with patch.object(bd, "_run_slitho_batch", side_effect=mock_b), \
             patch.object(sys, "argv", ["batch_daemon.py", str(bdir / "batch_spec.json")]):
            bd.main()
        st_b = json.loads((bdir / "state.json").read_text(encoding="utf-8"))
        assert st_b["runtime_mode"] == "stdlib_fallback" and st_b["metrics_source"] == "native_slitho_contour"
        gains_b = {}
        for it in st_b["items"]:
            if it["solver"] == "gradient_ilt":
                assert it["status"] == "skipped" and it["total_evals"] == 0
                continue
            assert it["status"] == "done", f"Mode B {it['solver']} failed: {it.get('error')}"
            assert it["metrics_source"] == "native_slitho_contour"
            assert float(it["improvement_pct"]) > 0.0, f"Mode B {it['solver']} stalled at {it['improvement_pct']}%"
            assert it["min_wafer_clearance_nm"] is not None
            assert it["gds_path"] and Path(it["gds_path"]).is_file()
            gains_b[it["solver"]] = it["improvement_pct"]
        # Confirm Mode B SMO sent per-candidate optics overrides & final signoff ran with corners=True
        assert any(any(c["has_optics"]) for c in calls_b)
        assert all(calls_b[-1]["eval_corners"])

    # 4. Crash & SIGTERM license cleanup (flock LOCK_UN + appTerminateAll ALWAYS run!)
    flock_ops: List[int] = []
    fake_fcntl = types.ModuleType("fcntl")
    fake_fcntl.LOCK_EX = 2
    fake_fcntl.LOCK_UN = 8
    fake_fcntl.flock = lambda fd, op: flock_ops.append(op)

    for exc_to_raise, label in ((RuntimeError("S-Litho crash"), "RuntimeError"), (SystemExit(143), "SIGTERM")):
        terminated = [False]
        flock_ops.clear()

        class _CrashSL:
            def appStart(self, args): return "ch0"
            def fileLoad(self, ch, p): pass
            def setValue(self, ch, p, v): pass
            def setValueFloat(self, ch, p, v): pass
            def setValueInt(self, ch, p, v): pass
            def getValueFloat(self, ch, p): return 45.0
            def appGetVersion(self, ch): return "Y-2026.06"
            def appListCheckedOutLicenseKeys(self, ch): return ["SL_ELITE"]
            def metrologyGetWindowNames(self, ch): return ["Window1"]
            def layoutClear(self, ch, t): pass
            def layoutAddRectangle(self, ch, *a): pass
            def singleRun(self, ch): raise exc_to_raise
            def appTerminateAll(self): terminated[0] = True

        fake_sl_mod = types.ModuleType("slitho")
        fake_sl_mod.SLitho = _CrashSL
        with patch.dict(sys.modules, {"slitho": fake_sl_mod, "fcntl": fake_fcntl}):
            if "slitho_worker" in sys.modules:
                del sys.modules["slitho_worker"]
            import slitho_worker as sw
            dummy_fh = io.StringIO()
            with patch.object(sw, "_acquire_slitho_lock", side_effect=lambda: (flock_ops.append(2) or dummy_fh, "/tmp/mock.lock")):
                if isinstance(exc_to_raise, SystemExit):
                    caught_se = False
                    try:
                        sw.run_job({"optics": {"na": 1.35, "immersion_index": 1.44}, "candidates": [{"id": "c0", "rects": [{"cx": 0, "cy": 0, "width": 80, "height": 80, "polarity": 1}]}]})
                    except SystemExit:
                        caught_se = True
                    assert caught_se
                else:
                    res = sw.run_job({"optics": {"na": 1.35, "immersion_index": 1.44}, "candidates": [{"id": "c0", "rects": [{"cx": 0, "cy": 0, "width": 80, "height": 80, "polarity": 1}]}]})
                    assert res["ok"] is False
            assert terminated[0], f"{label}: appTerminateAll() was NOT called!"
            assert 8 in flock_ops, f"{label}: flock LOCK_UN was NOT called! ops={flock_ops}"

    print(f"[PASS] (c) Mode A 5/5 ({gains_a}) & Mode B 4/4+skip ({gains_b}) + crash/SIGTERM license cleanup verified")


# =============================================================================
# (d) slitho_worker.py Per-Candidate Optics Caching & Immersion <-> Dry NA Ordering
# =============================================================================
def test_d_slitho_worker_per_candidate_optics_and_immersion_ordering() -> None:
    """Verify signature-cached per-candidate optics overrides + strict immersion<->dry NA ordering."""
    fake_fcntl = types.ModuleType("fcntl")
    fake_fcntl.LOCK_EX = 2
    fake_fcntl.LOCK_UN = 8
    fake_fcntl.flock = lambda fd, op: None

    events: List[Tuple[str, Any]] = []
    cur_vals: Dict[str, Any] = {
        "/Process/Exposure/Liquid Immersion/Enabled": "false",
        "/Process/Exposure/Projection/NA": 0.40,
        "/Process/Exposure/Dose": 45.0,
    }

    class _StrictOpticsSL:
        def appStart(self, args): return "ch0"
        def fileLoad(self, ch, p): pass
        def setValue(self, ch, p, v):
            if p == "/Process/Exposure/Liquid Immersion/Enabled" and str(v) == "false":
                if float(cur_vals.get("/Process/Exposure/Projection/NA", 0.0)) > 0.9999:
                    raise RuntimeError("S-Litho Kernel Error: Must lower NA <= 0.95 BEFORE disabling Liquid Immersion!")
            cur_vals[p] = str(v)
            events.append((p, str(v)))
        def setValueFloat(self, ch, p, v):
            fv = float(v)
            if p == "/Process/Exposure/Projection/NA" and fv > 0.9999:
                if cur_vals.get("/Process/Exposure/Liquid Immersion/Enabled") != "true":
                    raise RuntimeError("S-Litho Kernel Error: Must enable Liquid Immersion BEFORE setting NA > 1.0!")
            cur_vals[p] = fv
            events.append((p, fv))
        def setValueInt(self, ch, p, v): cur_vals[p] = int(v)
        def getValueFloat(self, ch, p): return float(cur_vals.get(p, 45.0))
        def appGetVersion(self, ch): return "Y-2026.06"
        def appListCheckedOutLicenseKeys(self, ch): return ["SL_ELITE"]
        def metrologyGetWindowNames(self, ch): return ["Window1"]
        def layoutClear(self, ch, t): pass
        def layoutAddRectangle(self, ch, *a): pass
        def singleRun(self, ch): pass
        def contourCollectorRelease(self, ch): pass
        def contourCollectorSetDataSource(self, ch, s): pass
        def contourCollectorSetMetrologyWindows(self, ch, w): pass
        def contourCollectorAddResist(self, ch, a, b, c): pass
        def contourCollectorExtractComputedResults(self, ch): pass
        def contourCollectorGetData(self, ch):
            return ("meta", [[[[(-50.0, -50.0), (50.0, -50.0), (50.0, 50.0), (-50.0, 50.0)]][0]]])
        def appTerminateAll(self): pass

    fake_sl = types.ModuleType("slitho")
    fake_sl.SLitho = _StrictOpticsSL
    with patch.dict(sys.modules, {"slitho": fake_sl, "fcntl": fake_fcntl}):
        if "slitho_worker" in sys.modules:
            del sys.modules["slitho_worker"]
        import slitho_worker as sw
        rect = [{"cx": 0, "cy": 0, "width": 100, "height": 200, "polarity": 1}]
        base_opt = {
            "wavelength_nm": 193.0, "na": 1.35, "immersion_index": 1.44,
            "source_type": "quasar", "sigma_inner": 0.58, "sigma_outer": 0.90,
            "pole_angle_deg": 40.0, "polarization": "azimuthal", "window_nm": 1600.0,
        }
        job = {
            "include_aerial": False,
            "optics": base_opt,
            "candidates": [
                {"id": "c0", "rects": rect, "evaluate_corners": False, "optics": {"source_type": "quasar", "sigma_inner": 0.58, "sigma_outer": 0.90}},
                {"id": "c1", "rects": rect, "evaluate_corners": False, "optics": {"source_type": "quasar", "sigma_inner": 0.58, "sigma_outer": 0.90}},
                {"id": "c2", "rects": rect, "evaluate_corners": False, "optics": {"source_type": "dipole_x", "sigma_inner": 0.52, "sigma_outer": 0.88}},
                {"id": "c3", "rects": rect, "evaluate_corners": False, "optics": {"source_type": "dipole_x", "sigma_inner": 0.52, "sigma_outer": 0.88}},
                # Mid-session switch: Immersion 1.35 -> Dry 0.70 (MUST lower NA before disabling immersion!)
                {"id": "c4_dry", "rects": rect, "evaluate_corners": False, "optics": {"na": 0.70, "immersion_index": 1.0, "source_type": "annular"}},
                # Mid-session switch back: Dry 0.70 -> Immersion 1.35 (MUST enable immersion before raising NA!)
                {"id": "c5_imm", "rects": rect, "evaluate_corners": False, "optics": {"na": 1.35, "immersion_index": 1.44, "source_type": "quasar"}},
            ],
        }
        with patch.object(sw, "_acquire_slitho_lock", return_value=(io.StringIO(), "/tmp/m.lock")):
            res = sw.run_job(job)
        assert res["ok"] is True, f"slitho_worker failed: {res}"
        assert res["worker_version"] == "6.6.0"
        assert res["optics_reconfigs"] == 4, f"Expected 4 cached optics configs for 6 cands, got {res['optics_reconfigs']}"
        assert all(r["aerial_nom"] is None for r in res["results"])
        assert "applied_exposure" in res["results"][2] and "applied_exposure" not in res["results"][1]
    print("[PASS] (d) slitho_worker.py per-candidate optics caching (4/6 reconfigs) & immersion<->dry NA ordering verified")


# =============================================================================
# (e) server_sync.py + deploy_server.py --stage + Delta SFTP + Notifications + SSRF
# =============================================================================
def test_e_server_sync_deploy_notifications_and_ssrf() -> None:
    """Verify offline --stage manifest, mock delta SFTP (N->0->1), webhook/SMTP + secret wipe + air-gap + SSRF 400."""
    # 1. Offline deploy_server.py --stage
    with tempfile.TemporaryDirectory() as td:
        stage_out = Path(td) / "staged_manifest.json"
        rc = deploy_server.main(["--stage", "--stage-out", str(stage_out)])
        assert rc == 0 and stage_out.is_file()
        staged = json.loads(stage_out.read_text(encoding="utf-8"))
        assert staged["version"] == "6.6.0" and staged["syntax_ok"] is True
        assert staged["missing_files"] == [] and staged["file_count"] >= len(server_sync.SERVER_CORE_FILES)

    # 2. Mock delta SFTP sync (Cold N -> Repeat 0 -> 1 modified file -> 1 uploaded!)
    remote_fs: Dict[str, bytes] = {}
    remote_home = "/home/mockuser"

    class _FakeSftpFile:
        def __init__(self, path: str):
            self._path = path
            self._buf = bytearray()
        def write(self, data):
            self._buf.extend(data.encode("utf-8") if isinstance(data, str) else data)
        def __enter__(self): return self
        def __exit__(self, *a):
            remote_fs[self._path] = bytes(self._buf)

    class _FakeSftp:
        def open(self, path: str, mode: str = "wb"): return _FakeSftpFile(path)
        def file(self, path: str, mode: str = "w"): return _FakeSftpFile(path)
        def posix_rename(self, src: str, dst: str):
            remote_fs[dst] = remote_fs.pop(src)
        def rename(self, src: str, dst: str):
            self.posix_rename(src, dst)
        def remove(self, path: str):
            remote_fs.pop(path, None)
        def chmod(self, path: str, mode: int): pass
        def close(self): pass

    class _FakeChan:
        def __init__(self, rc: int = 0): self._rc = rc
        def recv_exit_status(self): return self._rc
        def shutdown_write(self): pass

    class _FakeStream:
        def __init__(self, data: bytes, rc: int = 0):
            self._data = data
            self.channel = _FakeChan(rc)
        def read(self): return self._data
        def write(self, s): pass
        def flush(self): pass

    manifest = server_sync.compute_bundle_manifest(REPO)
    n_files = manifest["file_count"]

    class _FakeSSHClient:
        def open_sftp(self): return _FakeSftp()
        def exec_command(self, cmd: str, timeout: float = 20.0):
            if "py_compile" in cmd:
                return _FakeStream(b""), _FakeStream(b"COMPILE_OK\n", 0), _FakeStream(b"", 0)
            if "mkdir -p" in cmd:
                return _FakeStream(b""), _FakeStream(b"", 0), _FakeStream(b"", 0)
            # Remote runtime probe
            import hashlib
            actual = {}
            for rel in manifest["files"]:
                rp = server_sync.remote_dest_for_relpath(remote_home, rel)
                if rp in remote_fs:
                    actual[rel] = hashlib.sha256(remote_fs[rp]).hexdigest()
                else:
                    actual[rel] = ""
            hpath = posixpath.join(remote_home, server_sync.REMOTE_BUNDLE_HASH_FILE)
            rhash = remote_fs[hpath].decode("utf-8").strip() if hpath in remote_fs else ""
            probe_out = json.dumps({
                "home": remote_home, "host": "mock-campus", "remote_hash": rhash,
                "actual_files": actual, "slitho_ok": True,
                "worker_exists": posixpath.join(remote_home, "autolitho/worker/slitho_worker.py") in remote_fs,
                "daemon_exists": posixpath.join(remote_home, "autolitho/worker/batch_daemon.py") in remote_fs,
                "core_exists": True, "has_numpy": True, "has_scipy": True, "has_pil": True,
                "parity_python": "/usr/bin/python3", "remote_python_mode": "full_parity",
            }).encode("utf-8")
            return _FakeStream(b""), _FakeStream(probe_out + b"\n", 0), _FakeStream(b"", 0)
        def close(self): pass

    class _FakeMgr:
        profile = types.SimpleNamespace(host="mock-campus", slitho_python="/opt/synopsys/slitho/Y-2026.06/bin/slitho_python3")
        def _open_client(self, timeout: float = 12.0): return _FakeSSHClient()

    mgr = _FakeMgr()
    r1 = server_sync.sync_server_core(mgr, repo_root=REPO)
    assert r1["ok"] and r1["synced"] and len(r1["uploaded_files"]) == n_files and len(r1["skipped_files"]) == 0
    r2 = server_sync.sync_server_core(mgr, repo_root=REPO)
    assert r2["ok"] and r2["synced"] and len(r2["uploaded_files"]) == 0 and len(r2["skipped_files"]) == n_files
    # Drift 1 file on server -> only 1 file re-uploaded!
    drifted_rp = server_sync.remote_dest_for_relpath(remote_home, "backend/metrics.py")
    remote_fs[drifted_rp] = b"# outdated\n"
    st_mid = server_sync.check_remote_sync_status(mgr, repo_root=REPO)
    assert st_mid["synced"] is False and st_mid["changed_files"] == ["backend/metrics.py"]
    r3 = server_sync.sync_server_core(mgr, repo_root=REPO)
    assert r3["ok"] and r3["synced"] and r3["uploaded_files"] == ["backend/metrics.py"]

    # 3. Webhook (Discord + CSV) & SMTP notifications + notify_secret.json wipe + air-gap timeout resilience
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        (bdir / "summary.csv").write_text("index,layout_id,improvement_pct\n1,M1_test1,25.0\n", encoding="utf-8")
        st_dummy = {
            "batch_id": "b1", "name": "Overnight", "status": "completed", "host": "campus",
            "runtime_mode": "full_parity", "metrics_source": "native_slitho", "elapsed_sec": 120.0,
            "items": [{"layout_id": "M1_test1", "layout_name": "M1_test1", "solver": "gwo_opc", "status": "done",
                       "base_score": 40.0, "opt_score": 30.0, "improvement_pct": 25.0,
                       "base_epe_nm": 20.0, "opt_epe_nm": 12.0, "epe_reduction_pct": 40.0}],
        }

        class _OkResp:
            status = 204
            def __enter__(self): return self
            def __exit__(self, *a): pass

        # Discord webhook + multipart CSV + secret wipe
        sec_path = bdir / "notify_secret.json"
        sec_path.write_text(json.dumps({"channel": "discord_webhook", "webhook_url": "https://discord.com/api/webhooks/111/secret_tok"}), encoding="utf-8")
        seen_bodies = []
        def _fake_open(req, timeout=10, context=None):
            seen_bodies.append(req.data)
            return _OkResp()
        with patch.object(urllib.request, "urlopen", side_effect=_fake_open):
            n_disc = bd._send_completion_notification(bdir, st_dummy)
        assert n_disc["sent"] is True and not sec_path.exists(), "notify_secret.json MUST be wiped after send!"
        assert any(b"summary.csv" in (b or b"") for b in seen_bodies)

        # SMTP notification + secret wipe
        sec_path.write_text(json.dumps({
            "channel": "smtp", "smtp_host": "smtp.example.org", "smtp_port": 587,
            "smtp_user": "user@example.org", "smtp_password": "app-secret-password",
            "to_email": "dest@example.org",
        }), encoding="utf-8")
        smtp_sent = []
        class _FakeSMTP:
            def __init__(self, host, port, timeout=10): pass
            def ehlo(self): pass
            def starttls(self, context=None): pass
            def login(self, u, p): pass
            def send_message(self, msg): smtp_sent.append(msg)
            def __enter__(self): return self
            def __exit__(self, *a): pass
        with patch.object(bd.smtplib, "SMTP", _FakeSMTP):
            n_smtp = bd._send_completion_notification(bdir, st_dummy)
        assert n_smtp["sent"] is True and len(smtp_sent) == 1 and not sec_path.exists()

        # Air-gap timeout resilience: never crashes, never leaks secret token, STILL wipes secret file!
        sec_path.write_text(json.dumps({"channel": "webhook_json", "webhook_url": "https://hooks.example.org/SUPER_SECRET_TOKEN_999"}), encoding="utf-8")
        with patch.object(urllib.request, "urlopen", side_effect=urllib.error.URLError("Network unreachable")):
            n_air = bd._send_completion_notification(bdir, st_dummy)
        assert n_air["sent"] is False and "SUPER_SECRET_TOKEN_999" not in n_air["note"] and not sec_path.exists()

    # 4. SSRF / HTTP 400 validation across server_sync & FastAPI /api/batch/server/start
    from fastapi.testclient import TestClient
    client = TestClient(app_mod.app)
    for bad_notify in (
        {"channel": "webhook_json", "webhook_url": "http://hooks.example.org/insecure"},
        {"channel": "webhook_json", "webhook_url": "https://127.0.0.1/ssrf"},
        {"channel": "webhook_json", "webhook_url": "https://[::1]/ssrf"},
        {"channel": "webhook_json", "webhook_url": "https://[::ffff:127.0.0.1]/ssrf"},
        {"channel": "webhook_json", "webhook_url": "https://169.254.169.254/latest/meta-data/"},
        {"channel": "webhook_json", "webhook_url": "https://localhost/admin"},
        {"channel": "webhook_json", "webhook_url": "https://metadata.google.internal/v1"},
        {"channel": "webhook_json", "webhook_url": "https://10.0.0.1/campus-internal"},
        {"channel": "webhook_json", "webhook_url": "https://192.168.1.1/router"},
        {"channel": "discord_webhook", "webhook_url": "https://evil.example.org/api/webhooks/1/a"},
    ):
        ok_v, _, _ = server_sync.validate_notify_config(bad_notify)
        assert ok_v is False, f"SSRF URL was NOT blocked by validate_notify_config: {bad_notify}"
        resp_400 = client.post("/api/batch/server/start", json={
            "layout_ids": ["isolated_bar"], "solvers": ["gwo_opc"], "notify": bad_notify,
        })
        assert resp_400.status_code == 400, f"Expected HTTP 400 for {bad_notify}, got {resp_400.status_code}"

    # Verify batch_daemon refuses 3xx HTTP redirects on webhook delivery (anti-redirect SSRF)
    assert hasattr(bd, "_NoRedirectHandler"), "batch_daemon missing _NoRedirectHandler to prevent 3xx redirect SSRF"
    nr_handler = bd._NoRedirectHandler()
    for code in (301, 302, 307, 308):
        blocked_redir = False
        try:
            nr_handler.redirect_request(
                urllib.request.Request("https://hooks.example.org/redir"), None, code, "Moved", {}, "http://127.0.0.1/"
            )
        except urllib.error.HTTPError as he:
            blocked_redir = (he.code == code)
        assert blocked_redir, f"_NoRedirectHandler failed to block HTTP {code}"

    print(f"[PASS] (e) server_sync delta ({n_files}->0->1), deploy --stage, Discord/SMTP+wipe, air-gap & SSRF 400 verified")


# =============================================================================
# (f) LocalOpticalEngine Bounded LRU Cache (< 30 MB peak tracemalloc on 13D SMO)
# =============================================================================
def test_f_local_optical_engine_lru_cache_peak_ram() -> None:
    """13D SMO on M1_test4 (pack=6, it=8) stays strictly below 30 MB peak tracemalloc heap."""
    m1_4 = _load_iccad("M1_test4")
    eng = LocalOpticalEngine(grid_size=128)
    gc.collect()
    tracemalloc.start()
    try:
        res = run_smo_gwo(m1_4, eng, pack_size=6, iterations=8)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    peak_mb = peak_bytes / (1024.0 * 1024.0)
    assert peak_mb < 30.0, f"13D SMO peak heap {peak_mb:.2f} MB exceeded 30 MB cap!"
    assert len(eng._kernel_cache) <= eng._kernel_cache_maxsize
    assert res.best.metrics.bridging_count == 0 and res.best.metrics.pinching_count == 0
    print(f"[PASS] (f) LocalOpticalEngine LRU cache peak RAM = {peak_mb:.2f} MB (< 30 MB, slots={len(eng._kernel_cache)}/{eng._kernel_cache_maxsize})")


# =============================================================================
# (g) opc_recipe.py O(M log M) MRC Speedup on 409-rect gcd_45nm + Exact Equivalence
# =============================================================================
def _brute_force_apply_opc(layout: LayoutSpec, recipe: OPCRecipe) -> List[RectFeature]:
    """Reference O(M^2) brute-force MRC implementation to prove bit-for-bit exactness of O(M log M) spatial pruning."""
    pos_targets = [r for r in layout.rects if r.polarity > 0]
    pos_boxes = [_rect_box(r) for r in pos_targets]
    n = len(pos_targets)
    # O(M^2) BFS grouping
    groups = [-1] * n
    gid = 0
    for i in range(n):
        if groups[i] != -1:
            continue
        q = [i]
        groups[i] = gid
        while q:
            u = q.pop()
            for v in range(n):
                if groups[v] == -1 and _box_gap(pos_boxes[u], pos_boxes[v]) <= 1.0:
                    groups[v] = gid
                    q.append(v)
        gid += 1
    pair_gap: Dict[Tuple[int, int], float] = {}
    gmin = 1e9
    for i in range(n):
        for j in range(i + 1, n):
            gi, gj = groups[i], groups[j]
            if gi == gj:
                continue
            d = _box_gap(pos_boxes[i], pos_boxes[j])
            k = (min(gi, gj), max(gi, gj))
            if d < pair_gap.get(k, 1e9):
                pair_gap[k] = d
            if d < gmin:
                gmin = d

    rayleigh = 0.5 * float(layout.wavelength_nm) / max(float(layout.na), 0.05)
    bias = recipe.edge_bias_nm
    if gmin < 1e8 and bias > 0.0:
        mb = bias
        for i in range(n):
            for j in range(i + 1, n):
                if groups[i] == groups[j]:
                    continue
                pgap = pair_gap.get((min(groups[i], groups[j]), max(groups[i], groups[j])), gmin)
                req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh))
                mb = min(mb, _max_safe_bias_for_pair(pos_boxes[i], pos_boxes[j], req))
        bias = min(bias, round(mb, 2))

    rects: List[RectFeature] = []
    main_pos: List[Tuple[int, Tuple[float, float, float, float]]] = []
    pi = 0
    for idx, r in enumerate(layout.rects):
        w = round(max(min(24.0, r.width), r.width + 2.0 * bias), 2)
        h = round(max(min(24.0, r.height), r.height + 2.0 * bias), 2)
        f = RectFeature(f"main{idx}", r.cx, r.cy, w, h, r.polarity, "main")
        rects.append(f)
        if r.polarity > 0:
            main_pos.append((groups[pi], _rect_box(f)))
            pi += 1

    def _og(px: float, py: float) -> int:
        if not pos_boxes:
            return -1
        return groups[min(range(n), key=lambda i_: _box_gap((px, py, px, py), pos_boxes[i_]))]

    placed: List[Tuple[int, Tuple[float, float, float, float]]] = []

    def _safe(cx, cy, w, h, ogid, ax, ay):
        box = (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)
        if ogid < 0 or gmin >= 1e8:
            return box
        for og, ob in main_pos:
            if og == ogid or box is None:
                continue
            pgap = pair_gap.get((min(ogid, og), max(ogid, og)), gmin)
            box = _clip_box_away_from_obstacle(box, ob, min(pgap * 0.80, max(28.0, 0.65 * rayleigh)), ax, ay)
        for og, ab in placed:
            if og == ogid or box is None:
                continue
            pgap = pair_gap.get((min(ogid, og), max(ogid, og)), gmin)
            box = _clip_box_away_from_obstacle(box, ab, min(pgap * 0.80, max(28.0, 0.65 * rayleigh)), ax, ay)
        if box is not None and not any(_box_gap(box, ob) <= 0.5 for og, ob in main_pos if og == ogid):
            return None
        return box

    if recipe.serif_size_nm >= 12.0 and layout.outer_corners:
        s, off = recipe.serif_size_nm, recipe.serif_offset_nm
        for idx, (cx, cy, sx, sy) in enumerate(layout.outer_corners):
            ogid = _og(cx, cy)
            sb = _safe(cx + sx * (bias + off), cy + sy * (bias + off), s, s, ogid, cx, cy)
            if sb is None:
                continue
            rects.append(RectFeature(f"serif{idx}", round(0.5 * (sb[0] + sb[2]), 2), round(0.5 * (sb[1] + sb[3]), 2), round(sb[2] - sb[0], 2), round(sb[3] - sb[1], 2), 1, "serif"))
            placed.append((ogid, sb))
    if (recipe.hammerhead_ext_nm >= 8.0 or recipe.hammerhead_flare_nm >= 10.0) and layout.line_ends:
        ext, fl = max(0.0, recipe.hammerhead_ext_nm), recipe.hammerhead_flare_nm
        for idx, (ex, ey, direction, span_w) in enumerate(layout.line_ends):
            ogid = _og(ex, ey)
            cw = span_w + 2.0 * (bias + fl)
            cd = ext + max(24.0, min(70.0, span_w * 0.25))
            if direction == "N":
                cx, cy, w, h = ex, ey + bias + ext - cd * 0.5, cw, cd
            elif direction == "S":
                cx, cy, w, h = ex, ey - bias - ext + cd * 0.5, cw, cd
            elif direction == "E":
                cx, cy, w, h = ex + bias + ext - cd * 0.5, ey, cd, cw
            else:
                cx, cy, w, h = ex - bias - ext + cd * 0.5, ey, cd, cw
            sb = _safe(cx, cy, max(24.0, w), max(24.0, h), ogid, ex, ey)
            if sb is None:
                continue
            rects.append(RectFeature(f"hammer{idx}", round(0.5 * (sb[0] + sb[2]), 2), round(0.5 * (sb[1] + sb[3]), 2), round(sb[2] - sb[0], 2), round(sb[3] - sb[1], 2), 1, "hammerhead"))
            placed.append((ogid, sb))
    if recipe.sraf_width_nm >= 12.0 and layout.sraf_slots:
        sw = min(recipe.sraf_width_nm, max(24.0, 0.58 * rayleigh))
        sc = max(28.0, 0.55 * rayleigh)
        for idx, (sx, sy, slot_w, slot_h) in enumerate(layout.sraf_slots):
            if slot_h >= slot_w:
                scx, scy, cw, ch = sx + (1.0 if sx >= 0 else -1.0) * recipe.sraf_shift_nm, sy, sw, slot_h
            else:
                scx, scy, cw, ch = sx, sy + (1.0 if sy >= 0 else -1.0) * recipe.sraf_shift_nm, slot_w, sw
            sbox = (scx - 0.5 * cw, scy - 0.5 * ch, scx + 0.5 * cw, scy + 0.5 * ch)
            if any(_box_gap(sbox, ob) < sc for _, ob in main_pos) or any(_box_gap(sbox, ab) < sc for _, ab in placed):
                continue
            rects.append(RectFeature(f"sraf{idx}", round(scx, 2), round(scy, 2), round(cw, 2), round(ch, 2), 1, "sraf"))
    return rects


def test_g_opc_recipe_omlogm_mrc_speedup_and_equivalence() -> None:
    """409-rect gcd_45nm.gds apply_opc_recipe runs fast (< 35 ms) AND matches brute-force O(M^2) bit-for-bit."""
    gcd_spec, _ = parse_gds_bytes(GCD_45NM_GDS.read_bytes(), name="gcd_45nm")
    assert len(gcd_spec.rects) >= 400, f"Expected >= 400 rects in gcd_45nm.gds, got {len(gcd_spec.rects)}"
    rec = OPCRecipe(
        edge_bias_nm=18.0, serif_size_nm=38.0, serif_offset_nm=10.0,
        hammerhead_ext_nm=26.0, hammerhead_flare_nm=14.0, sraf_width_nm=40.0, sraf_shift_nm=-10.0,
    )
    # Warm up once, then time 5 runs
    fast_out = apply_opc_recipe(gcd_spec, rec, enforce_mrc=True)
    times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        fast_out = apply_opc_recipe(gcd_spec, rec, enforce_mrc=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = sorted(times_ms)[2]
    assert med_ms < 35.0, f"O(M log M) MRC on 409-rect gcd_45nm too slow: {med_ms:.2f} ms"

    # Bit-for-bit equivalence vs O(M^2) reference on gcd_45nm & M1_test4
    for lay in (gcd_spec, _load_iccad("M1_test4")):
        got = apply_opc_recipe(lay, rec, enforce_mrc=True)
        ref = _brute_force_apply_opc(lay, rec)
        assert len(got) == len(ref), f"{lay.name}: rect count mismatch fast={len(got)} vs ref={len(ref)}"
        for a, b in zip(got, ref):
            assert (a.name, a.role, a.polarity, a.cx, a.cy, a.width, a.height) == (
                b.name, b.role, b.polarity, b.cx, b.cy, b.width, b.height
            ), f"{lay.name}: mismatch {a} != {b}"
    print(f"[PASS] (g) O(M log M) MRC on {len(gcd_spec.rects)}-rect gcd_45nm: {med_ms:.2f} ms (< 35 ms), 100% bit-for-bit exact")


# =============================================================================
# (h) metrics.py >= 25 nm EDT Near-Bridge Guard & EUV Safety
# =============================================================================
def test_h_metrics_near_bridge_edt_guard() -> None:
    """Verify NEAR_BRIDGE_MARGIN triggers at 1px (12.5nm), clears at 2px (25nm), EUV 16nm safe, M1_test4 healthy."""
    # 1. Single-net -> None
    single = np.zeros((128, 128), dtype=np.float32)
    single[40:88, 56:72] = 1.0
    m_single = evaluate_lithography(single, single, single, single, single, 1600.0, 24.0, 1)
    assert m_single.min_wafer_clearance_nm is None

    # 2. Two wires separated by 6 px (75 nm target gap on 1600/128 = 12.5 nm/px)
    tgt = np.zeros((128, 128), dtype=np.float32)
    tgt[30:98, 40:56] = 1.0
    tgt[30:98, 62:78] = 1.0
    # 1px clear gap lobe (12.5 nm < 25 nm) -> MUST fire NEAR_BRIDGE_MARGIN!
    w_1px = tgt.copy()
    w_1px[60:68, 56:61] = 1.0  # leaves only col 61 clear -> 1 px = 12.5 nm
    m_1px = evaluate_lithography(tgt, tgt, w_1px, w_1px, w_1px, 1600.0, 24.0, 2)
    assert m_1px.bridging_count == 0 and m_1px.topology_ok
    assert abs(float(m_1px.min_wafer_clearance_nm) - 12.5) < 0.1
    assert any(h.kind == "NEAR_BRIDGE_MARGIN" for h in m_1px.hotspots), f"Expected NEAR_BRIDGE_MARGIN: {m_1px.hotspots}"

    # 2px clear gap (25.0 nm >= 25.0 nm) -> NO NEAR_BRIDGE_MARGIN!
    w_2px = tgt.copy()
    w_2px[60:68, 56:60] = 1.0  # leaves cols 60,61 clear -> 2 px = 25.0 nm
    m_2px = evaluate_lithography(tgt, tgt, w_2px, w_2px, w_2px, 1600.0, 24.0, 2)
    assert abs(float(m_2px.min_wafer_clearance_nm) - 25.0) < 0.1
    assert not any(h.kind == "NEAR_BRIDGE_MARGIN" for h in m_2px.hotspots)
    assert m_1px.composite_score > m_2px.composite_score

    # 3. EUV 16 nm lines with 20 nm gap (256 nm / 128 px = 2 nm/px): clear_spec = min(25, 0.55*20) = 11.0 nm
    euv_t = np.zeros((128, 128), dtype=np.float32)
    euv_t[24:104, 48:56] = 1.0   # 16 nm wide
    euv_t[24:104, 66:74] = 1.0   # 10 px = 20 nm gap
    euv_ok = euv_t.copy()
    euv_ok[50:70, 56:59] = 1.0   # 7 px = 14 nm clear >= 11 nm -> unaffected!
    m_euv_ok = evaluate_lithography(euv_t, euv_t, euv_ok, euv_ok, euv_ok, 256.0, 3.0, 2)
    assert abs(float(m_euv_ok.min_wafer_clearance_nm) - 14.0) < 0.1
    assert not any(h.kind == "NEAR_BRIDGE_MARGIN" for h in m_euv_ok.hotspots)

    euv_tight = euv_t.copy()
    euv_tight[50:70, 56:63] = 1.0  # 3 px = 6 nm clear < 11 nm -> fires!
    m_euv_tight = evaluate_lithography(euv_t, euv_t, euv_tight, euv_tight, euv_tight, 256.0, 3.0, 2)
    assert abs(float(m_euv_tight.min_wafer_clearance_nm) - 6.0) < 0.1
    assert any(h.kind == "NEAR_BRIDGE_MARGIN" for h in m_euv_tight.hotspots)

    # 4. Real M1_test4 13D SMO -> healthy clearance >= 25 nm, 0 bridges!
    m1_4 = _load_iccad("M1_test4")
    eng = LocalOpticalEngine(grid_size=128)
    r4 = run_smo_gwo(m1_4, eng, pack_size=6, iterations=6)
    assert r4.best.metrics.bridging_count == 0 and r4.best.metrics.pinching_count == 0
    assert r4.best.metrics.min_wafer_clearance_nm is not None and r4.best.metrics.min_wafer_clearance_nm >= 25.0
    print(f"[PASS] (h) EDT near-bridge guard (1px=12.5nm fires, 2px=25nm clean, EUV 14nm safe/6nm fires, M1_test4 SMO clr={r4.best.metrics.min_wafer_clearance_nm}nm)")


# =============================================================================
# (i) Native S-Litho Morning Report Preservation + v1->v2 Anchor Auto-Upgrade + Batched SMO
# =============================================================================
def test_i_native_morning_report_v2_anchors_and_batched_smo() -> None:
    """Verify native S-Litho hydration preservation, SKIPPED exclusion, 999 clamp, v1->v2 anchor refresh & batched SMO."""
    # 1. Native S-Litho morning report preservation (NEVER clobbered by local Abbe-Hopkins preview!)
    m1_1 = _load_iccad("M1_test1")
    with tempfile.TemporaryDirectory() as td:
        tmp_batches = Path(td) / "batches"
        tmp_exports = Path(td) / "exports"
        tmp_exports.mkdir(parents=True, exist_ok=True)
        bid = "srv_batch_v66_native"
        ldir = tmp_batches / bid
        ldir.mkdir(parents=True, exist_ok=True)

        spec_doc = {"batch_id": bid, "name": "Campus v6.6 Native", "evaluate_corners": True, "iterations": 4, "layouts": [app_mod._serialize_layout(m1_1)]}
        (ldir / "batch_spec.json").write_text(json.dumps(spec_doc), encoding="utf-8")
        (ldir / "M1_test1_opt.gds").write_bytes(b"MOCK_GDS")
        native_state = {
            "batch_id": bid,
            "name": "Campus v6.6 Native",
            "status": "completed",
            "daemon_version": "6.6.0",
            "runtime_mode": "full_parity",
            "metrics_source": "native_slitho",
            "evaluate_corners": True,
            "elapsed_sec": 42.0,
            "items": [
                {
                    "index": 0, "layout_id": m1_1.id, "layout_name": "M1_test1", "solver": "smo_gwo",
                    "solver_label": "Joint Source-Mask Optimization (13D SMO-GWO)",
                    "runtime_mode": "full_parity", "metrics_source": "native_slitho", "status": "done",
                    "base_score": 61.2, "opt_score": 24.48, "improvement_pct": 60.0,
                    "base_epe_nm": 19.5, "opt_epe_nm": 7.8, "epe_reduction_pct": 60.0,
                    "base_epe_max_nm": 38.0, "opt_epe_max_nm": 14.2,
                    "base_l2_pct": 7.89, "opt_l2_pct": 2.34,
                    "base_pvb_pct": 14.5, "opt_pvb_pct": 7.65,
                    "base_violations": 5, "opt_violations": 0,
                    "bridging_count": 0, "pinching_count": 0, "min_wafer_clearance_nm": 42.5,
                    "mrc_shots": 19, "total_evals": 30, "runtime_sec": 35.0,
                    "best_recipe": {"edge_bias_nm": 8.0, "serif_size_nm": 28.0},
                    "hotspots_after": [], "gds_path": "M1_test1_opt.gds",
                },
                {
                    "index": 1, "layout_id": "empty_clip", "layout_name": "Empty Clip", "solver": "smo_gwo",
                    "runtime_mode": "full_parity", "metrics_source": "native_slitho", "status": "skipped",
                    "error": "Empty layout (0 shapes)", "total_evals": 0, "runtime_sec": 0.0,
                },
                {
                    "index": 2, "layout_id": "washout_clip", "layout_name": "Washout Clip", "solver": "smo_gwo",
                    "runtime_mode": "full_parity", "metrics_source": "native_slitho", "status": "done",
                    "base_score": 999.0, "opt_score": 999.0, "improvement_pct": 0.0,
                    "base_epe_nm": 999.0, "opt_epe_nm": 999.0, "epe_reduction_pct": 0.0,
                    "base_l2_pct": 100.0, "opt_l2_pct": 100.0, "base_pvb_pct": 0.0, "opt_pvb_pct": 0.0,
                    "base_violations": 4, "opt_violations": 4, "mrc_shots": 2, "total_evals": 5, "runtime_sec": 7.0,
                    "best_recipe": {}, "hotspots_after": [],
                },
            ],
        }
        (ldir / "state.json").write_text(json.dumps(native_state), encoding="utf-8")

        orig_bm = app_mod.batch_manager
        orig_bdir = app_mod.BATCHES_DIR
        orig_edir = app_mod.EXPORTS_DIR
        try:
            app_mod.BATCHES_DIR = tmp_batches
            app_mod.EXPORTS_DIR = tmp_exports
            app_mod.batch_manager = BatchManager(tmp_batches, lambda _j: {})
            lb = app_mod._normalize_and_hydrate_pulled_dir(bid, ldir)
            it0 = lb["items"][0]
            # Strictly preserved native S-Litho values (not overwritten by local preview!)
            assert it0["opt_l2_pct"] == 2.34, f"opt_l2_pct clobbered: {it0['opt_l2_pct']}"
            assert it0["opt_pvb_pct"] == 7.65, f"opt_pvb_pct clobbered: {it0['opt_pvb_pct']}"
            assert it0["opt_epe_nm"] == 7.8 and it0["opt_violations"] == 0
            assert it0["min_wafer_clearance_nm"] == 42.5 and it0["mrc_shots"] == 19
            # Check generated morning_report.html
            rep = (ldir / "morning_report.html").read_text(encoding="utf-8")
            assert "Native S-Litho Metrics" in rep
            assert "SKIPPED" in rep and "(1 skipped)" in rep
            assert "(clipped)" in rep, "999.0 sentinel bar was NOT clamped in morning_report.html!"
            assert "42.5 nm" in rep
            # Average gain across 2 done items (60.0% and 0.0%) == 30.0% (SKIPPED excluded, not 20.0%!)
            assert "−30.0%" in rep, "SKIPPED item leaked into mean score drop!"
        finally:
            app_mod.batch_manager = orig_bm
            app_mod.BATCHES_DIR = orig_bdir
            app_mod.EXPORTS_DIR = orig_edir

    # 2. v1 -> v2 custom_layouts.json anchor auto-upgrade (legacy chamfered M1_target10 -> 16 corners / 8 line-ends)
    bw = np.zeros((128, 128), dtype=np.float32)
    for r0 in (46, 56, 66, 76):
        bw[r0 : r0 + 6, 54:74] = 1.0
        bw[r0, 54] = 0.0
        bw[r0, 73] = 0.0
        bw[r0 + 5, 54] = 0.0
    leg_rects = rects_from_binary_mask(bw, 1600.0, max_rects=2000)
    legacy_doc = [{
        "id": "custom_m1_target10_v1",
        "name": "M1_target10 (v1 legacy)",
        "category": "Custom Image",
        "description": "Legacy v1 entry without anchors_version",
        "window_nm": 1600.0,
        "wavelength_nm": 193.0, "na": 1.35, "immersion_index": 1.44,
        "source_type": "dipole_y", "sigma_outer": 0.88, "sigma_inner": 0.52,
        "pole_angle_deg": 48.0, "polarization": "te",
        "dose_nominal": 45.0, "defocus_delta_nm": 80.0, "dose_delta_pct": 8.0, "epe_spec_nm": 24.0,
        "rects": [r.to_dict() for r in leg_rects],
        "outer_corners": [[-100.0, 100.0, -1, 1]] * 8,
        "inner_corners": [],
        "line_ends": [],
        "sraf_slots": [],
    }]
    with tempfile.TemporaryDirectory() as td:
        cf = Path(td) / "custom_layouts.json"
        cf.write_text(json.dumps(legacy_doc), encoding="utf-8")
        orig_cf = app_mod.CUSTOM_LAYOUTS_FILE
        orig_map = dict(app_mod.CUSTOM_LAYOUTS)
        try:
            app_mod.CUSTOM_LAYOUTS_FILE = cf
            app_mod.CUSTOM_LAYOUTS.clear()
            app_mod._load_custom_layouts()
            up = app_mod.CUSTOM_LAYOUTS["custom_m1_target10_v1"]
            assert len(up.outer_corners) == 16, f"Expected 16 upgraded outer corners, got {len(up.outer_corners)}"
            assert len(up.line_ends) == 8, f"Expected 8 upgraded line-ends, got {len(up.line_ends)}"
            persisted = json.loads(cf.read_text(encoding="utf-8"))
            assert persisted[0].get("anchors_version") == 2
        finally:
            app_mod.CUSTOM_LAYOUTS_FILE = orig_cf
            app_mod.CUSTOM_LAYOUTS.clear()
            app_mod.CUSTOM_LAYOUTS.update(orig_map)

    # 3. Sensitive notification keys stripped from preferences
    cleaned = app_mod._strip_sensitive_keys({
        "uiMode": "advanced", "webhook_url": "https://secret", "bot_token": "123:abc",
        "smtp_pass": "pw", "chat_id": "999", "notify_secret": {"x": 1},
    })
    assert list(cleaned.keys()) == ["uiMode"]

    # 4. Verify run_smo_gwo batches candidates_optics in ONE evaluate_batch call per wave on SLithoSSHEngine!
    from backend.engines.slitho_ssh import SLithoSSHEngine
    local_proxy = LocalOpticalEngine(grid_size=64)
    batch_sizes: List[int] = []
    optics_seen: List[int] = []

    class _CountingSLitho(SLithoSSHEngine):
        def __init__(self):
            super().__init__(ssh_manager=None, grid_size=64)
        def evaluate_batch(self, layout, candidates_rects, weights=None, evaluate_corners=True,
                           candidates_optics=None, **kwargs):
            batch_sizes.append(len(candidates_rects))
            optics_seen.append(sum(1 for o in (candidates_optics or []) if o))
            outs = []
            for idx, rects in enumerate(candidates_rects):
                lc = copy.deepcopy(layout)
                if candidates_optics and candidates_optics[idx]:
                    for k, v in candidates_optics[idx].items():
                        if hasattr(lc, k):
                            setattr(lc, k, v)
                outs.append(local_proxy.evaluate_rects(lc, rects, weights=weights))
            return outs

    r_smo_batched = run_smo_gwo(get_layout("isolated_bar"), _CountingSLitho(), pack_size=4, iterations=1)
    assert batch_sizes == [4, 4], f"run_smo_gwo did NOT batch SMO waves on SLithoSSHEngine! batch_sizes={batch_sizes}"
    assert optics_seen == [4, 4], f"run_smo_gwo did NOT pass candidates_optics! optics_seen={optics_seen}"
    assert r_smo_batched.best.metrics.composite_score <= r_smo_batched.baseline.metrics.composite_score

    print("[PASS] (i) Native S-Litho morning report preservation, SKIPPED/999 clamp, v1->v2 anchor upgrade & batched SMO verified")


def run_all() -> None:
    t0 = time.time()
    tests = [
        test_a_anti_fake_gain_over_999_both_modes,
        test_b_empty_layout_skip_and_dedup,
        test_c_mode_a_and_mode_b_multi_solver_and_crash_cleanup,
        test_d_slitho_worker_per_candidate_optics_and_immersion_ordering,
        test_e_server_sync_deploy_notifications_and_ssrf,
        test_f_local_optical_engine_lru_cache_peak_ram,
        test_g_opc_recipe_omlogm_mrc_speedup_and_equivalence,
        test_h_metrics_near_bridge_edt_guard,
        test_i_native_morning_report_v2_anchors_and_batched_smo,
    ]
    passed = 0
    for fn in tests:
        fn()
        passed += 1
    print(f"\nALL {passed}/{len(tests)} v6.6.0 FULL REGRESSION TESTS PASSED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    run_all()
