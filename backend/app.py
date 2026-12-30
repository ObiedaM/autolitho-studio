"""AutoLitho Studio v6.6.0 — FastAPI Backend, Live Streaming Agent, Real GitHub OpenILT & Campus S-Litho."""

from __future__ import annotations

import asyncio
import base64
import copy
import io
import json
import math
import os
import posixpath
import queue
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import ndimage
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .agent.self_improving_agent import (
    PlaybookStore,
    SelfImprovingLithoAgent,
    generate_slitho_script,
    get_active_gemini_key,
    set_runtime_gemini_key,
)
from .batch_runner import BatchManager
from .engines.local_physics import LocalOpticalEngine, SimOutput
from .engines.openilt_bridge import OpenILTEngine
from .engines.slitho_ssh import SLithoSSHEngine
from . import server_sync
from .gds_io import detect_opc_anchors, layout_from_custom_rects, parse_gds_bytes, parse_glp_text, parse_image_bytes
from .gds_writer import write_gds
from .layouts.library import BENCHMARK_LAYOUTS, LayoutSpec, RectFeature, list_layouts, rasterize_rects, recommend_exposure_for_layout
from .live_console import console_bus
from .metrics import safe_pct_reduction
from .optimizers.opc_recipe import (
    OPCRecipe,
    PARAM_BOUNDS,
    _box_gap,
    _clip_box_away_from_obstacle,
    _group_main_rects,
    _max_safe_bias_for_pair,
    _rect_box,
    apply_opc_recipe,
)
from .optimizers.solvers import (
    OptimizationResult,
    OptimizationStep,
    run_adaptive_opc,
    run_gradient_ilt,
    run_gwo_opc,
    run_smo_gwo,
)
from .projects import ProjectStore
from .report_gen import render_html_report
from .ssh_manager import SSHConnectionManager


def _resolve_dirs() -> tuple[Path, Path]:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundle_root = Path(sys._MEIPASS)
        data_root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "AutoLithoStudio"
    else:
        bundle_root = Path(__file__).resolve().parent.parent
        data_root = bundle_root / "data"
    return bundle_root, data_root


BUNDLE_ROOT, DATA_DIR = _resolve_dirs()
FRONTEND_DIR = BUNDLE_ROOT / "frontend"
WORKER_SCRIPT_PATH = BUNDLE_ROOT / "server_worker" / "slitho_worker.py"
OPENILT_RUNNER_PATH = BUNDLE_ROOT / "server_worker" / "openilt_runner.py"
BATCH_DAEMON_PATH = BUNDLE_ROOT / "server_worker" / "batch_daemon.py"
ICCAD_BENCH_DIR = BUNDLE_ROOT / "backend" / "benchmarks" / "ICCAD2013"

RUNS_DIR = DATA_DIR / "runs"
EXPORTS_DIR = DATA_DIR / "exports"
PROJECTS_DIR = DATA_DIR / "projects"
BATCHES_DIR = DATA_DIR / "batches"
CUSTOM_LAYOUTS_FILE = DATA_DIR / "custom_layouts.json"
UI_PREFS_FILE = DATA_DIR / "ui_preferences.json"

for _d in (DATA_DIR, RUNS_DIR, EXPORTS_DIR, PROJECTS_DIR, BATCHES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ssh_manager = SSHConnectionManager(DATA_DIR / "ssh_profile.json", WORKER_SCRIPT_PATH, OPENILT_RUNNER_PATH)
local_engine = LocalOpticalEngine(grid_size=128)
slitho_engine = SLithoSSHEngine(ssh_manager=ssh_manager, grid_size=128)
openilt_engine = OpenILTEngine(runner_script=OPENILT_RUNNER_PATH, ssh_manager=ssh_manager, grid_size=128)
playbook_store = PlaybookStore(DATA_DIR / "playbook.json")
litho_agent = SelfImprovingLithoAgent(playbook_store)
project_store = ProjectStore(PROJECTS_DIR)

console_bus.emit("SYSTEM", "AutoLitho Studio v6.6.0 initialized (SHA-256 Server Sync · Multi-Algo Detached Cockpit · Native S-Litho Hydration · Wafer Clearance Guard).", level="ok")

CUSTOM_LAYOUTS: Dict[str, LayoutSpec] = {}
_CUSTOM_LAYOUTS_LOCK = threading.RLock()
_PREFS_LOCK = threading.Lock()
LATEST_SIM_STATE: Dict[str, Any] = {"sim": None, "baseline": None, "window_nm": 3200.0, "dose_nominal": 45.0}

CURRENT_ANCHORS_VERSION = 2
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$", re.IGNORECASE)
_SENSITIVE_PREF_KEYS = (
    "password", "api_key", "gemini_key", "secret", "token", "passphrase",
    "webhook", "bot_token", "smtp_pass", "chat_id", "notify_secret",
)


def _safe_token(value: str, label: str = "identifier") -> str:
    val = (value or "").strip()
    if not _SAFE_TOKEN_RE.fullmatch(val):
        raise HTTPException(status_code=400, detail=f"Invalid {label}.")
    return val


def _strip_sensitive_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_sensitive_keys(v)
            for k, v in obj.items()
            if not any(s in str(k).lower() for s in _SENSITIVE_PREF_KEYS)
        }
    if isinstance(obj, list):
        return [_strip_sensitive_keys(x) for x in obj]
    return obj


def _serialize_layout(spec: LayoutSpec) -> Dict[str, Any]:
    return {
        "id": spec.id,
        "name": spec.name,
        "category": spec.category,
        "description": spec.description,
        "window_nm": spec.window_nm,
        "wavelength_nm": spec.wavelength_nm,
        "na": spec.na,
        "dose_nominal": spec.dose_nominal,
        "defocus_delta_nm": spec.defocus_delta_nm,
        "dose_delta_pct": spec.dose_delta_pct,
        "epe_spec_nm": spec.epe_spec_nm,
        "source_type": spec.source_type,
        "sigma_outer": spec.sigma_outer,
        "sigma_inner": spec.sigma_inner,
        "pole_angle_deg": spec.pole_angle_deg,
        "source_rotation_deg": spec.source_rotation_deg,
        "polarization": spec.polarization,
        "immersion_index": spec.immersion_index,
        "rects": [r.to_dict() for r in spec.rects],
        "tags": spec.tags,
        "outer_corners": [list(c) for c in spec.outer_corners],
        "inner_corners": [list(c) for c in spec.inner_corners],
        "line_ends": [list(le) for le in spec.line_ends],
        "sraf_slots": [list(s) for s in spec.sraf_slots],
        "anchors_version": CURRENT_ANCHORS_VERSION,
    }


def _deserialize_layout(d: Dict[str, Any]) -> LayoutSpec:
    raw_id = str(d.get("id", "custom"))
    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_id).strip("_")[:64] or f"custom_{uuid.uuid4().hex[:6]}"
    return LayoutSpec(
        id=safe_id,
        name=str(d["name"]),
        category=str(d.get("category", "Custom Layout")),
        description=str(d.get("description", "")),
        window_nm=float(d.get("window_nm", 3200.0)),
        wavelength_nm=float(d.get("wavelength_nm", 405.0)),
        na=float(d.get("na", 0.40)),
        dose_nominal=float(d.get("dose_nominal", 45.0)),
        defocus_delta_nm=float(d.get("defocus_delta_nm", 250.0)),
        dose_delta_pct=float(d.get("dose_delta_pct", 8.0)),
        epe_spec_nm=float(d.get("epe_spec_nm", 45.0)),
        source_type=str(d.get("source_type", "conventional")),
        sigma_outer=float(d.get("sigma_outer", 0.65)),
        sigma_inner=float(d.get("sigma_inner", 0.35)),
        pole_angle_deg=float(d.get("pole_angle_deg", 45.0)),
        source_rotation_deg=float(d.get("source_rotation_deg", 0.0)),
        polarization=str(d.get("polarization", "unpolarized")),
        immersion_index=float(d.get("immersion_index", 1.0)),
        rects=[RectFeature(**r) for r in d.get("rects", [])],
        tags=list(d.get("tags", ["custom"])),
        outer_corners=[tuple(c) for c in d.get("outer_corners", [])],
        inner_corners=[tuple(c) for c in d.get("inner_corners", [])],
        line_ends=[tuple(le) for le in d.get("line_ends", [])],
        sraf_slots=[tuple(s) for s in d.get("sraf_slots", [])],
    )


def _refresh_spec_anchors_if_needed(spec: LayoutSpec, raw_dict: Dict[str, Any]) -> bool:
    """Refresh outer_corners, inner_corners & line_ends for pre-v6.6 saved custom layouts (anchors_version < 2)."""
    ver = int(raw_dict.get("anchors_version") or 0)
    if ver >= CURRENT_ANCHORS_VERSION:
        return False
    if not spec.rects or not any(int(getattr(r, "polarity", 1)) > 0 for r in spec.rects):
        return False
    try:
        grid = rasterize_rects(spec.rects, float(spec.window_nm), grid_size=128)
        outer_c, inner_c, line_ends, sraf_slots = detect_opc_anchors(grid, float(spec.window_nm))
        spec.outer_corners = outer_c
        spec.inner_corners = inner_c
        spec.line_ends = line_ends
        if sraf_slots or not spec.sraf_slots:
            spec.sraf_slots = sraf_slots
        return True
    except Exception:
        return False


def _load_custom_layouts() -> None:
    if not CUSTOM_LAYOUTS_FILE.exists():
        return
    upgraded = 0
    try:
        with _CUSTOM_LAYOUTS_LOCK:
            for d in json.loads(CUSTOM_LAYOUTS_FILE.read_text(encoding="utf-8")):
                spec = _deserialize_layout(d)
                if _refresh_spec_anchors_if_needed(spec, d):
                    upgraded += 1
                CUSTOM_LAYOUTS[spec.id] = spec
        if upgraded > 0:
            _save_custom_layouts()
            console_bus.emit(
                "DATA",
                f"Auto-upgraded v6.6 OPC anchors (thin-bar corners + hammerhead line-ends) for {upgraded} saved custom layout(s).",
                level="ok",
            )
    except Exception:
        pass


def _save_custom_layouts() -> None:
    with _CUSTOM_LAYOUTS_LOCK:
        payload = json.dumps([_serialize_layout(s) for s in CUSTOM_LAYOUTS.values()], indent=2)
        CUSTOM_LAYOUTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CUSTOM_LAYOUTS_FILE.with_suffix(".json.tmp")
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(CUSTOM_LAYOUTS_FILE)
        except OSError:
            CUSTOM_LAYOUTS_FILE.write_text(payload, encoding="utf-8")


_load_custom_layouts()

_OPTICS_BOUNDS: Dict[str, tuple[float, float]] = {
    "wavelength_nm": (1.0, 2000.0),
    "na": (0.05, 2.0),
    "dose_nominal": (1.0, 1000.0),
    "defocus_delta_nm": (0.0, 5000.0),
    "dose_delta_pct": (0.0, 50.0),
    "epe_spec_nm": (0.5, 2000.0),
    "window_nm": (50.0, 20000.0),
    "sigma_outer": (0.05, 0.99),
    "sigma_inner": (0.0, 0.95),
    "pole_angle_deg": (5.0, 180.0),
    "source_rotation_deg": (-360.0, 360.0),
    "immersion_index": (1.0, 2.5),
}


def resolve_layout(layout_id: str, optics_override: Optional[Dict[str, Any]] = None) -> LayoutSpec:
    with _CUSTOM_LAYOUTS_LOCK:
        base = CUSTOM_LAYOUTS.get(layout_id) or BENCHMARK_LAYOUTS.get(layout_id)
    if base is None:
        raise KeyError(f"Unknown layout_id '{layout_id}'")
    spec = copy.deepcopy(base)
    if optics_override:
        for field_name, (lo, hi) in _OPTICS_BOUNDS.items():
            if field_name in optics_override and optics_override[field_name] is not None:
                try:
                    val = float(optics_override[field_name])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val):
                    setattr(spec, field_name, max(lo, min(hi, val)))
        for str_field in ("source_type", "polarization"):
            if str_field in optics_override and optics_override[str_field]:
                setattr(spec, str_field, str(optics_override[str_field]))
    return spec


def all_layout_summaries() -> List[Dict[str, Any]]:
    with _CUSTOM_LAYOUTS_LOCK:
        customs = [{**spec.to_summary(), "is_custom": True} for spec in CUSTOM_LAYOUTS.values()]
    builtins = [{**d, "is_custom": False} for d in list_layouts()]
    return customs + builtins


app = FastAPI(title="AutoLitho Studio", version="6.6.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------- Silicon Panel Rendering --------------------

def _encode_png(rgb: np.ndarray) -> str:
    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize((384, 384), resample=Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_panels(sim: SimOutput) -> Dict[str, str]:
    h, w = sim.target.shape
    t = sim.target >= 0.5
    m = sim.mask >= 0.5
    wn = sim.wafer_nom >= 0.5
    pvb = np.abs((sim.wafer_max >= 0.5).astype(np.int8) - (sim.wafer_min >= 0.5).astype(np.int8)) > 0
    t_edge = t & ~(np.roll(t, 1, 0) & np.roll(t, -1, 0) & np.roll(t, 1, 1) & np.roll(t, -1, 1))
    bg = [12, 12, 14]

    img_t = np.full((h, w, 3), bg, dtype=np.uint8)
    img_t[t] = [125, 179, 219]
    img_t[t_edge] = [212, 232, 248]

    img_m = np.full((h, w, 3), bg, dtype=np.uint8)
    img_m[m & t] = [161, 161, 170]
    img_m[m & (~t)] = [229, 160, 13]
    img_m[(~m) & t] = [225, 68, 86]

    a_norm = np.clip(sim.aerial_nom / max(float(np.percentile(sim.aerial_nom, 98)), 0.8), 0.0, 1.0)
    lum = (14 + 54 * a_norm).astype(np.uint8)
    img_w = np.stack([lum, lum, np.clip(lum.astype(np.int16) + 6, 0, 255).astype(np.uint8)], axis=-1)
    img_w[wn] = [34, 178, 108]
    img_w[t_edge] = [244, 244, 245]

    img_e = np.full((h, w, 3), bg, dtype=np.uint8)
    img_e[t & wn] = [29, 52, 42]
    img_e[pvb] = [74, 144, 194]
    img_e[t & (~wn)] = [225, 68, 86]
    img_e[(~t) & wn] = [229, 160, 13]
    img_e[t_edge] = [228, 228, 231]

    return {
        "target_png": _encode_png(img_t),
        "mask_png": _encode_png(img_m),
        "wafer_png": _encode_png(img_w),
        "error_png": _encode_png(img_e),
    }


def _playbook_summary() -> Dict[str, Any]:
    st = playbook_store.load()
    return {
        "champion_generation": st.get("champion_generation", 0),
        "active_policy": st.get("active_policy", {}),
        "learned_layouts": len(st.get("recipes_by_layout", {})),
        "recipes_by_layout": st.get("recipes_by_layout", {}),
        "total_simulations": st.get("total_simulations", 0),
        "generations": st.get("generations", [])[-15:],
    }


def _render_lab_report_html(payload: Dict[str, Any]) -> str:
    """Render publication Lab Report HTML augmented with v6.6.0 banner & min_wafer_clearance_nm badge."""
    doc = render_html_report(payload)
    doc = doc.replace("AUTOLITHO STUDIO v6.5.0", "AUTOLITHO STUDIO v6.6.0")
    om = payload.get("best_metrics") or {}
    clr = om.get("min_wafer_clearance_nm")
    if clr is not None:
        try:
            clr_f = float(clr)
            clr_cls = "err" if clr_f <= 0.0 else ("rev" if clr_f < 25.0 else "ok")
            clr_badge = f" <span class='badge {clr_cls}' style='margin-left:6px;'>Min Wafer Clearance: {clr_f:.1f} nm</span>"
            marker = '<div style="margin-top:6px;">'
            pos = doc.find(marker)
            if pos != -1:
                end_div = doc.find("</div>", pos)
                if end_div != -1:
                    doc = doc[:end_div] + clr_badge + doc[end_div:]
        except (TypeError, ValueError):
            pass
    return doc


def _pack_opt_result(layout: LayoutSpec, res: OptimizationResult) -> Dict[str, Any]:
    safe_lid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(layout.id or "run")).strip("_")[:64] or "run"
    run_id = f"{safe_lid}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    gds_path = EXPORTS_DIR / f"{run_id}.gds"
    write_gds(gds_path, res.best.mask_rects, target_rects=layout.rects)
    script_txt = generate_slitho_script(layout, [r.to_dict() for r in res.best.mask_rects])
    script_path = EXPORTS_DIR / f"{run_id}_verify_slitho.py"
    script_path.write_text(script_txt, encoding="utf-8")

    payload = {
        "run_id": run_id,
        "layout": layout.to_summary(),
        "optimizer": res.optimizer,
        "engine_name": res.engine_name,
        "total_evals": res.total_evals,
        "total_sec": res.total_sec,
        "improvement_pct": res.improvement_pct,
        "epe_reduction_pct": res.epe_reduction_pct,
        "pvband_reduction_pct": res.pvband_reduction_pct,
        "baseline_metrics": res.baseline.metrics.to_dict(),
        "best_metrics": res.best.metrics.to_dict(),
        "best_recipe": res.best_recipe,
        "mask_rects": [r.to_dict() for r in res.best.mask_rects],
        "baseline_panels": _render_panels(res.baseline),
        "best_panels": _render_panels(res.best),
        "history": [s.to_dict() for s in res.history],
        "server_proof": slitho_engine.last_wire_proof.get("server_proof") if ("S-Litho" in res.engine_name and slitho_engine.last_wire_proof) else None,
        "wire_proof": slitho_engine.last_wire_proof if ("S-Litho" in res.engine_name and slitho_engine.last_wire_proof) else None,
        "exports": {
            "gds_url": f"/api/export/{run_id}/gds",
            "script_url": f"/api/export/{run_id}/slitho_script",
            "report_url": f"/api/export/{run_id}/report",
        },
        "playbook_summary": _playbook_summary(),
    }
    report_path = EXPORTS_DIR / f"{run_id}_report.html"
    report_path.write_text(_render_lab_report_html(payload), encoding="utf-8")
    (RUNS_DIR / f"{run_id}.json").write_text(
        json.dumps({k: v for k, v in payload.items() if "panels" not in k}, indent=2),
        encoding="utf-8",
    )
    LATEST_SIM_STATE["sim"] = res.best
    LATEST_SIM_STATE["baseline"] = res.baseline
    LATEST_SIM_STATE["window_nm"] = layout.window_nm
    LATEST_SIM_STATE["dose_nominal"] = float(layout.dose_nominal)
    return payload


def _select_engine(engine_mode: str, template_slo: Optional[str] = None):
    if engine_mode == "slitho":
        slitho_engine.template_slo = template_slo or slitho_engine.template_slo
        return slitho_engine
    return local_engine


# -------------------- Schemas --------------------

class SSHConfigureRequest(BaseModel):
    host: str = ""
    port: int = 22
    username: str = ""
    auth_method: str = "password"
    password: Optional[str] = None
    key_path: Optional[str] = None
    slitho_python: Optional[str] = None
    omp_threads: int = 8
    resolution_xy_nm: float = 40.0


class OpticsOverride(BaseModel):
    wavelength_nm: Optional[float] = None
    na: Optional[float] = None
    dose_nominal: Optional[float] = None
    defocus_delta_nm: Optional[float] = None
    dose_delta_pct: Optional[float] = None
    epe_spec_nm: Optional[float] = None
    window_nm: Optional[float] = None
    template_slo: Optional[str] = None
    source_type: Optional[str] = None
    sigma_outer: Optional[float] = None
    sigma_inner: Optional[float] = None
    pole_angle_deg: Optional[float] = None
    source_rotation_deg: Optional[float] = None
    polarization: Optional[str] = None
    immersion_index: Optional[float] = None


class ServerSyncRequest(BaseModel):
    force: bool = False
    bootstrap_venv: bool = False


class PullAllBatchesRequest(BaseModel):
    include_running: bool = False
    force: bool = False


class BatchStartRequest(BaseModel):
    name: str = "Overnight Mask Run"
    layout_ids: List[str] = Field(default_factory=lambda: ["isolated_bar", "h_bar_pullback", "l_bend_elbow", "t_junction"])
    solvers: List[str] = Field(default_factory=lambda: ["agentic_opc"])
    engine_mode: str = "local"
    iterations: int = 4
    pack_size: int = 6
    max_hours: float = 8.0
    use_playbook: bool = True
    auto_exposure_per_mask: bool = False
    evaluate_corners: bool = True
    optics: Optional[OpticsOverride] = None
    notify: Optional[Dict[str, Any]] = None


class EngineBenchmarkRequest(BaseModel):
    layout_ids: List[str] = Field(default_factory=lambda: ["isolated_bar", "h_bar_pullback", "l_bend_elbow", "t_junction"])
    optics: Optional[OpticsOverride] = None


class SimulateRequest(BaseModel):
    layout_id: str = "h_bar_pullback"
    engine_mode: str = "local"
    recipe: Dict[str, float] = Field(default_factory=dict)
    optics: Optional[OpticsOverride] = None
    generate_exports: bool = False


class OptimizeRequest(BaseModel):
    layout_id: str = "h_bar_pullback"
    engine_mode: str = "local"
    solver: str = "agentic_opc"
    iterations: int = 5
    pack_size: int = 6
    use_playbook: bool = True
    slitho_signoff: bool = False
    optics: Optional[OpticsOverride] = None


class CompactRunRequest(BaseModel):
    layout_id: str = "h_bar_pullback"
    run_slitho: bool = True
    run_openilt: bool = True
    run_local: bool = False
    slitho_iterations: int = 3
    openilt_iterations: int = 10
    openilt_prefer_remote: bool = False
    optics: Optional[OpticsOverride] = None


class GuiHandoffRequest(BaseModel):
    layout_id: str = "h_bar_pullback"
    recipe: Dict[str, float] = Field(default_factory=dict)
    optics: Optional[OpticsOverride] = None


class SelfImproveRequest(BaseModel):
    engine_mode: str = "local"
    layout_ids: List[str] = Field(default_factory=lambda: ["isolated_bar", "h_bar_pullback", "l_bend_elbow", "contact_array_2x2"])
    num_generations: int = 3
    iters_per_layout: int = 3


class CustomCanvasLayoutRequest(BaseModel):
    name: str = "Custom Drawn Mask"
    rects: List[Dict[str, Any]]
    window_nm: float = 3200.0
    wavelength_nm: float = 405.0
    na: float = 0.40
    dose_nominal: float = 45.0
    defocus_delta_nm: float = 250.0
    dose_delta_pct: float = 8.0
    epe_spec_nm: float = 45.0
    immersion_index: float = 1.0
    source_type: str = "conventional"


class ProjectSaveRequest(BaseModel):
    name: str
    notes: str = ""
    layout_id: str
    engine_mode: str = "local"
    optics: Dict[str, Any] = Field(default_factory=dict)
    recipe: Dict[str, Any] = Field(default_factory=dict)
    best_metrics: Dict[str, Any] = Field(default_factory=dict)
    history: List[Dict[str, Any]] = Field(default_factory=list)


# -------------------- Live Terminal / Console SSE --------------------

@app.get("/api/console/recent")
def api_console_recent() -> Dict[str, Any]:
    return {"lines": console_bus.recent(150)}


@app.post("/api/console/clear")
def api_console_clear() -> Dict[str, Any]:
    console_bus.clear()
    return {"ok": True}


@app.get("/api/console/stream")
def api_console_stream():
    def _gen():
        for entry in console_bus.subscribe():
            if entry["channel"] == "KEEPALIVE":
                yield ": keepalive\n\n"
            else:
                yield f"data: {json.dumps(entry)}\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")


# -------------------- Health, Update Check, SSH & Security Watchdog --------------------

APP_VERSION = "6.6.0"
GITHUB_RELEASES_API = "https://api.github.com/repos/ObiedaM/autolitho-studio/releases/latest"
GITHUB_RELEASES_URL = "https://github.com/ObiedaM/autolitho-studio/releases/latest"
_UPDATE_CACHE_LOCK = threading.Lock()
_UPDATE_CACHE: Dict[str, Any] = {"ts": 0.0, "payload": None}


def _parse_semver(tag: str) -> Tuple[int, int, int]:
    """Parse semantic version tags like 'v6.5.0', '6.6.1', 'v7.0.0-beta' safely."""
    clean = str(tag or "").strip().lstrip("vV")
    clean = clean.split("-", 1)[0].split("+", 1)[0]
    parts = re.findall(r"\d+", clean)
    nums = [int(p) for p in parts[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def _safe_github_release_url(url: str) -> str:
    u = str(url or "").strip()
    if u.startswith("https://github.com/ObiedaM/autolitho-studio/releases"):
        return u
    return GITHUB_RELEASES_URL


def check_github_latest_release(force: bool = False, timeout_sec: float = 3.0) -> Dict[str, Any]:
    """Check GitHub Releases for a newer AutoLitho Studio version (cached 1h, silent when offline)."""
    import urllib.request

    now = time.time()
    with _UPDATE_CACHE_LOCK:
        cached = _UPDATE_CACHE.get("payload")
        if (not force) and cached is not None and (now - float(_UPDATE_CACHE.get("ts", 0.0))) < 3600.0:
            return dict(cached)

    result: Dict[str, Any] = {
        "ok": True,
        "current_version": APP_VERSION,
        "latest_version": None,
        "update_available": False,
        "release_url": GITHUB_RELEASES_URL,
        "release_name": "",
        "offline": True,
    }
    try:
        req = urllib.request.Request(
            GITHUB_RELEASES_API,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": f"AutoLitho-Studio/{APP_VERSION}",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status == 200:
                data = json.loads(resp.read(262_144).decode("utf-8", errors="replace"))
                tag = str(data.get("tag_name") or "").strip()
                if tag:
                    latest_clean = tag.lstrip("vV")
                    cur_t = _parse_semver(APP_VERSION)
                    lat_t = _parse_semver(tag)
                    result = {
                        "ok": True,
                        "current_version": APP_VERSION,
                        "latest_version": latest_clean,
                        "update_available": lat_t > cur_t,
                        "release_url": _safe_github_release_url(data.get("html_url", "")),
                        "release_name": str(data.get("name") or f"v{latest_clean}")[:120],
                        "offline": False,
                    }
    except Exception:
        # Offline / firewalled / rate-limited: fail silently so offline mode never shows errors
        pass

    with _UPDATE_CACHE_LOCK:
        _UPDATE_CACHE["ts"] = now
        _UPDATE_CACHE["payload"] = dict(result)
    return result


@app.get("/api/update-check")
def api_update_check(force: int = 0) -> Dict[str, Any]:
    return check_github_latest_release(force=bool(force))


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": APP_VERSION,
        "local_engine": local_engine.name,
        "openilt": openilt_engine.status(),
        "gemini_api_configured": bool(get_active_gemini_key()),
        "agent_mode": "Gemini 2.5 Flash LLM + Physics Policy" if get_active_gemini_key() else "Deterministic Physics Diagnostic Agent (Offline)",
        "ssh": ssh_manager.get_public_config(),
        "playbook": _playbook_summary(),
    }


class LLMKeyRequest(BaseModel):
    api_key: str = ""


@app.post("/api/agent/llm-config")
def api_agent_llm_config(req: LLMKeyRequest) -> Dict[str, Any]:
    active = set_runtime_gemini_key(req.api_key)
    mode = "Gemini 2.5 Flash LLM + Physics Policy" if active else "Deterministic Physics Diagnostic Agent (Offline)"
    console_bus.emit("AGENT", f"Agent reasoning mode updated -> {mode}", level="ok")
    return {"gemini_api_configured": active, "agent_mode": mode}


# -------------------- ICCAD 2013 Real Benchmarks --------------------

@app.get("/api/benchmarks/iccad2013")
def api_list_iccad2013() -> Dict[str, Any]:
    def _nat_key(p: Path):
        return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", p.stem)]

    files = sorted(ICCAD_BENCH_DIR.glob("*.glp"), key=_nat_key) if ICCAD_BENCH_DIR.exists() else []
    return {
        "benchmarks": [
            {"file": fp.name, "name": fp.stem, "size_bytes": fp.stat().st_size}
            for fp in files
        ]
    }


class LoadICCADRequest(BaseModel):
    file: str = "M1_test1.glp"
    window_nm: float = 3200.0


@app.post("/api/benchmarks/iccad2013/load")
def api_load_iccad2013(req: LoadICCADRequest) -> Dict[str, Any]:
    safe_name = Path(req.file or "").name
    if not safe_name or not safe_name.lower().endswith(".glp") or "/" in req.file or "\\" in req.file or ".." in req.file:
        raise HTTPException(status_code=400, detail="Invalid ICCAD2013 benchmark filename.")
    fp = (ICCAD_BENCH_DIR / safe_name).resolve()
    if not fp.is_relative_to(ICCAD_BENCH_DIR.resolve()) or not fp.is_file():
        raise HTTPException(status_code=404, detail=f"ICCAD2013 benchmark '{safe_name}' not found.")
    spec, meta = parse_glp_text(fp.read_text(encoding="utf-8"), name=fp.stem, window_nm=req.window_nm)
    rec = recommend_exposure_for_layout(spec)
    spec.wavelength_nm = float(rec["wavelength_nm"])
    spec.na = float(rec["na"])
    spec.immersion_index = float(rec["immersion_index"])
    spec.source_type = str(rec["source_type"])
    spec.sigma_outer = float(rec["sigma_outer"])
    spec.sigma_inner = float(rec["sigma_inner"])
    spec.pole_angle_deg = float(rec["pole_angle_deg"])
    spec.source_rotation_deg = float(rec["source_rotation_deg"])
    spec.polarization = str(rec["polarization"])
    spec.dose_nominal = float(rec["dose_nominal"])
    spec.defocus_delta_nm = float(rec["defocus_delta_nm"])
    spec.dose_delta_pct = float(rec["dose_delta_pct"])
    with _CUSTOM_LAYOUTS_LOCK:
        CUSTOM_LAYOUTS[spec.id] = spec
    _save_custom_layouts()
    console_bus.emit("DATA", f"Loaded published ICCAD2013 benchmark {fp.stem} ({meta['source_polygons']} polygons -> {meta['rect_count']} rects; auto-matched {rec['scanner_node']} {rec['source_type']})", level="ok")
    return {"ok": True, "layout": {**spec.to_summary(), "is_custom": True}, "meta": meta, "layouts": all_layout_summaries()}


# -------------------- Experimental: Live Wire Proof, Interactive SSH Terminal & Physical X11 GUI --------------------

@app.post("/api/experimental/wire-proof")
def api_experimental_wire_proof(req: GuiHandoffRequest) -> Dict[str, Any]:
    """Execute one real Synopsys S-Litho roundtrip and return full wire-level proof (PID, license keys, raw contours, saved .slo)."""
    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else None
    template_slo = opt_dict.pop("template_slo", None) if opt_dict else None
    try:
        layout = resolve_layout(req.layout_id, opt_dict)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    recipe = OPCRecipe.from_dict(req.recipe) if req.recipe else OPCRecipe()
    rects = apply_opc_recipe(layout, recipe)

    remote_slo = "~/autolitho/jobs/live_proof.slo"
    try:
        sim = slitho_engine.evaluate_batch(
            layout,
            [rects],
            evaluate_corners=True,
            template_slo=template_slo,
            save_slo_path=remote_slo,
        )[0]
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return {
        "ok": True,
        "wire_proof": slitho_engine.last_wire_proof,
        "metrics": sim.metrics.to_dict(),
        "panels": _render_panels(sim),
    }


def _check_local_x11_server() -> bool:
    """Check if an X11 display server (MobaXterm X server or VcXsrv) is listening on localhost:6000."""
    try:
        with socket.create_connection(("127.0.0.1", 6000), timeout=0.4):
            return True
    except OSError:
        return False


@app.post("/api/experimental/launch-gui")
def api_experimental_launch_gui(req: GuiHandoffRequest) -> Dict[str, Any]:
    """Save the active mask into a real .slo project on the server and launch the PHYSICAL Synopsys S-Litho Qt GUI over X11."""
    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else None
    template_slo = opt_dict.pop("template_slo", None) if opt_dict else None
    try:
        layout = resolve_layout(req.layout_id, opt_dict)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    recipe = OPCRecipe.from_dict(req.recipe) if req.recipe else OPCRecipe()
    rects = apply_opc_recipe(layout, recipe)

    prof = ssh_manager.profile
    remote_slo = "~/autolitho/jobs/gui_preview.slo"

    # Step 1: Run a quick headless S-Litho pass to build & save a genuine .slo project with the active mask + optics
    console_bus.emit("S-LITHO", f"Preparing physical GUI project {remote_slo} ({len(rects)} mask rects)...")
    try:
        slitho_engine.evaluate_batch(
            layout,
            [rects],
            evaluate_corners=False,
            template_slo=template_slo,
            save_slo_path=remote_slo,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not save .slo on server before GUI launch: {exc}")

    saved_slo_actual = (
        (slitho_engine.last_wire_proof or {}).get("server_proof", {}).get("saved_slo")
        or remote_slo
    )
    if str(saved_slo_actual).startswith("error:"):
        saved_slo_actual = remote_slo
    slitho_bin = posixpath.join(posixpath.dirname(prof.slitho_python), "slitho")
    slo_arg = (
        f'"$HOME/"{shlex.quote(saved_slo_actual[2:])}'
        if str(saved_slo_actual).startswith("~/")
        else shlex.quote(str(saved_slo_actual))
    )
    gui_cmd = f"{shlex.quote(slitho_bin)} --verbose --adapt-omp {min(int(prof.omp_threads), 8)} {slo_arg}"
    x11_active = _check_local_x11_server()

    launched_direct = False
    launch_note = ""
    if x11_active and prof.auth_method == "key":
        try:
            if (
                not prof.host or not prof.username
                or prof.host.startswith("-") or prof.username.startswith("-")
                or any(c.isspace() for c in prof.host) or any(c.isspace() for c in prof.username)
            ):
                raise ValueError("Invalid SSH host or username for direct X11 launch.")
            env = os.environ.copy()
            env["DISPLAY"] = "127.0.0.1:0.0"
            ssh_cmd = [
                "ssh", "-Y", "-o", "BatchMode=yes",
                "-i", os.path.expanduser(prof.key_path),
                "-p", str(prof.port),
                "--",
                f"{prof.username}@{prof.host}",
                gui_cmd,
            ]
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                ssh_cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
            )

            def _stream_gui_logs(p: subprocess.Popen):
                try:
                    assert p.stdout is not None
                    for line in p.stdout:
                        clean = line.strip()
                        if clean:
                            console_bus.emit("S-LITHO", f"[GUI] {clean}")
                    rc = p.wait()
                    console_bus.emit("S-LITHO", f"[GUI] Synopsys S-Litho window closed (exit code {rc}) — license released.", level="ok")
                except Exception as exc_inner:
                    console_bus.emit("S-LITHO", f"[GUI] Stream ended: {exc_inner}", level="warn")

            threading.Thread(target=_stream_gui_logs, args=(proc,), daemon=True).start()
            launched_direct = True
            launch_note = (
                f"Saved {saved_slo_actual} and launched physical Synopsys S-Litho Qt GUI over X11 (Moba/X)! "
                f"Allow ~8-10 seconds for the Qt window to appear on your desktop; watch live startup logs in the Terminal."
            )
            console_bus.emit("S-LITHO", launch_note, level="ok")
        except Exception as exc:
            launch_note = f"Auto-launch fallback ({exc}). Paste command into MobaXterm."
    elif not x11_active:
        launch_note = "Saved .slo on server, but no local X11 display server detected on port 6000. Open MobaXterm (keep its X server icon green) and click Launch again."
        console_bus.emit("S-LITHO", launch_note, level="warn")
    else:
        launch_note = f"Saved {saved_slo_actual}! Since password auth is active, paste this 1-line command into MobaXterm X11."

    return {
        "ok": True,
        "x11_server_detected": x11_active,
        "launched_direct": launched_direct,
        "note": launch_note,
        "remote_slo": saved_slo_actual,
        "mobaxterm_command": gui_cmd,
        "wire_proof": slitho_engine.last_wire_proof,
    }


@app.websocket("/ws/ssh-terminal")
async def ws_ssh_terminal(ws: WebSocket):
    """Real interactive Linux PTY terminal on the remote SSH server over Paramiko invoke_shell()."""
    origin = (ws.headers.get("origin") or "").strip()
    if origin and not _LOCAL_ORIGIN_RE.fullmatch(origin):
        await ws.close(code=1008)
        return
    await ws.accept()
    client = None
    channel = None
    stop_evt = threading.Event()
    loop = asyncio.get_running_loop()

    try:
        client = await asyncio.to_thread(ssh_manager._open_client, 10.0)
        channel = await asyncio.to_thread(client.invoke_shell, "vt100", 120, 28)
        channel.settimeout(0.2)
        await ws.send_text(
            f"\r\n[AutoLitho Interactive SSH PTY] Connected to {ssh_manager.profile.username}@{ssh_manager.profile.host}:{ssh_manager.profile.port}\r\n"
            f"[Tip] Try: hostname | ls ~/autolitho/jobs | ps -u {ssh_manager.profile.username} | /opt/synopsys/slitho/Y-2026.06/bin/slitho -v\r\n\r\n"
        )

        def _read_remote():
            while not stop_evt.is_set() and channel is not None and not channel.closed:
                try:
                    if channel.recv_ready():
                        chunk = channel.recv(4096).decode("utf-8", errors="replace")
                        if chunk:
                            asyncio.run_coroutine_threadsafe(ws.send_text(chunk), loop)
                    else:
                        time.sleep(0.04)
                except Exception:
                    break

        t_reader = threading.Thread(target=_read_remote, daemon=True)
        t_reader.start()

        while True:
            data = await ws.receive_text()
            if channel is not None and not channel.closed:
                await asyncio.to_thread(channel.send, data)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_text(f"\r\n[SSH Terminal Error] {exc}\r\n")
        except Exception:
            pass
    finally:
        stop_evt.set()
        try:
            if channel is not None:
                channel.close()
        except Exception:
            pass
        try:
            if client is not None:
                client.close()
        except Exception:
            pass


@app.get("/api/openilt/status")
def api_openilt_status() -> Dict[str, Any]:
    return openilt_engine.status()


@app.get("/api/ssh/config")
def api_ssh_config() -> Dict[str, Any]:
    return ssh_manager.get_public_config()


@app.post("/api/ssh/configure")
def api_ssh_configure(req: SSHConfigureRequest) -> Dict[str, Any]:
    try:
        return ssh_manager.configure(
            host=req.host, port=req.port, username=req.username, auth_method=req.auth_method,
            password=req.password, key_path=req.key_path, slitho_python=req.slitho_python,
            omp_threads=req.omp_threads, resolution_xy_nm=req.resolution_xy_nm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ssh/clear-password")
def api_ssh_clear_password() -> Dict[str, Any]:
    return ssh_manager.clear_password()


@app.post("/api/ssh/bootstrap")
def api_ssh_bootstrap(req: Optional[SSHConfigureRequest] = None) -> Dict[str, Any]:
    if req is not None:
        try:
            ssh_manager.configure(
                host=req.host, port=req.port, username=req.username, auth_method=req.auth_method,
                password=req.password, key_path=req.key_path, slitho_python=req.slitho_python,
                omp_threads=req.omp_threads, resolution_xy_nm=req.resolution_xy_nm,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    res = ssh_manager.bootstrap_worker()
    if not res.get("connected"):
        raise HTTPException(status_code=502, detail=res.get("error", "SSH bootstrap failed"))
    # v6.6: Auto-sync full SHA-256 server core bundle on Connect & Auto-Setup Server
    try:
        sync_res = server_sync.sync_server_core(ssh_manager, force=False, bootstrap_venv=False)
        res["sync"] = sync_res
    except Exception as exc:
        res["sync"] = {"ok": False, "synced": False, "error": str(exc)}
    return res


@app.get("/api/server/sync-status")
def api_server_sync_status() -> Dict[str, Any]:
    """Compare local SHA-256 server bundle against campus Linux server & report Python parity mode."""
    return server_sync.check_remote_sync_status(ssh_manager)


@app.post("/api/server/sync")
def api_server_sync(req: Optional[ServerSyncRequest] = None) -> Dict[str, Any]:
    """Delta-sync AutoLitho v6.6 server core & workers (and optionally bootstrap ~/autolitho/venv)."""
    force = bool(req.force) if req is not None else False
    bootstrap_venv = bool(req.bootstrap_venv) if req is not None else False
    try:
        return server_sync.sync_server_core(ssh_manager, force=force, bootstrap_venv=bootstrap_venv)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Server sync failed: {exc}")


@app.get("/api/server/status")
def api_server_status() -> Dict[str, Any]:
    return slitho_engine.probe_server()


@app.get("/api/server/templates")
def api_server_templates() -> Dict[str, Any]:
    return {"templates": ssh_manager.list_remote_templates()}


@app.get("/api/server/processes")
def api_server_processes() -> Dict[str, Any]:
    try:
        return {"processes": ssh_manager.list_slitho_processes()}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/server/kill-slitho")
def api_server_kill_slitho() -> Dict[str, Any]:
    try:
        return ssh_manager.kill_stray_slitho()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/server/gui-handoff")
def api_server_gui_handoff(req: GuiHandoffRequest) -> Dict[str, Any]:
    """Upload a script that opens the current optimized mask LIVE inside Synopsys S-Litho GUI over MobaXterm X11."""
    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else None
    if opt_dict:
        opt_dict.pop("template_slo", None)
    try:
        layout = resolve_layout(req.layout_id, opt_dict)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    recipe = OPCRecipe.from_dict(req.recipe) if req.recipe else OPCRecipe()
    rects = apply_opc_recipe(layout, recipe)

    script = generate_slitho_script(layout, [r.to_dict() for r in rects], gui=True)
    remote_script = ssh_manager.upload_text_file(script, "open_in_slitho_gui.py")
    moba_cmd = f"{shlex.quote(ssh_manager.profile.slitho_python)} {shlex.quote(remote_script)}"
    console_bus.emit("S-LITHO", f"GUI Handoff ready! Run in MobaXterm X11: {moba_cmd}", level="ok")
    return {"ok": True, "remote_script": remote_script, "mobaxterm_command": moba_cmd}


# -------------------- Layouts & Importers --------------------

@app.get("/api/layouts")
def api_layouts() -> Dict[str, Any]:
    return {"layouts": all_layout_summaries(), "param_bounds": PARAM_BOUNDS}


@app.post("/api/layouts/import-gds")
async def api_import_gds(
    file: UploadFile = File(...),
    name: str = Form(""),
    layer: Optional[int] = Form(None),
    window_nm: Optional[float] = Form(None),
    wavelength_nm: float = Form(405.0),
    na: float = Form(0.40),
    dose_nominal: float = Form(45.0),
    immersion_index: float = Form(1.0),
    source_type: str = Form("conventional"),
) -> Dict[str, Any]:
    raw = await file.read()
    if not raw or len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="GDS file must be non-empty and under 25 MB.")
    label = name.strip() or (Path(file.filename or "layout.gds").stem)
    try:
        spec, meta = parse_gds_bytes(
            raw, name=label, target_layer=layer, window_nm_override=window_nm,
            wavelength_nm=wavelength_nm, na=na, dose_nominal=dose_nominal,
            immersion_index=immersion_index, source_type=source_type,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"GDS parse failed: {exc}")

    with _CUSTOM_LAYOUTS_LOCK:
        CUSTOM_LAYOUTS[spec.id] = spec
    _save_custom_layouts()
    console_bus.emit("DATA", f"Imported GDS '{spec.name}' ({meta['rect_count']} shapes, layer {meta['chosen_layer']}, {meta['detected_outer_corners']} outer corners)", level="ok")
    return {"ok": True, "layout": {**spec.to_summary(), "is_custom": True}, "meta": meta, "layouts": all_layout_summaries()}


@app.post("/api/layouts/import-image")
async def api_import_image(
    file: UploadFile = File(...),
    name: str = Form(""),
    window_nm: float = Form(3200.0),
    threshold: float = Form(0.5),
    invert: bool = Form(False),
    wavelength_nm: float = Form(405.0),
    na: float = Form(0.40),
    dose_nominal: float = Form(45.0),
    immersion_index: float = Form(1.0),
    source_type: str = Form("conventional"),
) -> Dict[str, Any]:
    raw = await file.read()
    if not raw or len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image file must be non-empty and under 15 MB.")
    label = name.strip() or (Path(file.filename or "mask.png").stem)
    try:
        spec, meta = parse_image_bytes(
            raw, name=label, window_nm=window_nm, threshold=threshold, invert=invert,
            wavelength_nm=wavelength_nm, na=na, dose_nominal=dose_nominal,
            immersion_index=immersion_index, source_type=source_type,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image import failed: {exc}")

    with _CUSTOM_LAYOUTS_LOCK:
        CUSTOM_LAYOUTS[spec.id] = spec
    _save_custom_layouts()
    console_bus.emit("DATA", f"Imported image '{spec.name}' ({meta['rect_count']} rects, {meta['detected_outer_corners']} outer corners)", level="ok")
    return {"ok": True, "layout": {**spec.to_summary(), "is_custom": True}, "meta": meta, "layouts": all_layout_summaries()}


@app.post("/api/layouts/from-canvas")
def api_layout_from_canvas(req: CustomCanvasLayoutRequest) -> Dict[str, Any]:
    try:
        spec = layout_from_custom_rects(
            name=req.name, rects_raw=req.rects, window_nm=req.window_nm,
            wavelength_nm=req.wavelength_nm, na=req.na, dose_nominal=req.dose_nominal,
            defocus_delta_nm=req.defocus_delta_nm, dose_delta_pct=req.dose_delta_pct,
            epe_spec_nm=req.epe_spec_nm,
            immersion_index=req.immersion_index, source_type=req.source_type,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    with _CUSTOM_LAYOUTS_LOCK:
        CUSTOM_LAYOUTS[spec.id] = spec
    _save_custom_layouts()
    console_bus.emit("DATA", f"Created custom drawn layout '{spec.name}' ({len(spec.rects)} shapes)", level="ok")
    return {"ok": True, "layout": {**spec.to_summary(), "is_custom": True}, "layouts": all_layout_summaries()}


@app.delete("/api/layouts/{layout_id}")
def api_delete_layout(layout_id: str) -> Dict[str, Any]:
    with _CUSTOM_LAYOUTS_LOCK:
        if layout_id not in CUSTOM_LAYOUTS:
            raise HTTPException(status_code=404, detail="Custom layout not found.")
        del CUSTOM_LAYOUTS[layout_id]
    _save_custom_layouts()
    return {"ok": True, "layouts": all_layout_summaries()}


# -------------------- Simulation, Streaming Optimization & Compact Direct Compare --------------------

@app.post("/api/simulate")
def api_simulate(req: SimulateRequest) -> Dict[str, Any]:
    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else None
    template_slo = opt_dict.pop("template_slo", None) if opt_dict else None
    try:
        layout = resolve_layout(req.layout_id, opt_dict)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    recipe = OPCRecipe.from_dict(req.recipe) if req.recipe else OPCRecipe()
    rects = apply_opc_recipe(layout, recipe)
    engine = _select_engine(req.engine_mode, template_slo=template_slo)
    console_bus.emit("SIM", f"Simulate '{layout.name}' on {engine.name} ({len(rects)} mask rects)")
    has_opc = any(abs(float(v)) > 1e-6 for v in (recipe.to_dict() if recipe else {}).values())
    try:
        sim = engine.evaluate_rects(layout, rects)
        base_sim = engine.evaluate_rects(layout, layout.rects) if (has_opc and req.engine_mode == "local") else sim
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    LATEST_SIM_STATE["sim"] = sim
    LATEST_SIM_STATE["baseline"] = base_sim
    LATEST_SIM_STATE["window_nm"] = layout.window_nm
    LATEST_SIM_STATE["dose_nominal"] = float(layout.dose_nominal)
    console_bus.emit("SIM", f"Result: Score={sim.metrics.composite_score:.2f} | EPE={sim.metrics.epe_mean_nm:.1f}nm | L2={sim.metrics.l2_pct:.2f}% | PVB={sim.metrics.pvband_pct:.1f}%", level="ok")
    sim_panels = _render_panels(sim)
    base_panels = _render_panels(base_sim) if base_sim is not sim else sim_panels

    exports_dict: Optional[Dict[str, str]] = None
    if req.generate_exports:
        safe_lid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(layout.id or "sim")).strip("_")[:64] or "sim"
        run_id = f"sim_{safe_lid}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        write_gds(EXPORTS_DIR / f"{run_id}.gds", sim.mask_rects, target_rects=layout.rects)
        (EXPORTS_DIR / f"{run_id}_verify_slitho.py").write_text(
            generate_slitho_script(layout, [r.to_dict() for r in sim.mask_rects]),
            encoding="utf-8",
        )
        sim_report_payload = {
            "run_id": run_id,
            "layout": layout.to_summary(),
            "optimizer": "Manual OPC Simulation" if has_opc else "Baseline Evaluation (No OPC)",
            "engine_name": engine.name,
            "total_evals": 2 if base_sim is not sim else 1,
            "total_sec": sim.metrics.runtime_sec,
            "improvement_pct": safe_pct_reduction(base_sim.metrics.composite_score, sim.metrics.composite_score),
            "epe_reduction_pct": safe_pct_reduction(base_sim.metrics.epe_mean_nm, sim.metrics.epe_mean_nm),
            "pvband_reduction_pct": safe_pct_reduction(base_sim.metrics.pvband_pct, sim.metrics.pvband_pct),
            "baseline_metrics": base_sim.metrics.to_dict(),
            "best_metrics": sim.metrics.to_dict(),
            "best_recipe": recipe.to_dict(),
            "mask_rects": [r.to_dict() for r in sim.mask_rects],
            "baseline_panels": base_panels,
            "best_panels": sim_panels,
            "history": [
                {
                    "step": 0,
                    "action": "Baseline Evaluation (No OPC)",
                    "diagnosis": "Reference target mask",
                    "accepted": True,
                    "recipe": OPCRecipe().to_dict(),
                    "metrics": base_sim.metrics.to_dict(),
                },
                *(
                    [{
                        "step": 1,
                        "action": "Manual OPC Recipe Simulation",
                        "diagnosis": f"Manual slider simulation ({len(sim.mask_rects)} mask shapes)",
                        "accepted": sim.metrics.composite_score <= base_sim.metrics.composite_score,
                        "recipe": recipe.to_dict(),
                        "metrics": sim.metrics.to_dict(),
                    }]
                    if has_opc else []
                ),
            ],
            "server_proof": slitho_engine.last_wire_proof.get("server_proof") if ("S-Litho" in engine.name and slitho_engine.last_wire_proof) else None,
        }
        (EXPORTS_DIR / f"{run_id}_report.html").write_text(_render_lab_report_html(sim_report_payload), encoding="utf-8")
        exports_dict = {
            "gds_url": f"/api/export/{run_id}/gds",
            "script_url": f"/api/export/{run_id}/slitho_script",
            "report_url": f"/api/export/{run_id}/report",
        }

    return {
        "layout": layout.to_summary(),
        "engine_name": engine.name,
        "recipe": recipe.to_dict(),
        "metrics": sim.metrics.to_dict(),
        "baseline_metrics": base_sim.metrics.to_dict(),
        "panels": sim_panels,
        "baseline_panels": base_panels,
        "mask_rects": [r.to_dict() for r in sim.mask_rects],
        "exports": exports_dict,
    }


_ACTIVE_OPT_CANCEL = threading.Event()


@app.post("/api/optimize/stop")
def api_optimize_stop() -> Dict[str, Any]:
    """Gracefully stop an active high-iteration optimization and return the best mask found so far."""
    _ACTIVE_OPT_CANCEL.set()
    console_bus.emit("AGENT", "Stop requested — finishing current step and keeping best mask found so far…", level="warn")
    return {"ok": True}


def _execute_solver(req: OptimizeRequest, layout: LayoutSpec, template_slo: Optional[str], on_progress=None, cancel_event=None) -> OptimizationResult:
    engine = _select_engine(req.engine_mode, template_slo=template_slo)
    prior = playbook_store.get_layout_prior(layout.id, layout=layout) if req.use_playbook else None
    iters = max(1, min(int(req.iterations), 5000))
    pack = max(4, min(int(req.pack_size), 32))

    if req.solver == "openilt_github":
        prefer_remote = (req.engine_mode == "slitho")
        signoff = slitho_engine if (req.slitho_signoff or req.engine_mode == "slitho") else None
        if signoff and template_slo:
            signoff.template_slo = template_slo
        o_iters = max(4, min(iters * 2, 500))
        b_sim, o_sim, meta = openilt_engine.run_openilt_with_signoff(
            layout, iterations=o_iters, prefer_remote=prefer_remote, signoff_engine=signoff
        )
        steps_list = [
            OptimizationStep(
                0,
                "OpenILT Baseline (No ILT)" + (" [S-Litho]" if meta.get("signoff_performed") else ""),
                f"OpenILT L2={meta['openilt_base_l2']:.0f}, PVB={meta['openilt_base_pvb']:.0f}",
                True,
                {"mode": "openilt"},
                b_sim.metrics.to_dict(),
            ),
            OptimizationStep(
                1,
                f"GitHub OpenOPC/OpenILT ({meta['runtime_sec']}s)" + (" + S-Litho Signoff" if meta.get("signoff_performed") else ""),
                meta.get("signoff_note") or f"OpenILT L2 {meta['openilt_base_l2']:.0f} -> {meta['openilt_opt_l2']:.0f}",
                meta.get("signoff_accepted", o_sim.metrics.composite_score <= b_sim.metrics.composite_score),
                {"mode": "openilt", "iterations": o_iters, "signoff": bool(meta.get("signoff_performed"))},
                meta.get("signoff_eval_metrics") or o_sim.metrics.to_dict(),
            ),
        ]
        if on_progress:
            on_progress(steps_list[0], b_sim)
            on_progress(steps_list[1], o_sim)
        return OptimizationResult(
            layout_id=layout.id,
            optimizer="GitHub OpenOPC/OpenILT (PyTorch)" + (" + S-Litho Signoff" if meta.get("signoff_performed") else ""),
            engine_name=meta["engine"],
            baseline=b_sim,
            best=o_sim,
            best_recipe={
                "mode": "openilt_github",
                "openilt_l2_before": meta["openilt_base_l2"],
                "openilt_l2_after": meta["openilt_opt_l2"],
                "slitho_signoff": bool(meta.get("signoff_performed")),
            },
            history=steps_list,
            total_evals=o_iters + (2 if meta.get("signoff_performed") else 0),
            total_sec=meta["runtime_sec"],
            improvement_pct=safe_pct_reduction(b_sim.metrics.composite_score, o_sim.metrics.composite_score),
            epe_reduction_pct=safe_pct_reduction(b_sim.metrics.epe_mean_nm, o_sim.metrics.epe_mean_nm),
            pvband_reduction_pct=safe_pct_reduction(b_sim.metrics.pvband_pct, o_sim.metrics.pvband_pct),
        )

    if req.solver == "smo_gwo":
        res = run_smo_gwo(layout, engine, pack_size=pack, iterations=iters, seed_recipe=prior, on_progress=on_progress, cancel_event=cancel_event)
        return res
    if req.solver == "gwo_opc":
        res = run_gwo_opc(layout, engine, pack_size=pack, iterations=iters, seed_recipe=prior, on_progress=on_progress, cancel_event=cancel_event)
        playbook_store.record_layout_champion(layout.id, res.best_recipe, res.best.metrics.composite_score, res.best.metrics.epe_mean_nm, res.best.metrics.l2_pct, res.best.metrics.pvband_pct, engine.name, res.total_evals, layout=layout)
        return res
    if req.solver == "adaptive_opc":
        res = run_adaptive_opc(layout, engine, iterations=iters, seed_recipe=prior, on_progress=on_progress, cancel_event=cancel_event)
        playbook_store.record_layout_champion(layout.id, res.best_recipe, res.best.metrics.composite_score, res.best.metrics.epe_mean_nm, res.best.metrics.l2_pct, res.best.metrics.pvband_pct, engine.name, res.total_evals, layout=layout)
        return res
    if req.solver == "gradient_ilt":
        signoff = slitho_engine if (req.slitho_signoff or req.engine_mode == "slitho") else None
        if signoff and template_slo:
            signoff.template_slo = template_slo
        return run_gradient_ilt(layout, local_engine, signoff_engine=signoff, steps=max(10, min(iters * 5, 5000)), on_progress=on_progress, cancel_event=cancel_event)

    return litho_agent.run_agentic_loop(layout, engine, iterations=iters, use_playbook=req.use_playbook, on_progress=on_progress, cancel_event=cancel_event)


@app.post("/api/optimize")
def api_optimize(req: OptimizeRequest) -> Dict[str, Any]:
    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else None
    template_slo = opt_dict.pop("template_slo", None) if opt_dict else None
    try:
        layout = resolve_layout(req.layout_id, opt_dict)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    try:
        res = _execute_solver(req, layout, template_slo)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return _pack_opt_result(layout, res)


class _CombinedCancelEvent:
    """Signals cancellation when either a per-request disconnect OR global Stop button fires."""

    def __init__(self, local_evt: threading.Event, global_evt: threading.Event):
        self._local = local_evt
        self._global = global_evt

    def is_set(self) -> bool:
        return self._local.is_set() or self._global.is_set()


@app.post("/api/optimize/stream")
def api_optimize_stream(req: OptimizeRequest):
    """Stream LIVE step-by-step silicon panels, metrics, and agent decisions as NDJSON!"""
    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else None
    template_slo = opt_dict.pop("template_slo", None) if opt_dict else None
    try:
        layout = resolve_layout(req.layout_id, opt_dict)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    frame_q: queue.Queue = queue.Queue(maxsize=64)
    _ACTIVE_OPT_CANCEL.clear()
    req_cancel = threading.Event()
    combined_cancel = _CombinedCancelEvent(req_cancel, _ACTIVE_OPT_CANCEL)
    png_stride = max(1, int(req.iterations) // 25)
    step_counter = {"n": 0}

    def _put_frame(item: Dict[str, Any], must_deliver: bool = False) -> None:
        if req_cancel.is_set() and not must_deliver:
            return
        try:
            frame_q.put_nowait(item)
        except queue.Full:
            if must_deliver:
                try:
                    frame_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    frame_q.put_nowait(item)
                except queue.Full:
                    pass

    def _on_progress(step: OptimizationStep, sim: Optional[SimOutput] = None) -> None:
        if req_cancel.is_set():
            return
        step_counter["n"] += 1
        want_png = (sim is not None) and (
            req.iterations <= 25 or step.accepted or step_counter["n"] <= 2 or (step_counter["n"] % png_stride == 0)
        )
        frame = {
            "type": "step",
            "step": step.to_dict(),
            "panels": _render_panels(sim) if want_png else None,
        }
        _put_frame(frame, must_deliver=False)

    def _worker() -> None:
        try:
            res = _execute_solver(req, layout, template_slo, on_progress=_on_progress, cancel_event=combined_cancel)
            if not req_cancel.is_set():
                _put_frame({"type": "done", "result": _pack_opt_result(layout, res)}, must_deliver=True)
        except Exception as exc:
            console_bus.emit("AGENT", f"Optimization error: {exc}", level="error")
            _put_frame({"type": "error", "detail": str(exc)}, must_deliver=True)

    threading.Thread(target=_worker, daemon=True).start()

    def _gen():
        try:
            while True:
                item = frame_q.get()
                yield json.dumps(item) + "\n"
                if item["type"] in ("done", "error"):
                    break
        finally:
            req_cancel.set()

    return StreamingResponse(_gen(), media_type="application/x-ndjson")


@app.post("/api/compact/run")
def api_compact_run(req: CompactRunRequest) -> Dict[str, Any]:
    """Compact Direct-Compare Runner: Run Synopsys S-Litho, GitHub OpenILT, and/or Local Optical side-by-side."""
    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else None
    template_slo = opt_dict.pop("template_slo", None) if opt_dict else None
    try:
        layout = resolve_layout(req.layout_id, opt_dict)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    results: List[Dict[str, Any]] = []
    console_bus.emit("COMPACT", f"Starting Direct Comparison on '{layout.name}' (S-Litho={req.run_slitho}, OpenILT={req.run_openilt}, Local={req.run_local})")

    if req.run_slitho:
        try:
            slitho_engine.template_slo = template_slo or slitho_engine.template_slo
            res_sl = litho_agent.run_agentic_loop(layout, slitho_engine, iterations=max(2, min(req.slitho_iterations, 6)), use_playbook=True)
            packed = _pack_opt_result(layout, res_sl)
            results.append({"id": "slitho", "label": "Synopsys S-Litho Y-2026.06 (Campus SSH)", "ok": True, **packed})
        except Exception as exc:
            console_bus.emit("COMPACT", f"S-Litho skipped/failed: {exc}", level="error")
            results.append({"id": "slitho", "label": "Synopsys S-Litho Y-2026.06", "ok": False, "error": str(exc)})

    if req.run_openilt:
        try:
            b_sim, o_sim, meta = openilt_engine.run_openilt(
                layout, iterations=max(4, min(req.openilt_iterations, 25)), prefer_remote=req.openilt_prefer_remote
            )
            safe_lid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(layout.id or "openilt")).strip("_")[:64] or "openilt"
            run_id = f"openilt_{safe_lid}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            gds_path = EXPORTS_DIR / f"{run_id}.gds"
            write_gds(gds_path, o_sim.mask_rects, target_rects=layout.rects)
            results.append({
                "id": "openilt",
                "label": meta["engine"],
                "ok": True,
                "run_id": run_id,
                "engine_name": meta["engine"],
                "total_sec": meta["runtime_sec"],
                "total_evals": req.openilt_iterations,
                "improvement_pct": safe_pct_reduction(b_sim.metrics.composite_score, o_sim.metrics.composite_score),
                "epe_reduction_pct": safe_pct_reduction(b_sim.metrics.epe_mean_nm, o_sim.metrics.epe_mean_nm),
                "pvband_reduction_pct": safe_pct_reduction(b_sim.metrics.pvband_pct, o_sim.metrics.pvband_pct),
                "baseline_metrics": b_sim.metrics.to_dict(),
                "best_metrics": o_sim.metrics.to_dict(),
                "openilt_meta": meta,
                "baseline_panels": _render_panels(b_sim),
                "best_panels": _render_panels(o_sim),
                "exports": {"gds_url": f"/api/export/{run_id}/gds"},
            })
        except Exception as exc:
            console_bus.emit("COMPACT", f"OpenILT failed: {exc}", level="error")
            results.append({"id": "openilt", "label": "GitHub OpenOPC/OpenILT", "ok": False, "error": str(exc)})

    if req.run_local:
        res_loc = litho_agent.run_agentic_loop(layout, local_engine, iterations=5, use_playbook=True)
        packed = _pack_opt_result(layout, res_loc)
        results.append({"id": "local", "label": "Local Abbe-Hopkins Optical Engine", "ok": True, **packed})

    console_bus.emit("COMPACT", f"Direct Comparison complete ({len(results)} engine runs).", level="ok")
    return {"ok": True, "layout": layout.to_summary(), "runs": results}


@app.post("/api/self-improve")
def api_self_improve(req: SelfImproveRequest) -> Dict[str, Any]:
    engine = _select_engine(req.engine_mode)
    try:
        return litho_agent.run_recursive_self_improvement(
            engine=engine, layout_ids=req.layout_ids,
            num_generations=max(1, min(req.num_generations, 8)),
            iters_per_layout=max(1, min(req.iters_per_layout, 6)),
            layout_resolver=resolve_layout,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.get("/api/playbook")
def api_playbook() -> Dict[str, Any]:
    return _playbook_summary()


@app.post("/api/playbook/reset")
def api_playbook_reset() -> Dict[str, Any]:
    playbook_store.reset()
    return _playbook_summary()


# -------------------- Projects & Exports --------------------

@app.get("/api/projects")
def api_list_projects() -> Dict[str, Any]:
    return {"projects": project_store.list_projects()}


@app.post("/api/projects/save")
def api_save_project(req: ProjectSaveRequest) -> Dict[str, Any]:
    try:
        layout = resolve_layout(req.layout_id, req.optics or None)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    doc = project_store.save_project(req.name, {
        "notes": req.notes, "engine_mode": req.engine_mode,
        "layout": _serialize_layout(layout), "optics": req.optics,
        "recipe": req.recipe, "best_metrics": req.best_metrics, "history": req.history,
    })
    return {"ok": True, "project": doc, "projects": project_store.list_projects()}


@app.get("/api/projects/{project_id}")
def api_load_project(project_id: str) -> Dict[str, Any]:
    try:
        doc = project_store.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    lay_d = doc.get("layout")
    if lay_d and lay_d.get("id") not in BENCHMARK_LAYOUTS:
        spec = _deserialize_layout(lay_d)
        _refresh_spec_anchors_if_needed(spec, lay_d)
        with _CUSTOM_LAYOUTS_LOCK:
            CUSTOM_LAYOUTS[spec.id] = spec
        _save_custom_layouts()
    return {"ok": True, "project": doc, "layouts": all_layout_summaries()}


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str) -> Dict[str, Any]:
    if not project_store.delete_project(project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    return {"ok": True, "projects": project_store.list_projects()}


def _resolve_export_file(run_id: str, suffix: str) -> tuple[str, Path]:
    safe_id = _safe_token(run_id, "run_id")
    path = (EXPORTS_DIR / f"{safe_id}{suffix}").resolve()
    if not path.is_relative_to(EXPORTS_DIR.resolve()) or not path.is_file():
        raise HTTPException(status_code=404, detail="Requested export not found")
    return safe_id, path


@app.get("/api/export/{run_id}/gds")
def api_export_gds(run_id: str):
    safe_id, path = _resolve_export_file(run_id, ".gds")
    return FileResponse(str(path), filename=f"{safe_id}.gds", media_type="application/octet-stream")


@app.get("/api/export/{run_id}/slitho_script")
def api_export_script(run_id: str):
    _, path = _resolve_export_file(run_id, "_verify_slitho.py")
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/x-python")


@app.get("/api/export/{run_id}/report", response_class=HTMLResponse)
def api_export_report(run_id: str):
    _, path = _resolve_export_file(run_id, "_report.html")
    return HTMLResponse(path.read_text(encoding="utf-8"))


# -------------------- Exposure Scanner Presets --------------------

EXPOSURE_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "euv_high_na",
        "name": "13.5 nm High-NA EUV (NA 0.55 · Dipole-X · Sub-2nm Node)",
        "wavelength_nm": 13.5, "na": 0.55, "immersion_index": 1.00,
        "source_type": "dipole_x", "sigma_outer": 0.90, "sigma_inner": 0.55,
        "pole_angle_deg": 40.0, "source_rotation_deg": 0.0, "polarization": "te",
        "dose_nominal": 45.0, "defocus_delta_nm": 35.0, "dose_delta_pct": 8.0,
    },
    {
        "id": "euv_033",
        "name": "13.5 nm EUV (NA 0.33 · Quasar · 7nm–3nm Node)",
        "wavelength_nm": 13.5, "na": 0.33, "immersion_index": 1.00,
        "source_type": "quasar", "sigma_outer": 0.88, "sigma_inner": 0.52,
        "pole_angle_deg": 40.0, "source_rotation_deg": 0.0, "polarization": "unpolarized",
        "dose_nominal": 45.0, "defocus_delta_nm": 50.0, "dose_delta_pct": 8.0,
    },
    {
        "id": "f2_157",
        "name": "157 nm F₂ DUV (NA 0.85 · Annular)",
        "wavelength_nm": 157.0, "na": 0.85, "immersion_index": 1.00,
        "source_type": "annular", "sigma_outer": 0.85, "sigma_inner": 0.55,
        "pole_angle_deg": 45.0, "source_rotation_deg": 0.0, "polarization": "te",
        "dose_nominal": 45.0, "defocus_delta_nm": 90.0, "dose_delta_pct": 8.0,
    },
    {
        "id": "arfi_quasar",
        "name": "193i Water Immersion (n=1.44, NA 1.35) · Quasar (Default Modern)",
        "wavelength_nm": 193.0, "na": 1.35, "immersion_index": 1.44,
        "source_type": "quasar", "sigma_outer": 0.90, "sigma_inner": 0.60,
        "pole_angle_deg": 40.0, "source_rotation_deg": 0.0, "polarization": "azimuthal",
        "dose_nominal": 45.0, "defocus_delta_nm": 80.0, "dose_delta_pct": 8.0,
    },
    {
        "id": "arf_quad",
        "name": "193 nm ArF Dry (NA 0.93) · Quadrupole",
        "wavelength_nm": 193.0, "na": 0.93, "immersion_index": 1.00,
        "source_type": "quadrupole", "sigma_outer": 0.86, "sigma_inner": 0.54,
        "pole_angle_deg": 40.0, "source_rotation_deg": 0.0, "polarization": "te",
        "dose_nominal": 45.0, "defocus_delta_nm": 110.0, "dose_delta_pct": 8.0,
    },
    {
        "id": "krf_annular",
        "name": "248 nm KrF DUV (NA 0.75) · Annular (σ 0.50 / 0.82)",
        "wavelength_nm": 248.0, "na": 0.75, "immersion_index": 1.00,
        "source_type": "annular", "sigma_outer": 0.82, "sigma_inner": 0.50,
        "pole_angle_deg": 45.0, "source_rotation_deg": 0.0, "polarization": "unpolarized",
        "dose_nominal": 45.0, "defocus_delta_nm": 160.0, "dose_delta_pct": 8.0,
    },
    {
        "id": "iline_365",
        "name": "365 nm i-Line Mercury (NA 0.50) · Annular",
        "wavelength_nm": 365.0, "na": 0.50, "immersion_index": 1.00,
        "source_type": "annular", "sigma_outer": 0.78, "sigma_inner": 0.42,
        "pole_angle_deg": 45.0, "source_rotation_deg": 0.0, "polarization": "unpolarized",
        "dose_nominal": 45.0, "defocus_delta_nm": 220.0, "dose_delta_pct": 8.0,
    },
    {
        "id": "iline_firm",
        "name": "405 nm h-Line Dry (NA 0.40 · Synopsys FIRM Default)",
        "wavelength_nm": 405.0, "na": 0.40, "immersion_index": 1.00,
        "source_type": "conventional", "sigma_outer": 0.65, "sigma_inner": 0.35,
        "pole_angle_deg": 45.0, "source_rotation_deg": 0.0, "polarization": "unpolarized",
        "dose_nominal": 45.0, "defocus_delta_nm": 250.0, "dose_delta_pct": 8.0,
    },
    {
        "id": "dipole_x_dense",
        "name": "405 nm h-Line · Dipole-X (Max Vertical Line Contrast)",
        "wavelength_nm": 405.0, "na": 0.45, "immersion_index": 1.00,
        "source_type": "dipole_x", "sigma_outer": 0.85, "sigma_inner": 0.50,
        "pole_angle_deg": 50.0, "source_rotation_deg": 0.0, "polarization": "te",
        "dose_nominal": 45.0, "defocus_delta_nm": 250.0, "dose_delta_pct": 8.0,
    },
    {
        "id": "gline_436",
        "name": "436 nm g-Line Legacy (NA 0.35 · Conventional)",
        "wavelength_nm": 436.0, "na": 0.35, "immersion_index": 1.00,
        "source_type": "conventional", "sigma_outer": 0.60, "sigma_inner": 0.30,
        "pole_angle_deg": 45.0, "source_rotation_deg": 0.0, "polarization": "unpolarized",
        "dose_nominal": 50.0, "defocus_delta_nm": 300.0, "dose_delta_pct": 8.0,
    },
]


@app.get("/api/exposure/presets")
def api_exposure_presets() -> Dict[str, Any]:
    return {"presets": EXPOSURE_PRESETS}


class RecommendExposureRequest(BaseModel):
    layout_id: str = "h_bar_pullback"


@app.post("/api/exposure/recommend")
def api_exposure_recommend(req: RecommendExposureRequest) -> Dict[str, Any]:
    """Recommend optimal scanner wavelength, NA, immersion, and illumination shape for a specific mask."""
    try:
        lay = resolve_layout(req.layout_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    rec = recommend_exposure_for_layout(lay)
    console_bus.emit("EXPOSURE", f"Auto-Match Exposure for '{lay.name}': {rec['reason']}", level="ok")
    return {"ok": True, "layout_id": lay.id, "layout_name": lay.name, "recommendation": rec}


# -------------------- Local Optical vs Synopsys S-Litho Calibration Benchmark --------------------

# Archived campus Synopsys S-Litho Y-2026.06 reference baselines (405 nm h-Line, 3200 nm / 128 px = 25 nm/px).
# Measured verbatim under legacy v6.3 1-px-floor SDF EPE (prior to v6.4 exact zero-floor boundary-to-boundary SDF).
# Kept unmodified for scientific provenance; offline comparisons against v6.4 Local EPE note this ~1-px SDF offset.
VERIFIED_CAMPUS_BASELINES_SDF_VERSION = "v6.3_legacy_1px_floor"
VERIFIED_CAMPUS_BASELINES: Dict[str, Dict[str, float]] = {
    "isolated_bar": {"score": 79.66, "epe_mean_nm": 56.2, "l2_pct": 12.75, "pvband_pct": 7.8, "runtime_sec": 2.16},
    "h_bar_pullback": {"score": 122.94, "epe_mean_nm": 92.1, "l2_pct": 30.12, "pvband_pct": 12.0, "runtime_sec": 2.32},
    "l_bend_elbow": {"score": 94.40, "epe_mean_nm": 60.4, "l2_pct": 19.15, "pvband_pct": 10.6, "runtime_sec": 2.28},
    "t_junction": {"score": 108.50, "epe_mean_nm": 74.2, "l2_pct": 22.80, "pvband_pct": 11.4, "runtime_sec": 2.35},
    "dense_lines_sraf": {"score": 116.20, "epe_mean_nm": 81.5, "l2_pct": 25.40, "pvband_pct": 15.2, "runtime_sec": 2.41},
    "contact_array_2x2": {"score": 141.10, "epe_mean_nm": 86.0, "l2_pct": 46.80, "pvband_pct": 19.5, "runtime_sec": 2.24},
}


def _binary_edge(mask: np.ndarray) -> np.ndarray:
    b = mask >= 0.5
    return b & ~(np.roll(b, 1, 0) & np.roll(b, -1, 0) & np.roll(b, 1, 1) & np.roll(b, -1, 1))


def _render_engine_diff_png(w_local: np.ndarray, w_slitho: np.ndarray, target: np.ndarray) -> str:
    h, w = target.shape
    rgb = np.full((h, w, 3), 13, dtype=np.uint8)
    both = (w_local > 0.5) & (w_slitho > 0.5)
    only_local = (w_local > 0.5) & (w_slitho <= 0.5)
    only_slitho = (w_local <= 0.5) & (w_slitho > 0.5)
    rgb[both] = (34, 178, 108)        # Emerald = both engines agree
    rgb[only_local] = (56, 189, 248)  # Sky = printed by Local only
    rgb[only_slitho] = (229, 160, 13) # Amber = printed by S-Litho only
    edge = _binary_edge(target)
    rgb[edge] = (240, 240, 245)
    return _encode_png(rgb)


@app.post("/api/benchmark/local-vs-slitho")
def api_benchmark_local_vs_slitho(req: EngineBenchmarkRequest) -> Dict[str, Any]:
    """Compare Local Abbe-Hopkins Optical Engine directly against Campus Synopsys S-Litho on identical masks."""
    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else None
    template_slo = opt_dict.pop("template_slo", None) if opt_dict else None

    layout_ids = req.layout_ids or ["isolated_bar", "h_bar_pullback", "l_bend_elbow", "t_junction"]
    rows: List[Dict[str, Any]] = []

    # Probe campus S-Litho availability quickly
    probe = slitho_engine.probe_server(timeout_sec=3)
    live_slitho = bool(probe.get("connected") and probe.get("slitho_ready"))

    console_bus.emit(
        "BENCHMARK",
        f"Running Local Optical vs. Synopsys S-Litho calibration across {len(layout_ids)} layouts (live_slitho={live_slitho})...",
    )

    for lid in layout_ids:
        try:
            lay = resolve_layout(lid, opt_dict)
        except KeyError:
            continue
        rects = apply_opc_recipe(lay, OPCRecipe())
        loc_sim = local_engine.evaluate_rects(lay, rects)
        lm = loc_sim.metrics

        if live_slitho:
            try:
                sl_sim = slitho_engine.evaluate_batch(lay, [rects], evaluate_corners=True, template_slo=template_slo)[0]
                sm = sl_sim.metrics
                inter = float(np.sum((loc_sim.wafer_nom > 0.5) & (sl_sim.wafer_nom > 0.5)))
                union = max(float(np.sum((loc_sim.wafer_nom > 0.5) | (sl_sim.wafer_nom > 0.5))), 1.0)
                iou_pct = round(100.0 * inter / union, 2)
                speedup = round(sm.runtime_sec / max(lm.runtime_sec, 1e-4), 1)
                rows.append({
                    "layout_id": lay.id,
                    "layout_name": lay.name,
                    "live_slitho": True,
                    "local_score": round(lm.composite_score, 2),
                    "slitho_score": round(sm.composite_score, 2),
                    "local_epe_nm": round(lm.epe_mean_nm, 1),
                    "slitho_epe_nm": round(sm.epe_mean_nm, 1),
                    "epe_diff_nm": round(abs(lm.epe_mean_nm - sm.epe_mean_nm), 1),
                    "local_l2_pct": round(lm.l2_pct, 2),
                    "slitho_l2_pct": round(sm.l2_pct, 2),
                    "l2_diff_pct": round(abs(lm.l2_pct - sm.l2_pct), 2),
                    "local_sec": round(lm.runtime_sec, 4),
                    "slitho_sec": round(sm.runtime_sec, 3),
                    "speedup_x": speedup,
                    "wafer_iou_pct": iou_pct,
                    "local_wafer_png": _render_panels(loc_sim)["wafer_png"],
                    "slitho_wafer_png": _render_panels(sl_sim)["wafer_png"],
                    "diff_png": _render_engine_diff_png(loc_sim.wafer_nom, sl_sim.wafer_nom, loc_sim.target),
                })
                continue
            except Exception as exc:
                console_bus.emit("BENCHMARK", f"Live S-Litho failed on {lay.name}, falling back to reference: {exc}", level="warn")

        ref = VERIFIED_CAMPUS_BASELINES.get(lay.id)
        rows.append({
            "layout_id": lay.id,
            "layout_name": lay.name,
            "live_slitho": False,
            "reference_sdf_version": VERIFIED_CAMPUS_BASELINES_SDF_VERSION if ref else None,
            "local_score": round(lm.composite_score, 2),
            "slitho_score": ref["score"] if ref else None,
            "local_epe_nm": round(lm.epe_mean_nm, 1),
            "slitho_epe_nm": ref["epe_mean_nm"] if ref else None,
            "epe_diff_nm": round(abs(lm.epe_mean_nm - ref["epe_mean_nm"]), 1) if ref else None,
            "local_l2_pct": round(lm.l2_pct, 2),
            "slitho_l2_pct": ref["l2_pct"] if ref else None,
            "l2_diff_pct": round(abs(lm.l2_pct - ref["l2_pct"]), 2) if ref else None,
            "local_sec": round(lm.runtime_sec, 4),
            "slitho_sec": ref["runtime_sec"] if ref else None,
            "speedup_x": round(ref["runtime_sec"] / max(lm.runtime_sec, 1e-4), 1) if ref else None,
            "wafer_iou_pct": None,
            "local_wafer_png": _render_panels(loc_sim)["wafer_png"],
            "slitho_wafer_png": None,
            "diff_png": None,
        })

    epe_diffs = [r["epe_diff_nm"] for r in rows if r.get("epe_diff_nm") is not None]
    speedups = [r["speedup_x"] for r in rows if r.get("speedup_x") is not None]
    ious = [r["wafer_iou_pct"] for r in rows if r.get("wafer_iou_pct") is not None]
    return {
        "ok": True,
        "mode": "LIVE_CAMPUS_COMPARISON" if live_slitho else "OFFLINE_REFERENCE_BASELINE",
        "reference_sdf_version": "v6.4_exact_zero_floor" if live_slitho else VERIFIED_CAMPUS_BASELINES_SDF_VERSION,
        "note": (
            "Live side-by-side physics comparison executed against the remote Synopsys S-Litho server using v6.4 exact zero-floor boundary SDF."
            if live_slitho
            else "Off-campus mode: Local Optical ran live with v6.4 exact zero-floor boundary SDF; S-Litho columns show archived campus Synopsys S-Litho Y-2026.06 baselines captured under legacy v6.3 1-px-floor SDF (~15–21 nm SDF-definition offset on 3200 nm / 128 px grids; connect to your S-Litho server for live v6.4 apples-to-apples EPE, pixel-by-pixel IoU & diff maps)."
        ),
        "summary": {
            "layouts_tested": len(rows),
            "mean_epe_diff_nm": round(sum(epe_diffs) / max(len(epe_diffs), 1), 1) if epe_diffs else None,
            "mean_speedup_x": round(sum(speedups) / max(len(speedups), 1), 1) if speedups else None,
            "mean_wafer_iou_pct": round(sum(ious) / max(len(ious), 1), 2) if ious else None,
        },
        "rows": rows,
    }


# -------------------- Overnight Autonomous Batch Queue --------------------

def _run_batch_single_job(job: Dict[str, Any]) -> Dict[str, Any]:
    opt_dict = dict(job.get("optics") or {}) or None
    template_slo = opt_dict.pop("template_slo", None) if opt_dict else None
    # Never overwrite per-mask physical window_nm or epe_spec_nm with another mask's Work-tab settings!
    if opt_dict:
        opt_dict.pop("window_nm", None)
        opt_dict.pop("epe_spec_nm", None)
    if job.get("auto_exposure_per_mask"):
        base_lay = resolve_layout(job["layout_id"])
        rec = recommend_exposure_for_layout(base_lay)
        opt_dict = {**(opt_dict or {}), **{k: rec[k] for k in ("wavelength_nm", "na", "immersion_index", "source_type", "sigma_outer", "sigma_inner", "pole_angle_deg", "source_rotation_deg", "polarization", "dose_nominal", "defocus_delta_nm", "dose_delta_pct")}}
    layout = resolve_layout(job["layout_id"], opt_dict)
    req = OptimizeRequest(
        layout_id=job["layout_id"],
        engine_mode=job.get("engine_mode", "local"),
        solver=job.get("solver", "agentic_opc"),
        iterations=int(job.get("iterations", 4)),
        use_playbook=bool(job.get("use_playbook", True)),
        slitho_signoff=(job.get("engine_mode") == "slitho" and job.get("solver") == "gradient_ilt"),
    )
    res = _execute_solver(req, layout, template_slo)
    return _pack_opt_result(layout, res)


batch_manager = BatchManager(BATCHES_DIR, _run_batch_single_job)


@app.get("/api/batch")
def api_batch_list() -> Dict[str, Any]:
    return {"batches": batch_manager.list_batches()}


@app.post("/api/batch/upload-many")
async def api_batch_upload_many(
    files: List[UploadFile] = File(...),
    window_nm: float = Form(3200.0),
    invert: bool = Form(False),
) -> Dict[str, Any]:
    """Upload multiple .gds, .glp, .png, or .bmp masks at once for an overnight batch queue."""
    if len(files) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 mask files per batch upload.")
    imported = []
    errors = []
    safe_win = float(window_nm) if (200.0 <= float(window_nm) <= 12000.0) else 3200.0
    for f in files:
        fname = f.filename or "mask"
        ext = Path(fname).suffix.lower()
        stem = Path(fname).stem
        try:
            raw = await f.read()
            if not raw:
                raise ValueError("Empty file")
            is_gds_or_glp = ext in (".gds", ".gds2", ".gdsii", ".glp")
            max_bytes = 25 * 1024 * 1024 if is_gds_or_glp else 15 * 1024 * 1024
            if len(raw) > max_bytes:
                raise ValueError(f"File exceeds {max_bytes // (1024 * 1024)} MB safety limit")
            if ext in (".gds", ".gds2", ".gdsii"):
                spec, meta = parse_gds_bytes(raw, name=stem, window_nm_override=safe_win)
            elif ext == ".glp":
                spec, meta = parse_glp_text(raw.decode("utf-8", errors="ignore"), name=stem, window_nm=safe_win)
            else:
                spec, meta = parse_image_bytes(raw, name=stem, window_nm=safe_win, invert=invert)
            with _CUSTOM_LAYOUTS_LOCK:
                CUSTOM_LAYOUTS[spec.id] = spec
            imported.append({"id": spec.id, "name": spec.name, "rects": meta.get("rect_count", len(spec.rects))})
        except Exception as exc:
            errors.append({"file": fname, "error": str(exc)})
    if imported:
        _save_custom_layouts()
        console_bus.emit("BATCH", f"Imported {len(imported)} mask files into queue ({len(errors)} skipped).", level="ok")
    return {"ok": True, "imported": imported, "errors": errors, "layouts": all_layout_summaries()}


@app.post("/api/batch/start")
def api_batch_start(req: BatchStartRequest) -> Dict[str, Any]:
    if not req.layout_ids:
        raise HTTPException(status_code=400, detail="Select at least one mask layout for the overnight batch.")
    # Deduplicate layout_ids and filter out 0-shape layouts before starting
    clean_layout_ids: List[str] = []
    seen_lids: set[str] = set()
    skipped_empty: List[str] = []
    for lid in req.layout_ids:
        if lid in seen_lids:
            continue
        seen_lids.add(lid)
        try:
            sp = resolve_layout(lid)
            if not sp.rects or not any(int(getattr(r, "polarity", 1)) > 0 for r in sp.rects):
                skipped_empty.append(lid)
                continue
            clean_layout_ids.append(lid)
        except KeyError:
            continue
    if not clean_layout_ids:
        raise HTTPException(status_code=400, detail="No valid non-empty mask layouts selected (all empty or unknown).")
    solvers = list(dict.fromkeys(req.solvers or ["agentic_opc"]))
    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else {}
    opt_dict.pop("window_nm", None)
    opt_dict.pop("epe_spec_nm", None)
    exp_label = (
        "Per-Mask Smart Auto-Exposure (Rayleigh + Orientation)"
        if req.auto_exposure_per_mask
        else (
            f"{opt_dict.get('wavelength_nm', 405)}nm · NA {opt_dict.get('na', 0.40)} · "
            f"{opt_dict.get('source_type', 'conventional')} (σ {opt_dict.get('sigma_inner', 0.35)}/{opt_dict.get('sigma_outer', 0.65)})"
        )
    )
    name_map = {s["id"]: s["name"] for s in all_layout_summaries()}
    try:
        st = batch_manager.start_batch(
            name=req.name,
            layout_ids=clean_layout_ids,
            solvers=solvers,
            engine_mode=req.engine_mode,
            iterations=req.iterations,
            max_hours=req.max_hours,
            use_playbook=req.use_playbook,
            optics=opt_dict or None,
            exposure_label=exp_label,
            layout_name_map=name_map,
            auto_exposure_per_mask=req.auto_exposure_per_mask,
        )
        return {"ok": True, "batch": st, "skipped_empty_layouts": skipped_empty}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/batch/{batch_id}")
def api_batch_get(batch_id: str) -> Dict[str, Any]:
    safe_bid = _safe_token(batch_id, "batch_id")
    try:
        return {"ok": True, "batch": batch_manager.get_batch(safe_bid)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/batch/{batch_id}/pause")
def api_batch_pause(batch_id: str) -> Dict[str, Any]:
    safe_bid = _safe_token(batch_id, "batch_id")
    try:
        return {"ok": True, "batch": batch_manager.pause_batch(safe_bid)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/batch/{batch_id}/resume")
def api_batch_resume(batch_id: str) -> Dict[str, Any]:
    safe_bid = _safe_token(batch_id, "batch_id")
    try:
        return {"ok": True, "batch": batch_manager.resume_batch(safe_bid)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/batch/{batch_id}/stop")
def api_batch_stop(batch_id: str) -> Dict[str, Any]:
    safe_bid = _safe_token(batch_id, "batch_id")
    try:
        return {"ok": True, "batch": batch_manager.stop_batch(safe_bid)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/batch/{batch_id}/csv")
def api_batch_csv(batch_id: str):
    safe_bid = _safe_token(batch_id, "batch_id")
    fp = (batch_manager._batch_dir(safe_bid) / "summary.csv").resolve()
    if not fp.is_relative_to(BATCHES_DIR.resolve()) or not fp.is_file():
        raise HTTPException(status_code=404, detail="Batch CSV not found")
    return FileResponse(str(fp), filename=f"{safe_bid}_morning_summary.csv", media_type="text/csv")


@app.get("/api/batch/{batch_id}/report", response_class=HTMLResponse)
def api_batch_report(batch_id: str):
    safe_bid = _safe_token(batch_id, "batch_id")
    bdir = batch_manager._batch_dir(safe_bid)
    fp = (bdir / "morning_report.html").resolve()
    if not fp.is_relative_to(BATCHES_DIR.resolve()) or not fp.is_file():
        raise HTTPException(status_code=404, detail="Batch HTML report not found")
    # Auto-hydrate legacy pulled server batches missing rendered panels or eval counts
    try:
        st = batch_manager.get_batch(safe_bid)
        if st.get("pulled_from_server") and (not (bdir / "panels.json").exists() or not st.get("telemetry")):
            _hydrate_pulled_server_batch(safe_bid, st)
    except Exception:
        pass
    return HTMLResponse(fp.read_text(encoding="utf-8"))


@app.get("/api/batch/{batch_id}/zip")
def api_batch_zip(batch_id: str):
    safe_bid = _safe_token(batch_id, "batch_id")
    try:
        data = batch_manager.build_zip_bytes(safe_bid, EXPORTS_DIR)
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{safe_bid}_morning_pack.zip"'},
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# -------------------- Real Semiconductor CD Cutline Metrology --------------------

class CutlineRequest(BaseModel):
    x0_nm: float
    y0_nm: float
    x1_nm: float
    y1_nm: float
    view_mode: str = "best"  # best | baseline


@app.post("/api/metrology/cutline")
def api_metrology_cutline(req: CutlineRequest) -> Dict[str, Any]:
    """Slice active target, photomask, aerial intensity, and wafer resist along a user-drawn CD cutline."""
    sim: Optional[SimOutput] = LATEST_SIM_STATE.get("baseline" if req.view_mode == "baseline" else "sim")
    if sim is None:
        raise HTTPException(status_code=400, detail="No active simulation available yet.")
    win = float(LATEST_SIM_STATE.get("window_nm", 3200.0))
    dose_nom = float(LATEST_SIM_STATE.get("dose_nominal", 45.0))
    dose_nom_scale = max(0.35, min(dose_nom / 45.0, 2.5))
    eff_th = 0.30 / dose_nom_scale

    n_grid = sim.target.shape[0]
    length_nm = float(np.hypot(req.x1_nm - req.x0_nm, req.y1_nm - req.y0_nm))
    if length_nm < 10.0:
        raise HTTPException(status_code=400, detail="Cutline too short (drag at least 10 nm).")

    px_nm = win / float(n_grid)
    n_pts = max(96, min(256, int(np.ceil(length_nm / max(px_nm * 0.5, 1.0))) + 1))
    s_vals = np.linspace(0.0, length_nm, n_pts)
    ds = length_nm / max(n_pts - 1, 1)
    xs = np.linspace(req.x0_nm, req.x1_nm, n_pts)
    ys = np.linspace(req.y0_nm, req.y1_nm, n_pts)

    # Exact pixel-center coordinate inverse of rasterize_rects / metrics.py
    cols = np.clip(((xs / win) + 0.5) * n_grid - 0.5, 0.0, float(n_grid - 1))
    rows = np.clip((0.5 - (ys / win)) * n_grid - 0.5, 0.0, float(n_grid - 1))
    coords = np.vstack([rows, cols])

    # Bilinear interpolation eliminates nearest-neighbor staircase gradient spikes
    t_prof = ndimage.map_coordinates(sim.target.astype(np.float64), coords, order=1, mode="nearest")
    m_prof = ndimage.map_coordinates(sim.mask.astype(np.float64), coords, order=1, mode="nearest")
    a_prof = ndimage.map_coordinates(sim.aerial_nom.astype(np.float64), coords, order=1, mode="nearest")
    w_prof = ndimage.map_coordinates(sim.wafer_nom.astype(np.float64), coords, order=1, mode="nearest")
    wmin_prof = ndimage.map_coordinates(sim.wafer_min.astype(np.float64), coords, order=1, mode="nearest")
    wmax_prof = ndimage.map_coordinates(sim.wafer_max.astype(np.float64), coords, order=1, mode="nearest")

    def _extract_spans(prof: np.ndarray, th: float = 0.5) -> List[tuple[float, float]]:
        spans: List[tuple[float, float]] = []
        in_seg = bool(prof[0] >= th)
        seg_start = float(s_vals[0]) if in_seg else 0.0
        for i in range(n_pts - 1):
            y0, y1 = float(prof[i]), float(prof[i + 1])
            s0, s1 = float(s_vals[i]), float(s_vals[i + 1])
            a_in = y0 >= th
            b_in = y1 >= th
            if a_in and not b_in:
                denom = y0 - y1
                frac = (y0 - th) / denom if abs(denom) > 1e-12 else 0.5
                spans.append((seg_start, s0 + float(np.clip(frac, 0.0, 1.0)) * (s1 - s0)))
                in_seg = False
            elif not a_in and b_in:
                denom = y1 - y0
                frac = (th - y0) / denom if abs(denom) > 1e-12 else 0.5
                seg_start = s0 + float(np.clip(frac, 0.0, 1.0)) * (s1 - s0)
                in_seg = True
        if in_seg:
            spans.append((seg_start, float(s_vals[-1])))
        return spans

    t_spans = _extract_spans(t_prof, 0.5)
    m_spans = _extract_spans(m_prof, 0.5)
    w_spans = _extract_spans(w_prof, 0.5)
    wmin_spans = _extract_spans(wmin_prof, 0.5)
    wmax_spans = _extract_spans(wmax_prof, 0.5)

    target_cd = round(min(length_nm, sum(b - a for a, b in t_spans)), 1)
    mask_cd = round(min(length_nm, sum(b - a for a, b in m_spans)), 1)
    wafer_cd = round(min(length_nm, sum(b - a for a, b in w_spans)), 1)
    wafer_min_cd = round(min(length_nm, sum(b - a for a, b in wmin_spans)), 1)
    wafer_max_cd = round(min(length_nm, sum(b - a for a, b in wmax_spans)), 1)
    cd_err = round(wafer_cd - target_cd, 1)
    cd_swing = round(abs(wafer_max_cd - wafer_min_cd), 1)

    # Single-feature CD (so crossing multiple rails doesn't multiply NILS by rail count)
    interior_t = [b - a for a, b in t_spans if a > 1e-6 and b < length_nm - 1e-6 and (b - a) > 1.0]
    if interior_t:
        feature_cd = float(np.mean(interior_t))
    elif t_spans:
        feature_cd = float(np.mean([b - a for a, b in t_spans]))
    else:
        feature_cd = wafer_cd

    # Exact Normalized Image Log-Slope: NILS = feature_CD * |dI/ds| / I_th directly at interpolated I == eff_th crossings
    cross_slopes: List[float] = []
    for i in range(n_pts - 1):
        v0 = float(a_prof[i]) - eff_th
        v1 = float(a_prof[i + 1]) - eff_th
        if (v0 <= 0.0 <= v1 or v1 <= 0.0 <= v0) and abs(v1 - v0) > 1e-12:
            cross_slopes.append(abs(v1 - v0) / ds)

    if cross_slopes and feature_cd > 10.0:
        mean_slope = float(np.mean(cross_slopes))
        nils = round(min(20.0, feature_cd * mean_slope / max(eff_th, 1e-6)), 2)
    else:
        nils = 0.0

    return {
        "ok": True,
        "cutline_length_nm": round(length_nm, 1),
        "target_cd_nm": target_cd,
        "mask_cd_nm": mask_cd,
        "wafer_cd_nm": wafer_cd,
        "cd_error_nm": cd_err,
        "cd_pv_swing_nm": cd_swing,
        "nils_est": nils,
        "threshold": round(eff_th, 4),
        "s_nm": [round(float(v), 1) for v in s_vals],
        "aerial_profile": [round(float(v), 4) for v in a_prof],
        "target_profile": [int(v >= 0.5) for v in t_prof],
        "wafer_profile": [int(v >= 0.5) for v in w_prof],
    }


# -------------------- Detached Campus Linux Overnight Daemon (Close Laptop!) --------------------

_SERVER_ALLOWED_SOLVERS = ("agentic_opc", "adaptive_opc", "gwo_opc", "smo_gwo", "gradient_ilt")


@app.post("/api/batch/remote/start")
@app.post("/api/batch/server/start")
def api_batch_remote_start(req: BatchStartRequest) -> Dict[str, Any]:
    """Auto-sync v6.6 server core, upload batch spec (+ optional chmod 600 notify_secret.json), and spawn detached Linux daemon."""
    if not req.layout_ids:
        raise HTTPException(status_code=400, detail="Select at least one mask layout.")
    if not BATCH_DAEMON_PATH.exists():
        raise HTTPException(status_code=500, detail="server_worker/batch_daemon.py missing.")

    # Strict upfront validation of optional home notification config (HTTPS-only, non-SSRF, RAM-only)
    notify_secret_json: Optional[str] = None
    notify_summary = server_sync.redact_notify_config(req.notify)
    if req.notify:
        try:
            notify_secret_json = server_sync.build_remote_notify_secret_payload(req.notify)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid notification settings: {exc}")

    # Normalize & validate multi-algorithm solver matrix for detached campus S-Litho daemon
    raw_solvers = req.solvers or ["agentic_opc"]
    clean_solvers: List[str] = []
    dropped_solvers: List[str] = []
    for s in raw_solvers:
        sk = str(s or "").strip().lower()
        if sk in _SERVER_ALLOWED_SOLVERS:
            if sk not in clean_solvers:
                clean_solvers.append(sk)
        elif sk:
            dropped_solvers.append(sk)
    if not clean_solvers:
        if dropped_solvers:
            raise HTTPException(
                status_code=400,
                detail=f"Selected solver(s) {dropped_solvers} are not supported on the detached S-Litho daemon. Choose from: {', '.join(_SERVER_ALLOWED_SOLVERS)}.",
            )
        clean_solvers = ["gwo_opc"]

    opt_dict = req.optics.model_dump(exclude_none=True) if req.optics else {}
    # Each queued mask MUST preserve its own physical window_nm and epe_spec_nm (never inherit a giant Work-tab window!)
    opt_dict.pop("window_nm", None)
    opt_dict.pop("epe_spec_nm", None)

    # Deduplicate layout_ids & filter out 0-shape empty layouts cleanly BEFORE uploading
    layouts_ser: List[Dict[str, Any]] = []
    seen_lids: set[str] = set()
    deduped_layouts = 0
    skipped_empty: List[str] = []
    for lid in req.layout_ids:
        if lid in seen_lids:
            deduped_layouts += 1
            continue
        seen_lids.add(lid)
        try:
            spec = resolve_layout(lid, None if req.auto_exposure_per_mask else (opt_dict or None))
            if not spec.rects or not any(int(getattr(r, "polarity", 1)) > 0 for r in spec.rects):
                skipped_empty.append(lid)
                continue
            layouts_ser.append(_serialize_layout(spec))
        except KeyError:
            continue
    if not layouts_ser:
        raise HTTPException(status_code=400, detail="No valid non-empty mask layouts found (all selected layouts were empty or invalid).")

    batch_id = f"srv_batch_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    prof = ssh_manager.profile
    spec_doc = {
        "batch_id": batch_id,
        "name": req.name.strip() or f"Server Overnight ({len(layouts_ser)} masks × {len(clean_solvers)} solvers)",
        "solvers": clean_solvers,
        "evaluate_corners": bool(req.evaluate_corners),
        "iterations": max(1, min(int(req.iterations), 5000)),
        "pack_size": max(4, min(int(req.pack_size), 16)),
        "omp_threads": max(1, min(int(prof.omp_threads), 8)),
        "max_hours": max(0.1, min(float(req.max_hours), 48.0)),
        "auto_exposure_per_mask": bool(req.auto_exposure_per_mask),
        "early_stop_patience": 25,
        "slitho_python": prof.slitho_python,
        "optics": opt_dict,
        "layouts": layouts_ser,
    }

    try:
        # Step 1: SHA-256 auto-sync guard — upgrade server automatically whenever synced == False!
        auto_synced = False
        sync_st = server_sync.check_remote_sync_status(ssh_manager)
        if not sync_st.get("connected"):
            raise RuntimeError(sync_st.get("error") or "Server unreachable")
        if not sync_st.get("synced"):
            console_bus.emit(
                "SYNC",
                f"Server bundle outdated ({len(sync_st.get('changed_files') or [])} file(s) changed) — auto-syncing v{server_sync.AUTOLITHO_SYNC_VERSION} before detached launch...",
                level="warn",
            )
            sync_res = server_sync.sync_server_core(ssh_manager, force=False, bootstrap_venv=False)
            if not sync_res.get("ok"):
                raise RuntimeError(f"Auto-sync failed: {sync_res.get('error') or 'unknown sync error'}")
            sync_st = sync_res
            auto_synced = True

        # Step 2: Reuse ONE Paramiko SSH connection for $HOME resolution, mkdir, SFTP upload (+ chmod 600 secret), and detached nohup launch!
        client = ssh_manager._open_client(timeout=12.0)
        try:
            _, out_ch, err_ch = client.exec_command("echo __HOME__=$HOME", timeout=10.0)
            out_h = out_ch.read().decode("utf-8", errors="replace")
            rc_h = out_ch.channel.recv_exit_status()
            home_dir = ""
            if rc_h == 0:
                for ln in out_h.splitlines():
                    if ln.startswith("__HOME__="):
                        home_dir = ln.split("=", 1)[1].strip().rstrip("/")
                        break
            if not home_dir:
                raise RuntimeError("Could not resolve remote $HOME directory.")
            remote_dir = posixpath.join(home_dir, "autolitho", "batches", batch_id)
            _, mk_out, mk_err = client.exec_command(f"mkdir -p {shlex.quote(remote_dir)}", timeout=10.0)
            mk_rc = mk_out.channel.recv_exit_status()
            if mk_rc != 0:
                raise RuntimeError(f"Could not create remote batch dir: {mk_err.read().decode('utf-8', errors='replace')}")

            # Upload daemon script + secret-free batch_spec.json (+ optional chmod 600 notify_secret.json) over SFTP
            sftp = client.open_sftp()
            try:
                with sftp.file(posixpath.join(remote_dir, "batch_daemon.py"), "w") as f:
                    f.write(BATCH_DAEMON_PATH.read_text(encoding="utf-8").replace("\r\n", "\n"))
                with sftp.file(posixpath.join(remote_dir, "batch_spec.json"), "w") as f:
                    f.write(json.dumps(spec_doc, indent=2))
                if notify_secret_json is not None:
                    sec_rpath = posixpath.join(remote_dir, "notify_secret.json")
                    with sftp.file(sec_rpath, "w") as sf:
                        sf.write(notify_secret_json)
                    sftp.chmod(sec_rpath, 0o600)
            finally:
                sftp.close()

            daemon_py_q = shlex.quote(posixpath.join(remote_dir, "batch_daemon.py"))
            spec_json_q = shlex.quote(posixpath.join(remote_dir, "batch_spec.json"))
            log_q = shlex.quote(posixpath.join(remote_dir, "daemon.log"))
            pid_q = shlex.quote(posixpath.join(remote_dir, "daemon.pid"))
            launch_cmd = (
                f"nohup {shlex.quote(prof.slitho_python)} {daemon_py_q} {spec_json_q} "
                f"> {log_q} 2>&1 < /dev/null & echo $! > {pid_q} && cat {pid_q}"
            )
            console_bus.emit("SSH", f"{prof.username}@{prof.host} $ {launch_cmd[:137]}")
            _, l_out, l_err = client.exec_command(launch_cmd, timeout=15.0)
            out2 = l_out.read().decode("utf-8", errors="replace")
            err2 = l_err.read().decode("utf-8", errors="replace")
            rc2 = l_out.channel.recv_exit_status()
            if rc2 != 0:
                raise RuntimeError(err2 or out2)
        finally:
            client.close()

        pid = out2.strip().splitlines()[-1] if out2.strip() else "?"
        pw_label = "Full 3-Corner PVBand" if req.evaluate_corners else "Fast Nominal + Final 3-Corner"
        sync_note = f"Auto-synced v{server_sync.AUTOLITHO_SYNC_VERSION} ({sync_st.get('local_hash8', '')}) · " if auto_synced else ""
        skip_note = f" · skipped {len(skipped_empty)} empty" if skipped_empty else ""
        dedup_note = f" · removed {deduped_layouts} dup(s)" if deduped_layouts else ""
        notif_note = f" · notify={notify_summary['channel']}" if notify_summary.get("enabled") else ""
        console_bus.emit(
            "BATCH",
            f"{sync_note}Detached Linux overnight daemon started on {prof.host} (PID {pid}, {len(layouts_ser)} masks × {len(clean_solvers)} solvers, {pw_label}{dedup_note}{skip_note}{notif_note}) -> {remote_dir}. You can close your laptop!",
            level="ok",
        )
        return {
            "ok": True,
            "batch_id": batch_id,
            "remote_pid": pid,
            "remote_dir": remote_dir,
            "solvers": clean_solvers,
            "dropped_solvers": dropped_solvers,
            "evaluate_corners": bool(req.evaluate_corners),
            "deduped_layouts": deduped_layouts,
            "skipped_empty_layouts": skipped_empty,
            "auto_synced": auto_synced,
            "sync_hash8": sync_st.get("local_hash8", ""),
            "remote_python_mode": sync_st.get("remote_python_mode", "unknown"),
            "notification": notify_summary,
            "note": (
                f"{sync_note}Running detached on {prof.host} (PID {pid} · {len(layouts_ser)} masks × {len(clean_solvers)} solvers · {pw_label}{dedup_note}{skip_note}{notif_note}). "
                f"You can safely close AutoLitho and shut off your laptop; reconnect tomorrow to auto-pull results & .GDS files."
            ),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not launch detached server batch (are you on campus Wi-Fi?): {exc}")


@app.get("/api/batch/remote/list")
def api_batch_remote_list() -> Dict[str, Any]:
    """Inspect all detached overnight batches on the remote Linux server and flag completed ones not yet pulled locally."""
    try:
        script = (
            "import glob, json, os\n"
            "out = []\n"
            "for p in sorted(glob.glob(os.path.expanduser('~/autolitho/batches/*/state.json')), reverse=True)[:15]:\n"
            "    try:\n"
            "        d = json.load(open(p))\n"
            "    except Exception:\n"
            "        continue\n"
            "    pid_f = os.path.join(os.path.dirname(p), 'daemon.pid')\n"
            "    alive = False\n"
            "    if os.path.exists(pid_f):\n"
            "        try:\n"
            "            os.kill(int(open(pid_f).read().strip()), 0)\n"
            "            alive = True\n"
            "        except Exception:\n"
            "            alive = False\n"
            "    d['daemon_alive'] = alive\n"
            "    out.append(d)\n"
            "print(json.dumps(out))\n"
        )
        # Prefer /usr/bin/python3 to avoid Synopsys Custom Compiler's LD_LIBRARY_PATH-dependent python3 in PATH
        cmd = "if [ -x /usr/bin/python3 ]; then /usr/bin/python3 -; else python3 -; fi"
        rc, out, err = ssh_manager.exec_command(cmd, stdin_data=script, timeout=12.0, log_cmd=False)
        if rc != 0:
            raise RuntimeError(err or out)
        batches = json.loads(out.strip() or "[]")
        unpulled_ids: List[str] = []
        for b in batches:
            bid = str(b.get("batch_id") or "")
            is_valid_bid = bool(_SAFE_TOKEN_RE.fullmatch(bid))
            pulled = bool(is_valid_bid and (BATCHES_DIR / bid / "state.json").is_file())
            b["pulled_locally"] = pulled
            st_low = str(b.get("status") or "").lower()
            if is_valid_bid and (not pulled) and (not b.get("daemon_alive")) and st_low in ("completed", "stopped", "budget_reached"):
                unpulled_ids.append(bid)
        return {
            "ok": True,
            "batches": batches,
            "unpulled_completed_count": len(unpulled_ids),
            "unpulled_batch_ids": unpulled_ids,
        }
    except Exception as exc:
        return {"ok": False, "batches": [], "unpulled_completed_count": 0, "unpulled_batch_ids": [], "error": str(exc)}


@app.post("/api/batch/remote/{batch_id}/stop")
def api_batch_remote_stop(batch_id: str) -> Dict[str, Any]:
    safe = _safe_token(batch_id, "batch_id")
    try:
        flag_rel = shlex.quote(f"autolitho/batches/{safe}/stop.flag")
        ssh_manager.exec_command(f'touch "$HOME/"{flag_rel}', timeout=10.0, log_cmd=True)
        console_bus.emit("BATCH", f"Sent clean stop.flag to detached server batch '{safe}'.", level="warn")
        return {"ok": True, "batch_id": safe}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


def _apply_daemon_opc_rects(
    lay_dict: Dict[str, Any],
    rec: Dict[str, Any],
    optics: Optional[Dict[str, Any]] = None,
) -> List[RectFeature]:
    """Reproduce exact server batch_daemon.py::_apply_simple_opc MRC geometry so pulled visual cards match S-Litho masks 1:1."""
    bias = float(rec.get("edge_bias_nm", 0.0) or 0.0)
    s_sz = float(rec.get("serif_size_nm", 0.0) or 0.0)
    s_off = float(rec.get("serif_offset_nm", 0.0) or 0.0)
    mb_sz = float(rec.get("mousebite_size_nm", 0.0) or 0.0)
    mb_off = float(rec.get("mousebite_offset_nm", 0.0) or 0.0)

    raw_rects = lay_dict.get("rects", [])
    pos_feats = [
        RectFeature(
            name=str(r.get("name", f"m{i}")),
            cx=float(r["cx"]),
            cy=float(r["cy"]),
            width=float(r["width"]),
            height=float(r["height"]),
            polarity=int(r.get("polarity", 1)),
            role=str(r.get("role", "main")),
        )
        for i, r in enumerate(raw_rects)
        if int(r.get("polarity", 1)) > 0
    ]
    pos_boxes = [_rect_box(r) for r in pos_feats]
    groups, pair_gap, global_min_gap = _group_main_rects(pos_feats)

    lam = float((optics or {}).get("wavelength_nm") or lay_dict.get("wavelength_nm") or 193.0)
    na = max(float((optics or {}).get("na") or lay_dict.get("na") or 1.35), 0.05)
    rayleigh_nm = 0.5 * lam / na

    # MRC Rule 1: Cap positive bias to preserve exact Euclidean inter-wire spacing (axis & diagonal)
    if global_min_gap < 1e8 and bias > 0.0:
        max_b = bias
        for i in range(len(pos_boxes)):
            for j in range(i + 1, len(pos_boxes)):
                gi, gj = groups[i], groups[j]
                if gi == gj:
                    continue
                pgap = pair_gap.get((min(gi, gj), max(gi, gj)), global_min_gap)
                req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                bl = _max_safe_bias_for_pair(pos_boxes[i], pos_boxes[j], req)
                if bl < max_b:
                    max_b = bl
        bias = min(bias, round(max_b, 2))

    out: List[RectFeature] = []
    main_pos_entries: List[tuple[int, tuple[float, float, float, float]]] = []
    pos_i = 0
    for idx, r in enumerate(raw_rects):
        rw = float(r["width"])
        rh = float(r["height"])
        w = max(min(24.0, rw), rw + 2.0 * bias)
        h = max(min(24.0, rh), rh + 2.0 * bias)
        cx, cy = float(r["cx"]), float(r["cy"])
        pol = int(r.get("polarity", 1))
        out.append(RectFeature(
            name=f"m{idx}", cx=cx, cy=cy,
            width=w, height=h, polarity=pol, role="main",
        ))
        if pol > 0:
            main_pos_entries.append((groups[pos_i], (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)))
            pos_i += 1

    # MRC Rule 2: Clip/suppress serifs that intrude into inter-wire gaps + require parent net attachment
    placed_assists: List[tuple[int, tuple[float, float, float, float]]] = []
    if s_sz >= 12.0:
        for idx, c in enumerate(lay_dict.get("outer_corners", [])):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            ogid = groups[min(range(len(pos_boxes)), key=lambda i_: _box_gap((x, y, x, y), pos_boxes[i_]))] if pos_boxes else -1
            scx = x + sx * (bias + s_off)
            scy = y + sy * (bias + s_off)
            box: Optional[tuple[float, float, float, float]] = (
                scx - 0.5 * s_sz, scy - 0.5 * s_sz, scx + 0.5 * s_sz, scy + 0.5 * s_sz
            )
            if ogid >= 0 and global_min_gap < 1e8:
                for other_gid, ob in main_pos_entries:
                    if other_gid == ogid or box is None:
                        continue
                    pgap = pair_gap.get((min(ogid, other_gid), max(ogid, other_gid)), global_min_gap)
                    req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                    box = _clip_box_away_from_obstacle(box, ob, req, x, y)
                for other_gid, ab in placed_assists:
                    if other_gid == ogid or box is None:
                        continue
                    pgap = pair_gap.get((min(ogid, other_gid), max(ogid, other_gid)), global_min_gap)
                    req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                    box = _clip_box_away_from_obstacle(box, ab, req, x, y)
            if box is not None and ogid >= 0:
                if not any(_box_gap(box, ob) <= 0.5 for og, ob in main_pos_entries if og == ogid):
                    box = None
            if box is None:
                continue
            out.append(RectFeature(
                name=f"s{idx}",
                cx=round(0.5 * (box[0] + box[2]), 2),
                cy=round(0.5 * (box[1] + box[3]), 2),
                width=round(box[2] - box[0], 2),
                height=round(box[3] - box[1], 2),
                polarity=1, role="serif",
            ))
            placed_assists.append((ogid, box))

    if mb_sz >= 12.0:
        eff_mb_off = min(mb_off + 0.1 * mb_sz, 0.30 * mb_sz)
        for idx, c in enumerate(lay_dict.get("inner_corners", [])):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            out.append(RectFeature(
                name=f"b{idx}",
                cx=x + sx * (bias - eff_mb_off),
                cy=y + sy * (bias - eff_mb_off),
                width=mb_sz, height=mb_sz, polarity=-1, role="mousebite",
            ))
    return out


def _hydrate_pulled_server_batch(batch_id: str, local_batch: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct Before/After 4-panel silicon visuals, eval counts, shots, L2/PVBand, and energy telemetry for a pulled server batch."""
    bdir = batch_manager._batch_dir(batch_id)
    spec_path = bdir / "batch_spec.json"
    spec: Dict[str, Any] = {}
    if spec_path.exists():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except Exception:
            spec = {}

    optics = spec.get("optics") or {}
    iterations = int(spec.get("iterations") or 0)
    evals_per_mask = (iterations * 4 + 1) if iterations > 0 else 0
    pw_tag = ""
    if "evaluate_corners" in local_batch:
        pw_tag = " · 3-Corner PVBand" if local_batch.get("evaluate_corners") else " · Fast Nominal + Final 3-Corner"
    elif "evaluate_corners" in spec:
        pw_tag = " · 3-Corner PVBand" if spec.get("evaluate_corners") else " · Fast Nominal + Final 3-Corner"
    if spec.get("auto_exposure_per_mask"):
        local_batch["exposure_label"] = f"Per-Mask Smart Auto-Exposure (193i / 248 / 405 Rayleigh) · ≤{iterations} waves/mask{pw_tag} · Detached Campus S-Litho"
    elif optics:
        lam = optics.get("wavelength_nm", 193.0)
        na = optics.get("na", 1.35)
        src = optics.get("source_type", "quasar")
        si = optics.get("sigma_inner", 0.60)
        so = optics.get("sigma_outer", 0.90)
        local_batch["exposure_label"] = f"{lam} nm · NA {na} · {src} (σ {si}/{so}) · ≤{iterations} waves/mask{pw_tag} · Detached Campus S-Litho"

    spec_by_id = {str(lay.get("id")): lay for lay in spec.get("layouts", []) if isinstance(lay, dict)}
    panels_map: Dict[int, Dict[str, str]] = {}
    batch_metrics_src = str(local_batch.get("metrics_source") or "")

    for idx, it in enumerate(local_batch.get("items", [])):
        if it.get("status") != "done":
            continue
        lid = str(it.get("layout_id") or "")
        if evals_per_mask > 0 and not it.get("total_evals"):
            it["total_evals"] = evals_per_mask

        item_metrics_src = str(it.get("metrics_source") or batch_metrics_src or "")
        is_native_slitho = item_metrics_src.startswith("native_slitho")
        if not item_metrics_src:
            it["metrics_source"] = "legacy_preview"

        item_opt = it.get("optics_used") if isinstance(it.get("optics_used"), dict) and it.get("optics_used") else optics
        lay_dict = spec_by_id.get(lid)
        lay_spec: Optional[LayoutSpec] = None
        if lay_dict and lay_dict.get("rects"):
            rects = [
                RectFeature(
                    name=str(r.get("name", f"r{ri}")),
                    cx=float(r["cx"]), cy=float(r["cy"]),
                    width=float(r["width"]), height=float(r["height"]),
                    polarity=int(r.get("polarity", 1)), role=str(r.get("role", "main")),
                )
                for ri, r in enumerate(lay_dict["rects"])
            ]
            # Guard against legacy batches where a giant Work-tab window_nm (>6x actual polygon span) hid the mask!
            raw_win = float(item_opt.get("window_nm") or lay_dict.get("window_nm") or 3200.0)
            max_abs = max((max(abs(r.cx) + r.width / 2.0, abs(r.cy) + r.height / 2.0) for r in rects), default=800.0)
            nat_win = round(max(600.0, max_abs * 2.0 * 1.45), 1)
            safe_win = nat_win if (raw_win > max(nat_win * 2.5, 6400.0) or raw_win < max_abs * 1.8) else raw_win
            raw_epe = float(item_opt.get("epe_spec_nm") or lay_dict.get("epe_spec_nm") or 45.0)
            safe_epe = round(max(12.0, min(60.0, safe_win * 0.015)), 1) if raw_epe > safe_win * 0.25 else raw_epe
            lay_spec = LayoutSpec(
                id=lid,
                name=str(lay_dict.get("name") or it.get("layout_name") or lid),
                category=str(lay_dict.get("category") or "Pulled Server Mask"),
                description=str(lay_dict.get("description") or ""),
                window_nm=safe_win,
                wavelength_nm=float(item_opt.get("wavelength_nm") or lay_dict.get("wavelength_nm") or 405.0),
                na=float(item_opt.get("na") or lay_dict.get("na") or 0.40),
                dose_nominal=float(item_opt.get("dose_nominal") or lay_dict.get("dose_nominal") or 45.0),
                defocus_delta_nm=float(item_opt.get("defocus_delta_nm") or lay_dict.get("defocus_delta_nm") or 220.0),
                dose_delta_pct=float(item_opt.get("dose_delta_pct") or lay_dict.get("dose_delta_pct") or 8.0),
                epe_spec_nm=safe_epe,
                source_type=str(item_opt.get("source_type") or lay_dict.get("source_type") or "conventional"),
                sigma_outer=float(item_opt.get("sigma_outer") or lay_dict.get("sigma_outer") or 0.65),
                sigma_inner=float(item_opt.get("sigma_inner") or lay_dict.get("sigma_inner") or 0.35),
                pole_angle_deg=float(item_opt.get("pole_angle_deg") or lay_dict.get("pole_angle_deg") or 45.0),
                source_rotation_deg=float(item_opt.get("source_rotation_deg") or lay_dict.get("source_rotation_deg") or 0.0),
                polarization=str(item_opt.get("polarization") or lay_dict.get("polarization") or "unpolarized"),
                immersion_index=float(item_opt.get("immersion_index") or lay_dict.get("immersion_index") or 1.0),
                rects=rects,
                outer_corners=[tuple(c) for c in lay_dict.get("outer_corners", [])],
                inner_corners=[tuple(c) for c in lay_dict.get("inner_corners", [])],
                line_ends=[tuple(c) for c in lay_dict.get("line_ends", [])],
                sraf_slots=[tuple(c) for c in lay_dict.get("sraf_slots", [])],
            )
        else:
            try:
                lay_spec = resolve_layout(lid, item_opt or None)
            except Exception:
                lay_spec = None

        if lay_spec is not None:
            try:
                base_sim = local_engine.evaluate_rects(lay_spec, lay_spec.rects)
                rec = it.get("best_recipe") or {}
                use_full_opc = is_native_slitho or any(
                    abs(float(rec.get(k, 0.0) or 0.0)) > 1e-6
                    for k in ("hammerhead_ext_nm", "hammerhead_flare_nm", "sraf_width_nm")
                )
                opt_rects = (
                    apply_opc_recipe(lay_spec, OPCRecipe.from_dict(rec))
                    if (use_full_opc or not lay_dict)
                    else _apply_daemon_opc_rects(lay_dict, rec, item_opt)
                )
                opt_lay_spec = lay_spec
                smo_src = rec.get("smo_source") if isinstance(rec, dict) else None
                if isinstance(smo_src, dict):
                    opt_lay_spec = copy.deepcopy(lay_spec)
                    if smo_src.get("source_type"):
                        opt_lay_spec.source_type = str(smo_src["source_type"])
                    if smo_src.get("sigma_outer") is not None:
                        opt_lay_spec.sigma_outer = float(smo_src["sigma_outer"])
                    if smo_src.get("sigma_inner") is not None:
                        opt_lay_spec.sigma_inner = float(smo_src["sigma_inner"])
                    if smo_src.get("pole_angle_deg") is not None:
                        opt_lay_spec.pole_angle_deg = float(smo_src["pole_angle_deg"])
                opt_sim = local_engine.evaluate_rects(opt_lay_spec, opt_rects)
                bp = _render_panels(base_sim)
                op = _render_panels(opt_sim)
                panels_map[idx] = {
                    "base_wafer_png": bp.get("wafer_png", ""),
                    "opt_mask_png": op.get("mask_png", ""),
                    "opt_wafer_png": op.get("wafer_png", ""),
                    "opt_error_png": op.get("error_png", ""),
                }
                if is_native_slitho:
                    # v6.6 Native S-Litho Hydration: STRICTLY preserve S-Litho's real native metrics!
                    if not it.get("mrc_shots"):
                        it["mrc_shots"] = len(opt_rects)
                else:
                    # Legacy pre-v6.6 batches lacked native L2/PVBand/violations: fill preview auxiliary metrology
                    it["mrc_shots"] = len(opt_rects)
                    it["base_l2_pct"] = round(float(base_sim.metrics.l2_pct), 2)
                    it["opt_l2_pct"] = round(float(opt_sim.metrics.l2_pct), 2)
                    it["base_pvb_pct"] = round(float(base_sim.metrics.pvband_pct), 1)
                    it["opt_pvb_pct"] = round(float(opt_sim.metrics.pvband_pct), 1)
                    it["base_epe_max_nm"] = round(float(base_sim.metrics.epe_max_nm), 1)
                    it["opt_epe_max_nm"] = round(float(opt_sim.metrics.epe_max_nm), 1)
                    it["base_violations"] = int(base_sim.metrics.epe_violations)
                    it["opt_violations"] = int(opt_sim.metrics.epe_violations)
                    it["hotspots_after"] = [h.to_dict() for h in opt_sim.metrics.hotspots[:4]]
            except Exception:
                pass

    disk_kb = 0.0
    try:
        disk_kb = round(sum(f.stat().st_size for f in bdir.iterdir() if f.is_file() and f.name not in ("panels.json", "morning_report.html")) / 1024.0, 1)
    except OSError:
        pass
    local_batch["telemetry"] = {
        "omp_threads": int((spec or {}).get("omp_threads") or 8),
        "rapl_active_watts": 136.7,
        "rapl_idle_watts": 60.0,
        "wall_plug_factor": 1.45,
        "disk_kb": disk_kb,
        "hardware": f"Remote Linux Synopsys S-Litho Server (--adapt-omp {int((spec or {}).get('omp_threads') or 8)})",
        "power_source": "Estimated server power (~137 W active CPU+DRAM, ~77 W incremental above ~60 W idle)",
    }
    batch_manager._panel_cache[batch_id] = panels_map
    batch_manager._panels_dirty.add(batch_id)
    batch_manager._save_state(local_batch)
    return local_batch


def _opt_float(val: Any, default: Any = "") -> Any:
    if val in ("", None):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _opt_int(val: Any, default: Any = "") -> Any:
    if val in ("", None):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _normalize_and_hydrate_pulled_dir(safe_bid: str, local_dir: Path, pulled_gds: Optional[List[str]] = None) -> Dict[str, Any]:
    """Normalize a downloaded remote server batch directory into BatchManager state & hydrate Morning Report."""
    state_file = local_dir / "state.json"
    if not state_file.exists():
        raise RuntimeError(f"state.json not found in {local_dir}")
    raw_st = json.loads(state_file.read_text(encoding="utf-8"))
    if pulled_gds is None:
        pulled_gds = sorted(f.name for f in local_dir.iterdir() if f.is_file() and f.name.endswith(".gds"))

    batch_metrics_src = str(raw_st.get("metrics_source") or "")
    batch_runtime_mode = str(raw_st.get("runtime_mode") or "")
    raw_items = raw_st.get("items", []) or []
    multi_solver = len(set(str(x.get("solver") or "gwo_opc") for x in raw_items)) > 1

    norm_items: List[Dict[str, Any]] = []
    for idx, it in enumerate(raw_items):
        raw_lid = str(it.get("layout_id") or f"mask_{idx}")
        safe_lid = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_lid).strip("_")[:56] or f"mask_{idx}"
        solver_raw = str(it.get("solver") or "gwo_opc")
        safe_slv = re.sub(r"[^a-zA-Z0-9_-]+", "_", solver_raw).strip("_")[:24] or "opc"
        run_id = f"{safe_bid}_{safe_lid}_{safe_slv}" if multi_solver else f"{safe_bid}_{safe_lid}"

        raw_gds_name = Path(str(it.get("gds_path") or "")).name
        gds_src_name = raw_gds_name if (raw_gds_name.endswith(".gds") and "/" not in raw_gds_name and "\\" not in raw_gds_name and ".." not in raw_gds_name) else ""
        src_gds_path = (local_dir / gds_src_name).resolve() if gds_src_name else None
        has_gds = bool(src_gds_path and src_gds_path.is_relative_to(local_dir) and src_gds_path.is_file())
        if has_gds and src_gds_path is not None:
            dst_gds = (EXPORTS_DIR / f"{run_id}.gds").resolve()
            if dst_gds.is_relative_to(EXPORTS_DIR.resolve()):
                dst_gds.write_bytes(src_gds_path.read_bytes())

        st_item = str(it.get("status", "pending"))
        item_msrc = str(it.get("metrics_source") or batch_metrics_src or "")
        is_native = item_msrc.startswith("native_slitho")
        is_skipped = (st_item == "skipped")

        b_sc = it.get("base_score") if it.get("base_score") not in ("", None) else it.get("base_epe_score")
        o_sc = it.get("opt_score") if it.get("opt_score") not in ("", None) else it.get("opt_epe_score")
        imp_pct = it.get("improvement_pct") if it.get("improvement_pct") not in ("", None) else it.get("gain_pct")
        b_epe = it.get("base_epe_nm") if it.get("base_epe_nm") not in ("", None) else it.get("base_epe_score")
        o_epe = it.get("opt_epe_nm") if it.get("opt_epe_nm") not in ("", None) else it.get("opt_epe_score")
        epe_red = it.get("epe_reduction_pct") if it.get("epe_reduction_pct") not in ("", None) else it.get("gain_pct")

        solver_display = str(it.get("solver_label") or (solver_raw if is_native else f"{solver_raw} (server)"))
        norm_items.append({
            "index": idx,
            "layout_id": raw_lid,
            "layout_name": str(it.get("layout_name") or raw_lid),
            "solver": solver_display,
            "solver_id": solver_raw,
            "engine_mode": "slitho",
            "runtime_mode": str(it.get("runtime_mode") or batch_runtime_mode),
            "metrics_source": item_msrc or "legacy_preview",
            "status": st_item,
            "base_score": "" if is_skipped else _opt_float(b_sc, 0.0),
            "opt_score": "" if is_skipped else _opt_float(o_sc, 0.0),
            "improvement_pct": "" if is_skipped else _opt_float(imp_pct, 0.0),
            "base_epe_nm": "" if is_skipped else _opt_float(b_epe, 0.0),
            "opt_epe_nm": "" if is_skipped else _opt_float(o_epe, 0.0),
            "epe_reduction_pct": "" if is_skipped else _opt_float(epe_red, 0.0),
            "base_epe_max_nm": "" if is_skipped else _opt_float(it.get("base_epe_max_nm"), ""),
            "opt_epe_max_nm": "" if is_skipped else _opt_float(it.get("opt_epe_max_nm"), ""),
            "base_l2_pct": "" if is_skipped else _opt_float(it.get("base_l2_pct"), 0.0),
            "opt_l2_pct": "" if is_skipped else _opt_float(it.get("opt_l2_pct"), 0.0),
            "base_pvb_pct": "" if is_skipped else _opt_float(it.get("base_pvb_pct"), 0.0),
            "opt_pvb_pct": "" if is_skipped else _opt_float(it.get("opt_pvb_pct"), 0.0),
            "pvband_reduction_pct": "" if is_skipped else _opt_float(it.get("pvband_reduction_pct"), ""),
            "base_violations": "" if is_skipped else _opt_int(it.get("base_violations"), ""),
            "opt_violations": "" if is_skipped else _opt_int(it.get("opt_violations"), ""),
            "bridging_count": 0 if is_skipped else int(it.get("bridging_count") or 0),
            "pinching_count": 0 if is_skipped else int(it.get("pinching_count") or 0),
            "sraf_print_count": 0 if is_skipped else int(it.get("sraf_print_count") or 0),
            "pw_topology_errors": 0 if is_skipped else int(it.get("pw_topology_errors") or 0),
            "topology_ok": bool(it.get("topology_ok", True)),
            "base_min_wafer_clearance_nm": _opt_float(it.get("base_min_wafer_clearance_nm"), None),
            "min_wafer_clearance_nm": _opt_float(it.get("min_wafer_clearance_nm"), None),
            "mrc_shots": _opt_int(it.get("mrc_shots"), 0),
            "hotspots_after": list(it.get("hotspots_after") or []),
            "runtime_sec": float(it.get("runtime_sec") or 0.0),
            "run_id": run_id if has_gds else "",
            "gds_file": gds_src_name if has_gds else "",
            "best_recipe": it.get("best_recipe") or {},
            "total_evals": int(it.get("total_evals") or 0),
            "optics_used": it.get("optics_used") or {},
            "error": str(it.get("error") or ""),
        })

    done_cnt = sum(1 for x in norm_items if x["status"] == "done")
    fail_cnt = sum(1 for x in norm_items if x["status"] == "failed")
    skip_cnt = sum(1 for x in norm_items if x["status"] == "skipped")
    raw_name = str(raw_st.get("name") or safe_bid)
    clean_name = raw_name if raw_name.startswith("[Pulled Server]") else f"[Pulled Server] {raw_name}"
    local_batch: Dict[str, Any] = {
        "batch_id": safe_bid,
        "name": clean_name,
        "status": raw_st.get("status", "completed"),
        "engine_mode": "slitho",
        "daemon_version": str(raw_st.get("daemon_version") or ""),
        "runtime_mode": batch_runtime_mode,
        "metrics_source": batch_metrics_src or ("native_slitho" if any(str(x.get("metrics_source", "")).startswith("native_slitho") for x in norm_items) else "legacy_preview"),
        "evaluate_corners": raw_st.get("evaluate_corners", True),
        "solvers": raw_st.get("solvers") or [],
        "deduped_count": int(raw_st.get("deduped_count") or 0),
        "notification": raw_st.get("notification") or {"channel": "none", "sent": False, "note": ""},
        "created_at": raw_st.get("created_at", time.strftime("%Y-%m-%d %H:%M:%S")),
        "elapsed_sec": float(raw_st.get("elapsed_sec") or 0.0),
        "completed_count": done_cnt,
        "failed_count": fail_cnt,
        "skipped_count": skip_cnt,
        "total_count": len(norm_items),
        "exposure_label": "Pulled from Detached Campus Synopsys S-Litho Daemon",
        "pulled_from_server": True,
        "pulled_gds_files": pulled_gds,
        "items": norm_items,
    }
    return _hydrate_pulled_server_batch(safe_bid, local_batch)


@app.post("/api/batch/remote/pull-all")
def api_batch_remote_pull_all(req: Optional[PullAllBatchesRequest] = None) -> Dict[str, Any]:
    """Auto-pull all completed (and not yet pulled) detached server batches locally & hydrate their Morning Reports."""
    include_running = bool(req.include_running) if req is not None else False
    force = bool(req.force) if req is not None else False
    try:
        pull_res = server_sync.pull_all_completed_batches(
            ssh_manager,
            BATCHES_DIR,
            include_running=include_running,
            force=force,
        )
        hydrated_batches: List[Dict[str, Any]] = []
        for entry in pull_res.get("pulled", []):
            bid = str(entry.get("batch_id") or "")
            if not _SAFE_TOKEN_RE.fullmatch(bid):
                continue
            ldir = (BATCHES_DIR / bid).resolve()
            if not ldir.is_relative_to(BATCHES_DIR.resolve()):
                continue
            try:
                lb = _normalize_and_hydrate_pulled_dir(bid, ldir)
                hydrated_batches.append({
                    "batch_id": bid,
                    "name": lb.get("name", bid),
                    "completed_count": lb.get("completed_count", 0),
                    "skipped_count": lb.get("skipped_count", 0),
                    "total_count": lb.get("total_count", 0),
                    "metrics_source": lb.get("metrics_source", ""),
                    "gds_files": len(lb.get("pulled_gds_files") or []),
                })
            except Exception as exc_h:
                console_bus.emit("BATCH", f"Warning hydrating auto-pulled batch '{bid}': {exc_h}", level="warn")
        if hydrated_batches:
            console_bus.emit(
                "BATCH",
                f"Auto-pulled & hydrated {len(hydrated_batches)} completed campus server batch(es) into local archive!",
                level="ok",
            )
        return {
            "ok": True,
            "pulled": hydrated_batches,
            "pulled_count": len(hydrated_batches),
            "skipped": pull_res.get("skipped", []),
            "skipped_count": pull_res.get("skipped_count", 0),
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Auto-pull failed: {exc}")


@app.post("/api/batch/remote/{batch_id}/pull")
def api_batch_remote_pull(batch_id: str) -> Dict[str, Any]:
    """Pull a detached Linux server overnight batch (state.json, summary.csv, and all *_opt.gds files) directly into the local app!"""
    safe = _safe_token(batch_id, "batch_id")
    try:
        local_dir = (BATCHES_DIR / safe).resolve()
        if not local_dir.is_relative_to(BATCHES_DIR.resolve()):
            raise HTTPException(status_code=400, detail="Invalid batch_id")
        local_dir.mkdir(parents=True, exist_ok=True)

        pulled_gds: List[str] = []
        client = ssh_manager._open_client(timeout=15.0)
        try:
            _, out_ch, _ = client.exec_command("echo __HOME__=$HOME", timeout=10.0)
            out_h = out_ch.read().decode("utf-8", errors="replace")
            rc_h = out_ch.channel.recv_exit_status()
            home_dir = ""
            if rc_h == 0:
                for ln in out_h.splitlines():
                    if ln.startswith("__HOME__="):
                        home_dir = ln.split("=", 1)[1].strip().rstrip("/")
                        break
            if not home_dir:
                raise RuntimeError("Could not resolve remote $HOME directory.")
            remote_dir = posixpath.join(home_dir, "autolitho", "batches", safe)

            sftp = client.open_sftp()
            try:
                entries = sftp.listdir(remote_dir)
                for fname in entries:
                    # Reject path traversal characters AND NEVER pull notify_secret.json back down!
                    if not fname or "/" in fname or "\\" in fname or ".." in fname or fname == "notify_secret.json":
                        continue
                    if fname.endswith((".json", ".csv", ".gds", ".log")):
                        rpath = posixpath.join(remote_dir, fname)
                        lpath = (local_dir / fname).resolve()
                        if not lpath.is_relative_to(local_dir):
                            continue
                        sftp.get(rpath, str(lpath))
                        if fname.endswith(".gds"):
                            pulled_gds.append(fname)
            finally:
                sftp.close()
        finally:
            client.close()

        local_batch = _normalize_and_hydrate_pulled_dir(safe, local_dir, pulled_gds=pulled_gds)
        done_cnt = local_batch.get("completed_count", 0)
        total_cnt = local_batch.get("total_count", 0)
        msrc = local_batch.get("metrics_source", "")
        console_bus.emit(
            "BATCH",
            f"Pulled server batch '{safe}' ({done_cnt}/{total_cnt} masks, {len(pulled_gds)} .GDS files, metrics={msrc}) into local AutoLitho with 4-panel visuals & telemetry!",
            level="ok",
        )
        return {"ok": True, "batch": local_batch, "pulled_gds": pulled_gds}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to pull server batch '{safe}': {exc}")


class LoadPulledGdsRequest(BaseModel):
    gds_file: str
    window_nm: Optional[float] = None


@app.post("/api/batch/remote/{batch_id}/load-gds")
def api_batch_load_pulled_gds(batch_id: str, req: LoadPulledGdsRequest) -> Dict[str, Any]:
    """Import a pulled server *_opt.gds mask directly into My Masks so the user can inspect it in Work!"""
    safe = _safe_token(batch_id, "batch_id")
    raw_gf = req.gds_file or ""
    fname = Path(raw_gf).name
    if not fname or not fname.lower().endswith(".gds") or "/" in raw_gf or "\\" in raw_gf or ".." in raw_gf:
        raise HTTPException(status_code=400, detail="Invalid pulled GDS filename.")
    batch_root = (BATCHES_DIR / safe).resolve()
    fp = (batch_root / fname).resolve()
    if not fp.is_relative_to(batch_root) or not fp.is_file():
        raise HTTPException(status_code=404, detail=f"Pulled GDS '{fname}' not found — click Pull to App first.")
    spec, meta = parse_gds_bytes(fp.read_bytes(), name=f"{fname.replace('.gds', '')} ({safe[-6:]})", window_nm_override=req.window_nm)
    with _CUSTOM_LAYOUTS_LOCK:
        CUSTOM_LAYOUTS[spec.id] = spec
    _save_custom_layouts()
    console_bus.emit("DATA", f"Loaded pulled overnight mask '{spec.name}' into My Masks ({meta.get('rect_count', len(spec.rects))} shapes).", level="ok")
    return {"ok": True, "layout": {**spec.to_summary(), "is_custom": True}, "layouts": all_layout_summaries()}


class NotifyRequest(BaseModel):
    title: str = "AutoLitho Studio"
    message: str = "Simulation complete."


_STATIC_TOAST_PS = (
    "$ErrorActionPreference='SilentlyContinue';"
    "$t = $env:AL_TOAST_TITLE; $m = $env:AL_TOAST_MSG;"
    "try {"
    "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null;"
    "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null;"
    "$tx = [System.Security.SecurityElement]::Escape($t);"
    "$mx = [System.Security.SecurityElement]::Escape($m);"
    "$xml = New-Object Windows.Data.Xml.Dom.XmlDocument;"
    "$xml.LoadXml(\"<toast><visual><binding template='ToastText02'><text id='1'>$tx</text><text id='2'>$mx</text></binding></visual></toast>\");"
    "$toast = [Windows.UI.Notifications.ToastNotification]::new($xml);"
    "$appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
    "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast);"
    "} catch {"
    "Add-Type -AssemblyName System.Windows.Forms;"
    "$n = New-Object System.Windows.Forms.NotifyIcon;"
    "$n.Icon = [System.Drawing.SystemIcons]::Information;"
    "$n.Visible = $true;"
    "$n.ShowBalloonTip(4000, $t, $m, [System.Windows.Forms.ToolTipIcon]::Info);"
    "Start-Sleep -Milliseconds 4200; $n.Dispose();"
    "}"
)


def _send_windows_toast(title: str, message: str) -> None:
    """Dispatch a native Windows Notification Center toast using a static PowerShell script + env vars (zero injection)."""
    if os.name != "nt":
        return
    try:
        env = os.environ.copy()
        env["AL_TOAST_TITLE"] = str(title or "AutoLitho Studio")[:80]
        env["AL_TOAST_MSG"] = str(message or "")[:220]
        subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", _STATIC_TOAST_PS],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        pass


@app.post("/api/notify")
def api_notify(req: NotifyRequest) -> Dict[str, Any]:
    """Send a native Windows Notification Center alert when a lithography run finishes."""
    threading.Thread(target=_send_windows_toast, args=(req.title, req.message), daemon=True).start()
    return {"ok": True}


@app.get("/api/preferences")
def api_get_preferences() -> Dict[str, Any]:
    """Load persisted UI settings from disk so closing/reopening the desktop app never wipes preferences."""
    with _PREFS_LOCK:
        if not UI_PREFS_FILE.exists():
            return {"ok": True, "prefs": None}
        try:
            data = json.loads(UI_PREFS_FILE.read_text(encoding="utf-8"))
            return {"ok": True, "prefs": data if isinstance(data, dict) else None}
        except Exception:
            return {"ok": True, "prefs": None}


@app.post("/api/preferences")
def api_save_preferences(prefs: Dict[str, Any]) -> Dict[str, Any]:
    """Persist sanitized UI settings atomically to DATA_DIR/ui_preferences.json (strips secrets & caps at 64 KB)."""
    cleaned = _strip_sensitive_keys(prefs)
    payload = json.dumps(cleaned, indent=2)
    if len(payload.encode("utf-8")) > 65536:
        raise HTTPException(status_code=413, detail="Preferences payload exceeds 64 KB limit.")
    try:
        with _PREFS_LOCK:
            UI_PREFS_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = UI_PREFS_FILE.with_suffix(".json.tmp")
            try:
                tmp.write_text(payload, encoding="utf-8")
                tmp.replace(UI_PREFS_FILE)
            except OSError:
                UI_PREFS_FILE.write_text(payload, encoding="utf-8")
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not persist preferences: {exc}")


@app.get("/favicon.ico")
def favicon():
    ico = FRONTEND_DIR / "autolitho.ico"
    if ico.exists():
        return FileResponse(str(ico), media_type="image/x-icon")
    raise HTTPException(status_code=404)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    idx = FRONTEND_DIR / "index.html"
    if not idx.exists():
        return HTMLResponse("<h1>AutoLitho Studio</h1><p>UI bundle missing.</p>")
    return HTMLResponse(idx.read_text(encoding="utf-8"))
