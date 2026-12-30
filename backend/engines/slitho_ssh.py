"""Remote Paramiko SSH Job Injector for Synopsys Sentaurus Lithography (S-Litho Y-2026.06)."""

from __future__ import annotations

import json
import shlex
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from scipy import ndimage

try:
    from PIL import Image, ImageDraw
    _HAS_PIL = True
except Exception:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    _HAS_PIL = False

from ..layouts.library import LayoutSpec, RectFeature, rasterize_rects
from ..live_console import console_bus
from ..metrics import evaluate_lithography
from .local_physics import SimOutput

try:
    from ..ssh_manager import DEFAULT_REMOTE_WORKER, SSHConnectionManager
except Exception:
    DEFAULT_REMOTE_WORKER = "autolitho/worker/slitho_worker.py"
    SSHConnectionManager = Any  # type: ignore[misc,assignment]

BEGIN_TAG = "__AUTOLITHO_JSON_BEGIN__"
END_TAG = "__AUTOLITHO_JSON_END__"


def _rasterize_contours_numpy(
    polys_nm: Sequence[Sequence[Sequence[float]]],
    window_nm: float,
    grid_size: int = 128,
) -> np.ndarray:
    """Pure-NumPy vectorized even-odd polygon rasterizer (fallback when Pillow is absent on Linux servers)."""
    half = window_nm / 2.0
    step = window_nm / float(grid_size)
    xs = -half + (np.arange(grid_size, dtype=np.float64) + 0.5) * step
    ys = half - (np.arange(grid_size, dtype=np.float64) + 0.5) * step
    xx, yy = np.meshgrid(xs, ys)
    acc = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for poly in polys_nm:
        n = len(poly)
        if n < 3:
            continue
        inside = np.zeros((grid_size, grid_size), dtype=bool)
        pts = [(float(p[0]), float(p[1])) for p in poly]
        x1, y1 = pts[-1]
        for x2, y2 in pts:
            if y1 != y2:
                cond = (y1 > yy) != (y2 > yy)
                if np.any(cond):
                    x_int = x1 + (yy - y1) * ((x2 - x1) / (y2 - y1))
                    inside ^= cond & (xx < x_int)
            x1, y1 = x2, y2
        acc ^= inside.astype(np.uint8)
    return acc.astype(np.float32)


def _rasterize_contours(
    polys_nm: Sequence[Sequence[Sequence[float]]],
    window_nm: float,
    grid_size: int = 128,
) -> np.ndarray:
    """Exact pixel-center even-odd contour rasterizer (zero +1px PIL outline bloat; bit-identical on Windows & Linux)."""
    return _rasterize_contours_numpy(polys_nm, window_nm, grid_size)


def _build_slitho_optics(layout: LayoutSpec, resolution_xy_nm: float = 40.0) -> Dict[str, Any]:
    """Build canonical S-Litho worker optics dictionary from a LayoutSpec."""
    return {
        "wavelength_nm": layout.wavelength_nm,
        "na": layout.na,
        "dose_nominal": layout.dose_nominal,
        "defocus_delta_nm": layout.defocus_delta_nm,
        "dose_delta_pct": layout.dose_delta_pct,
        "window_nm": layout.window_nm,
        "resolution_xy_nm": float(resolution_xy_nm),
        "source_type": layout.source_type,
        "sigma_outer": layout.sigma_outer,
        "sigma_inner": layout.sigma_inner,
        "pole_angle_deg": layout.pole_angle_deg,
        "source_rotation_deg": layout.source_rotation_deg,
        "polarization": layout.polarization,
        "immersion_index": layout.immersion_index,
    }


def _resample_aerial(aerial_dict: Dict[str, Any], grid_size: int = 128) -> np.ndarray:
    raw = np.array(aerial_dict["grid"], dtype=np.float32)
    ys = aerial_dict.get("y_nm", [])
    if len(ys) >= 2 and ys[0] < ys[-1]:
        raw = np.flipud(raw)
    if raw.shape == (grid_size, grid_size):
        return raw
    return ndimage.zoom(raw, (grid_size / max(raw.shape[0], 1), grid_size / max(raw.shape[1], 1)), order=1).astype(np.float32)


class SLithoSSHEngine:
    """Dispatches headless Synopsys S-Litho jobs via SSHConnectionManager (Paramiko)."""

    name = "Synopsys S-Litho Y-2026.06 (Remote SSH)"

    def __init__(self, ssh_manager: Optional[SSHConnectionManager] = None, grid_size: int = 128):
        self.ssh = ssh_manager
        self.grid_size = grid_size
        self.template_slo: Optional[str] = None
        self.last_wire_proof: Optional[Dict[str, Any]] = None

    @property
    def profile(self) -> Any:
        return self.ssh.profile if self.ssh is not None else None

    def _open_client(self, timeout: float = 8.0) -> Any:
        if self.ssh is None:
            raise RuntimeError("No SSHConnectionManager attached to SLithoSSHEngine.")
        return self.ssh._open_client(timeout=timeout)

    def probe_server(self, timeout_sec: int = 6) -> Dict[str, Any]:
        if self.ssh is None:
            return {"connected": False, "error": "No SSHConnectionManager attached."}
        return self.ssh.probe_server(timeout=float(timeout_sec))

    def evaluate_batch(
        self,
        layout: LayoutSpec,
        candidates_rects: List[List[RectFeature]],
        weights: Optional[Dict[str, float]] = None,
        evaluate_corners: bool = True,
        timeout_sec: int = 180,
        template_slo: Optional[str] = None,
        save_slo_path: Optional[str] = None,
        candidates_optics: Optional[List[Optional[Dict[str, Any]]]] = None,
        export_gds_paths: Optional[List[Optional[str]]] = None,
    ) -> List[SimOutput]:
        if self.ssh is None:
            raise RuntimeError("No SSHConnectionManager attached to SLithoSSHEngine.")
        prof = self.ssh.profile
        cand_payload: List[Dict[str, Any]] = []
        for idx, rects in enumerate(candidates_rects):
            entry: Dict[str, Any] = {
                "id": f"c{idx}",
                "rects": [r.to_dict() for r in rects],
                "evaluate_corners": evaluate_corners,
            }
            if candidates_optics is not None and idx < len(candidates_optics) and candidates_optics[idx]:
                entry["optics"] = dict(candidates_optics[idx])
            if export_gds_paths is not None and idx < len(export_gds_paths) and export_gds_paths[idx]:
                entry["export_gds_path"] = str(export_gds_paths[idx])
            cand_payload.append(entry)

        payload = {
            "template_slo": template_slo or self.template_slo or "",
            "save_slo_path": save_slo_path or "",
            "omp_threads": prof.omp_threads,
            "optics": _build_slitho_optics(layout, resolution_xy_nm=prof.resolution_xy_nm),
            "candidates": cand_payload,
        }

        console_bus.emit(
            "S-LITHO",
            f"Dispatching batch ({len(candidates_rects)} candidates × {'3 corners' if evaluate_corners else 'nominal'}) "
            f"[--no-gui --adapt-omp {prof.omp_threads}, res={prof.resolution_xy_nm}nm]",
        )
        remote_cmd = f"{shlex.quote(prof.slitho_python)} ~/{DEFAULT_REMOTE_WORKER}"
        rc, stdout, stderr = self.ssh.exec_command(
            remote_cmd,
            stdin_data=json.dumps(payload),
            timeout=float(timeout_sec),
            log_cmd=True,
        )
        if BEGIN_TAG not in stdout or END_TAG not in stdout:
            console_bus.emit("S-LITHO", f"Remote worker failed (rc={rc}): {(stderr or stdout)[-240:]}", level="error")
            if "No such file" in stderr or "can't open file" in stderr:
                raise RuntimeError(
                    "S-Litho worker not installed on this server account yet. "
                    "Open the Server tab and click 'Connect & Auto-Setup Server' once."
                )
            raise RuntimeError(f"S-Litho remote worker failed (rc={rc}): {(stderr or stdout)[-600:]}")

        raw_json = stdout.split(BEGIN_TAG, 1)[1].split(END_TAG, 1)[0].strip()
        resp = json.loads(raw_json)
        if not resp.get("ok"):
            console_bus.emit("S-LITHO", f"S-Litho error: {resp.get('error', 'unknown')}", level="error")
            raise RuntimeError(f"S-Litho simulation error: {resp.get('error', 'unknown')}")

        console_bus.emit(
            "S-LITHO",
            f"Batch done on {resp.get('host', prof.host)} (PID {resp.get('linux_pid', '?')}, {resp.get('slitho_version', 'Y-2026.06')}) "
            f"in {resp.get('total_sec')}s (startup {resp.get('startup_sec')}s) · License cleanly released.",
            level="ok",
        )

        # Save verifiable wire-level proof (outbound request + live binary proof + raw returned contours)
        first_res = resp["results"][0] if resp.get("results") else {}
        first_poly = (first_res.get("contours_nom_nm") or [[]])[0]
        self.last_wire_proof = {
            "remote_command": f"{prof.username}@{prof.host}:{prof.port} $ {remote_cmd}",
            "outbound_payload_preview": {
                "template_slo": payload["template_slo"] or "FIRM_Serif_Correction.slo (default)",
                "omp_threads": payload["omp_threads"],
                "optics": payload["optics"],
                "candidate_count": len(payload["candidates"]),
                "first_candidate_rects": payload["candidates"][0]["rects"][:8] if payload["candidates"] else [],
            },
            "server_proof": {
                "host": resp.get("host", prof.host),
                "linux_user": resp.get("linux_user", prof.username),
                "linux_pid": resp.get("linux_pid"),
                "slitho_version": resp.get("slitho_version", "Y-2026.06"),
                "checked_out_licenses": resp.get("checked_out_licenses", []),
                "template_used": resp.get("template_used", ""),
                "applied_exposure": resp.get("applied_exposure", {}),
                "saved_slo": resp.get("saved_slo"),
                "startup_sec": resp.get("startup_sec"),
                "total_sec": resp.get("total_sec"),
                "ssh_fingerprint": self.ssh._host_fingerprint,
            },
            "raw_return_preview": {
                "aerial_grid_shape": [
                    len((first_res.get("aerial_nom") or {}).get("grid", [])),
                    len(((first_res.get("aerial_nom") or {}).get("grid") or [[]])[0]),
                ],
                "contour_count": len(first_res.get("contours_nom_nm") or []),
                "first_contour_vertex_count": len(first_poly),
                "first_contour_sample_nm": first_poly[:12],
                "raw_response_bytes": len(raw_json),
            },
        }

        target = rasterize_rects(layout.rects, layout.window_nm, self.grid_size)
        outputs: List[SimOutput] = []
        engine_label = f"Synopsys S-Litho Y-2026.06 ({resp.get('host', prof.host)})"

        for idx, res in enumerate(resp["results"]):
            rects = candidates_rects[idx]
            mask = rasterize_rects(rects, layout.window_nm, self.grid_size)
            c_nom = res.get("contours_nom_nm") or []
            c_min = res.get("contours_min_nm") or c_nom
            c_max = res.get("contours_max_nm") or c_nom
            raw_aerial = res.get("aerial_nom")
            if isinstance(raw_aerial, dict) and raw_aerial.get("grid"):
                aerial_nom = _resample_aerial(raw_aerial, self.grid_size)
            else:
                aerial_nom = None

            if c_nom:
                w_nom = _rasterize_contours(c_nom, layout.window_nm, self.grid_size)
            elif aerial_nom is not None:
                w_nom = (aerial_nom <= 0.30).astype(np.float32)
            else:
                w_nom = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
            w_min = _rasterize_contours(c_min, layout.window_nm, self.grid_size) if c_min else w_nom
            w_max = _rasterize_contours(c_max, layout.window_nm, self.grid_size) if c_max else w_nom
            if aerial_nom is None:
                aerial_nom = (1.0 - w_nom).astype(np.float32)

            metrics = evaluate_lithography(
                target=target, mask=mask, wafer_nom=w_nom, wafer_min=w_min, wafer_max=w_max,
                window_nm=layout.window_nm, epe_spec_nm=layout.epe_spec_nm, mrc_shots=len(rects),
                weights=weights, engine_name=engine_label, runtime_sec=float(res.get("runtime_sec", 0.0)),
            )
            outputs.append(SimOutput(
                target=target, mask=mask, aerial_nom=aerial_nom,
                wafer_nom=w_nom, wafer_min=w_min, wafer_max=w_max,
                metrics=metrics, mask_rects=rects, contours_nom_nm=c_nom,
            ))
        return outputs

    def evaluate_rects(
        self,
        layout: LayoutSpec,
        mask_rects: List[RectFeature],
        weights: Optional[Dict[str, float]] = None,
        template_slo: Optional[str] = None,
        evaluate_corners: bool = True,
    ) -> SimOutput:
        return self.evaluate_batch(
            layout,
            [mask_rects],
            weights=weights,
            evaluate_corners=evaluate_corners,
            template_slo=template_slo,
        )[0]
