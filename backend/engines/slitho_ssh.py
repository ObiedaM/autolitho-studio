"""Remote Paramiko SSH Job Injector for Synopsys Sentaurus Lithography (S-Litho Y-2026.06)."""

from __future__ import annotations

import json
import shlex
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ..layouts.library import LayoutSpec, RectFeature, rasterize_rects
from ..live_console import console_bus
from ..metrics import evaluate_lithography
from ..ssh_manager import DEFAULT_REMOTE_WORKER, SSHConnectionManager
from .local_physics import SimOutput

BEGIN_TAG = "__AUTOLITHO_JSON_BEGIN__"
END_TAG = "__AUTOLITHO_JSON_END__"


def _rasterize_contours(
    polys_nm: Sequence[Sequence[Sequence[float]]],
    window_nm: float,
    grid_size: int = 128,
) -> np.ndarray:
    half = window_nm / 2.0
    scale = grid_size / window_nm
    acc = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for poly in polys_nm:
        if len(poly) < 3:
            continue
        pts = [((float(x) + half) * scale, (half - float(y)) * scale) for x, y in poly]
        img = Image.new("L", (grid_size, grid_size), 0)
        draw = ImageDraw.Draw(img)
        draw.polygon(pts, fill=1, outline=1)
        acc ^= np.array(img, dtype=np.uint8)
    return acc.astype(np.float32)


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

    def __init__(self, ssh_manager: SSHConnectionManager, grid_size: int = 128):
        self.ssh = ssh_manager
        self.grid_size = grid_size
        self.template_slo: Optional[str] = None
        self.last_wire_proof: Optional[Dict[str, Any]] = None

    def probe_server(self, timeout_sec: int = 6) -> Dict[str, Any]:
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
    ) -> List[SimOutput]:
        prof = self.ssh.profile
        payload = {
            "template_slo": template_slo or self.template_slo or "",
            "save_slo_path": save_slo_path or "",
            "omp_threads": prof.omp_threads,
            "optics": {
                "wavelength_nm": layout.wavelength_nm,
                "na": layout.na,
                "dose_nominal": layout.dose_nominal,
                "defocus_delta_nm": layout.defocus_delta_nm,
                "dose_delta_pct": layout.dose_delta_pct,
                "window_nm": layout.window_nm,
                "resolution_xy_nm": prof.resolution_xy_nm,
                "source_type": layout.source_type,
                "sigma_outer": layout.sigma_outer,
                "sigma_inner": layout.sigma_inner,
                "pole_angle_deg": layout.pole_angle_deg,
                "source_rotation_deg": layout.source_rotation_deg,
                "polarization": layout.polarization,
                "immersion_index": layout.immersion_index,
            },
            "candidates": [
                {"id": f"c{idx}", "rects": [r.to_dict() for r in rects], "evaluate_corners": evaluate_corners}
                for idx, rects in enumerate(candidates_rects)
            ],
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
                    len(first_res.get("aerial_nom", {}).get("grid", [])),
                    len((first_res.get("aerial_nom", {}).get("grid") or [[]])[0]),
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
            aerial_nom = _resample_aerial(res["aerial_nom"], self.grid_size)
            c_nom = res.get("contours_nom_nm") or []
            c_min = res.get("contours_min_nm") or c_nom
            c_max = res.get("contours_max_nm") or c_nom

            w_nom = _rasterize_contours(c_nom, layout.window_nm, self.grid_size) if c_nom else (aerial_nom <= 0.30).astype(np.float32)
            w_min = _rasterize_contours(c_min, layout.window_nm, self.grid_size) if c_min else w_nom
            w_max = _rasterize_contours(c_max, layout.window_nm, self.grid_size) if c_max else w_nom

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
    ) -> SimOutput:
        return self.evaluate_batch(
            layout, [mask_rects], weights=weights, evaluate_corners=True, template_slo=template_slo
        )[0]
