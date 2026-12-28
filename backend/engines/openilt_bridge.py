"""Bridge engine to run REAL GitHub OpenOPC/OpenILT (PyTorch) locally OR on the 64-core Campus Server."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np

from ..layouts.library import LayoutSpec, rasterize_rects, rects_from_binary_mask
from ..live_console import console_bus
from ..metrics import evaluate_lithography
from ..ssh_manager import DEFAULT_REMOTE_OPENILT_RUNNER, SSHConnectionManager
from .local_physics import SimOutput

BEGIN_TAG = "__OPENILT_JSON_BEGIN__"
END_TAG = "__OPENILT_JSON_END__"

DEFAULT_LOCAL_OPENILT_PY = Path.home() / ".openilt_venv" / "Scripts" / "python.exe"
DEFAULT_LOCAL_OPENILT_REPO = Path.home() / "OpenILT"


class OpenILTEngine:
    """Runs authentic GitHub OpenOPC/OpenILT (pylitho.simple Hopkins kernels + PyTorch ILT)."""

    name = "GitHub OpenOPC/OpenILT (PyTorch)"

    def __init__(self, runner_script: Path, ssh_manager: Optional[SSHConnectionManager] = None, grid_size: int = 128):
        self.runner_script = runner_script
        self.ssh = ssh_manager
        self.grid_size = grid_size

    def status(self) -> Dict[str, Any]:
        py_ok = DEFAULT_LOCAL_OPENILT_PY.exists()
        repo_ok = (DEFAULT_LOCAL_OPENILT_REPO / "pylitho" / "simple.py").exists()
        remote_ok = bool(self.ssh and self.ssh._last_status.get("openilt_ready"))
        return {
            "ready": (py_ok and repo_ok) or remote_ok,
            "local_ready": py_ok and repo_ok,
            "remote_ready": remote_ok,
            "python_path": str(DEFAULT_LOCAL_OPENILT_PY),
            "repo_path": str(DEFAULT_LOCAL_OPENILT_REPO),
        }

    def run_openilt(
        self,
        layout: LayoutSpec,
        iterations: int = 10,
        step_size: float = 0.5,
        prefer_remote: bool = False,
        timeout_sec: int = 120,
    ) -> Tuple[SimOutput, SimOutput, Dict[str, Any]]:
        """Execute real OpenOPC/OpenILT (locally or on 32-thread campus server) and return (base, opt, meta)."""
        st = self.status()
        use_remote = prefer_remote and st["remote_ready"]
        if not use_remote and not st["local_ready"]:
            if st["remote_ready"]:
                use_remote = True
            else:
                raise RuntimeError("OpenOPC/OpenILT is not installed locally or on the connected server.")

        t0 = time.time()
        target = rasterize_rects(layout.rects, layout.window_nm, self.grid_size)
        payload = json.dumps({"target_grid": target.tolist(), "iterations": iterations, "step_size": step_size})

        if use_remote and self.ssh is not None:
            cmd_str = f"~/autolitho/.venv/bin/python ~/{DEFAULT_REMOTE_OPENILT_RUNNER} ~/autolitho/thirdparty/OpenILT"
            console_bus.emit("OPENILT", f"[Remote 32-thread] Running GitHub OpenOPC/OpenILT ({iterations} iters)...")
            rc, stdout, stderr = self.ssh.exec_command(cmd_str, stdin_data=payload, timeout=float(timeout_sec), log_cmd=True)
            for ln in stderr.splitlines():
                if ln.strip():
                    console_bus.emit("OPENILT", ln.strip())
            if BEGIN_TAG not in stdout or END_TAG not in stdout:
                raise RuntimeError(f"Remote OpenILT failed (rc={rc}): {stderr[-400:]}")
        else:
            cmd = [str(DEFAULT_LOCAL_OPENILT_PY), str(self.runner_script), str(DEFAULT_LOCAL_OPENILT_REPO)]
            console_bus.emit("OPENILT", f"[Local] $ openilt_runner.py {DEFAULT_LOCAL_OPENILT_REPO} (iters={iterations})")
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            stderr_lines = []
            stdout_chunks = []

            def _pump_err():
                assert proc.stderr is not None
                for ln in proc.stderr:
                    clean = ln.strip()
                    if clean:
                        stderr_lines.append(clean)
                        console_bus.emit("OPENILT", clean)

            def _pump_out():
                assert proc.stdout is not None
                stdout_chunks.append(proc.stdout.read())

            t_err = threading.Thread(target=_pump_err, daemon=True)
            t_out = threading.Thread(target=_pump_out, daemon=True)
            t_err.start()
            t_out.start()
            assert proc.stdin is not None
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
                raise RuntimeError(f"Local OpenILT timed out after {timeout_sec}s and was terminated cleanly.")
            t_out.join(timeout=5.0)
            t_err.join(timeout=2.0)
            stdout = "".join(stdout_chunks)
            if BEGIN_TAG not in stdout or END_TAG not in stdout:
                raise RuntimeError(f"Local OpenILT failed (rc={proc.returncode}): {' | '.join(stderr_lines[-5:])}")

        resp = json.loads(stdout.split(BEGIN_TAG, 1)[1].split(END_TAG, 1)[0].strip())
        if not resp.get("ok"):
            raise RuntimeError(f"OpenILT error: {resp.get('error', 'unknown')}")

        eng_label = resp.get("engine", self.name) + (" [Server 32T]" if use_remote else " [Local]")
        runtime = float(resp.get("runtime_sec", time.time() - t0))
        console_bus.emit(
            "OPENILT",
            f"Completed in {runtime:.2f}s · OpenILT L2: {resp['openilt_base_l2']:.0f} -> {resp['openilt_opt_l2']:.0f}",
            level="ok",
        )

        b_wn = np.array(resp["base_wafer_nom"], dtype=np.float32)
        b_wmin = np.array(resp["base_wafer_min"], dtype=np.float32)
        b_wmax = np.array(resp["base_wafer_max"], dtype=np.float32)
        b_aer = np.array(resp["base_aerial_nom"], dtype=np.float32)
        b_metrics = evaluate_lithography(
            target=target, mask=target, wafer_nom=b_wn, wafer_min=b_wmin, wafer_max=b_wmax,
            window_nm=layout.window_nm, epe_spec_nm=layout.epe_spec_nm, mrc_shots=len(layout.rects),
            engine_name=eng_label, runtime_sec=runtime,
        )
        base_sim = SimOutput(target=target, mask=target, aerial_nom=b_aer, wafer_nom=b_wn, wafer_min=b_wmin, wafer_max=b_wmax, metrics=b_metrics, mask_rects=layout.rects)

        o_mask = np.array(resp["opt_mask"], dtype=np.float32)
        o_wn = np.array(resp["opt_wafer_nom"], dtype=np.float32)
        o_wmin = np.array(resp["opt_wafer_min"], dtype=np.float32)
        o_wmax = np.array(resp["opt_wafer_max"], dtype=np.float32)
        o_aer = np.array(resp["opt_aerial_nom"], dtype=np.float32)
        o_rects = rects_from_binary_mask(o_mask, layout.window_nm, threshold=0.5, max_rects=140)
        o_metrics = evaluate_lithography(
            target=target, mask=o_mask, wafer_nom=o_wn, wafer_min=o_wmin, wafer_max=o_wmax,
            window_nm=layout.window_nm, epe_spec_nm=layout.epe_spec_nm, mrc_shots=len(o_rects),
            engine_name=eng_label, runtime_sec=runtime,
        )
        opt_sim = SimOutput(target=target, mask=o_mask, aerial_nom=o_aer, wafer_nom=o_wn, wafer_min=o_wmin, wafer_max=o_wmax, metrics=o_metrics, mask_rects=o_rects)

        meta = {
            "engine": eng_label,
            "runtime_sec": runtime,
            "openilt_base_l2": resp["openilt_base_l2"],
            "openilt_opt_l2": resp["openilt_opt_l2"],
            "openilt_base_pvb": resp["openilt_base_pvb"],
            "openilt_opt_pvb": resp["openilt_opt_pvb"],
            "history": resp.get("history", []),
        }
        return base_sim, opt_sim, meta

    def run_openilt_with_signoff(
        self,
        layout: LayoutSpec,
        iterations: int = 10,
        step_size: float = 0.5,
        prefer_remote: bool = False,
        signoff_engine: Optional[Any] = None,
        timeout_sec: int = 120,
    ) -> Tuple[SimOutput, SimOutput, Dict[str, Any]]:
        """Run GitHub OpenOPC/OpenILT (PyTorch) and optionally grade the synthesized mask on a rigorous signoff oracle.

        When signoff_engine is provided (e.g., Synopsys S-Litho Y-2026.06 on campus, or LocalOpticalEngine
        for offline signoff verification), BOTH the raw baseline target and the OpenILT binary mask
        (converted to Manhattan rectangles) are evaluated on that identical oracle so comparisons
        against Joint SMO / GWO / Adaptive OPC are 100% apples-to-apples, with a strict monotonic guard.
        """
        t0 = time.time()
        b_sim, o_sim, meta = self.run_openilt(
            layout,
            iterations=iterations,
            step_size=step_size,
            prefer_remote=prefer_remote,
            timeout_sec=timeout_sec,
        )
        meta["signoff_performed"] = False
        meta["signoff_accepted"] = False
        meta["signoff_note"] = ""

        if signoff_engine is None:
            meta["engine"] = f"{meta['engine']} [Fixed lithosimple.txt 193nm TCC]"
            return b_sim, o_sim, meta

        try:
            ilt_rects = rects_from_binary_mask(o_sim.mask, layout.window_nm, threshold=0.5, max_rects=140)
            if hasattr(signoff_engine, "evaluate_batch"):
                sl_base, sl_opt = signoff_engine.evaluate_batch(layout, [layout.rects, ilt_rects])
            else:
                sl_base = signoff_engine.evaluate_rects(layout, layout.rects)
                sl_opt = signoff_engine.evaluate_rects(layout, ilt_rects)
            accepted_sl = sl_opt.metrics.composite_score <= sl_base.metrics.composite_score
            best_out = sl_opt if accepted_sl else sl_base
            meta["signoff_performed"] = True
            meta["signoff_accepted"] = accepted_sl
            meta["signoff_rects"] = len(ilt_rects)
            meta["signoff_eval_metrics"] = sl_opt.metrics.to_dict()
            meta["signoff_note"] = (
                f"Verified {len(ilt_rects)} OpenILT rectangles in {signoff_engine.name} "
                f"(Score {sl_base.metrics.composite_score:.2f} -> {sl_opt.metrics.composite_score:.2f}, EPE={sl_opt.metrics.epe_mean_nm:.1f}nm)"
                if accepted_sl
                else f"REVERTED to {signoff_engine.name} baseline (OpenILT mask scored {sl_opt.metrics.composite_score:.2f} > baseline {sl_base.metrics.composite_score:.2f})"
            )
            meta["engine"] = f"{meta['engine']} -> {signoff_engine.name} Signoff"
            meta["runtime_sec"] = round(time.time() - t0, 3)
            console_bus.emit("OPENILT", meta["signoff_note"], level="ok" if accepted_sl else "warn")
            return sl_base, best_out, meta
        except Exception as exc:
            meta["signoff_note"] = f"Signoff skipped (fallback to OpenILT lithosimple.txt): {exc}"
            meta["engine"] = f"{meta['engine']} [Fixed lithosimple.txt 193nm TCC]"
            console_bus.emit("OPENILT", meta["signoff_note"], level="warn")
            return b_sim, o_sim, meta
