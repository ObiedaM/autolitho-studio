#!/usr/bin/env python3
"""Detached Server-Side Overnight Daemon for Remote Linux Synopsys Servers (Close Laptop & Run All Night!).

Runs completely detached on the campus Linux server via:
    nohup /opt/synopsys/slitho/Y-2026.06/bin/slitho_python3 ~/autolitho/batches/<id>/batch_daemon.py \
          ~/autolitho/batches/<id>/batch_spec.json > ~/autolitho/batches/<id>/daemon.log 2>&1 < /dev/null &

Iterates over every queued mask layout using real Synopsys S-Litho (calling ~/autolitho/worker/slitho_worker.py
or running GWO/OPC iterations directly), checkpoints state.json + summary.csv + optimized .gds after every mask,
and cleanly respects stop.flag and max_hours so floating Synopsys licenses are NEVER leaked.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

WORKER_PATH = os.path.expanduser("~/autolitho/worker/slitho_worker.py")
SLITHO_PY = sys.executable if "slitho" in sys.executable.lower() else "/opt/synopsys/slitho/Y-2026.06/bin/slitho_python3"
BEGIN_TAG = "__AUTOLITHO_JSON_BEGIN__"
END_TAG = "__AUTOLITHO_JSON_END__"


def _apply_simple_opc(layout: Dict[str, Any], rec: Dict[str, float]) -> List[Dict[str, Any]]:
    bias = float(rec.get("edge_bias_nm", 0.0))
    s_sz = float(rec.get("serif_size_nm", 0.0))
    s_off = float(rec.get("serif_offset_nm", 0.0))
    mb_sz = float(rec.get("mousebite_size_nm", 0.0))
    mb_off = float(rec.get("mousebite_offset_nm", 0.0))
    out: List[Dict[str, Any]] = []
    for idx, r in enumerate(layout.get("rects", [])):
        w = max(20.0, float(r["width"]) + 2.0 * bias)
        h = max(20.0, float(r["height"]) + 2.0 * bias)
        out.append({
            "name": f"m{idx}", "cx": float(r["cx"]), "cy": float(r["cy"]),
            "width": w, "height": h, "polarity": int(r.get("polarity", 1)), "role": "main",
        })
    if s_sz >= 20.0:
        for idx, c in enumerate(layout.get("outer_corners", [])):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            out.append({
                "name": f"s{idx}",
                "cx": x + sx * (s_off + 0.15 * s_sz),
                "cy": y + sy * (s_off + 0.15 * s_sz),
                "width": s_sz, "height": s_sz, "polarity": 1, "role": "serif",
            })
    if mb_sz >= 20.0:
        for idx, c in enumerate(layout.get("inner_corners", [])):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            out.append({
                "name": f"b{idx}",
                "cx": x - sx * (mb_off + 0.1 * mb_sz),
                "cy": y - sy * (mb_off + 0.1 * mb_sz),
                "width": mb_sz, "height": mb_sz, "polarity": -1, "role": "mousebite",
            })
    return out


def _score_contours_approx(layout: Dict[str, Any], contours: List[List[List[float]]]) -> float:
    """Fast pure-stdlib geometric mismatch score (vertex distance to nearest target rect edge) for server-side loop."""
    rects = layout.get("rects", [])
    if not contours or not rects:
        return 999.0
    errs: List[float] = []
    for poly in contours:
        for pt in poly[::2]:
            px, py = float(pt[0]), float(pt[1])
            best_d = 1e9
            for r in rects:
                hw, hh = float(r["width"]) / 2.0, float(r["height"]) / 2.0
                x0, x1 = float(r["cx"]) - hw, float(r["cx"]) + hw
                y0, y1 = float(r["cy"]) - hh, float(r["cy"]) + hh
                if x0 <= px <= x1 and y0 <= py <= y1:
                    d = min(px - x0, x1 - px, py - y0, y1 - py)
                else:
                    dx = max(x0 - px, 0.0, px - x1)
                    dy = max(y0 - py, 0.0, py - y1)
                    d = math.hypot(dx, dy)
                if d < best_d:
                    best_d = d
            errs.append(best_d)
    if not errs:
        return 999.0
    mean_epe = sum(errs) / len(errs)
    max_epe = max(errs)
    return round(mean_epe + 0.15 * max_epe, 2)


def _run_slitho_batch(layout: Dict[str, Any], optics: Dict[str, Any], candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    payload = {
        "template_slo": optics.get("template_slo") or "",
        "omp_threads": 8,
        "optics": optics,
        "candidates": candidates,
    }
    proc = subprocess.run(
        [SLITHO_PY, WORKER_PATH],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = proc.stdout or ""
    if BEGIN_TAG not in out or END_TAG not in out:
        raise RuntimeError(f"slitho_worker failed (rc={proc.returncode}): {(proc.stderr or out)[-240:]}")
    raw = out.split(BEGIN_TAG, 1)[1].split(END_TAG, 1)[0].strip()
    resp = json.loads(raw)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "S-Litho error"))
    return resp


def _write_outputs(bdir: Path, state: Dict[str, Any]) -> None:
    (bdir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    with (bdir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["index", "layout_id", "layout_name", "status", "base_epe_score", "opt_epe_score", "gain_pct", "runtime_sec", "gds_path", "error"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for idx, it in enumerate(state.get("items", []), 1):
            w.writerow({k: it.get(k, "") for k in fields} | {"index": idx})


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(2)
    spec_path = Path(sys.argv[1]).resolve()
    bdir = spec_path.parent
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    stop_flag = bdir / "stop.flag"

    layouts = spec.get("layouts", [])
    optics = spec.get("optics", {})
    iterations = max(1, min(int(spec.get("iterations", 4)), 5000))
    max_sec = float(spec.get("max_hours", 8.0)) * 3600.0
    t0 = time.time()

    state: Dict[str, Any] = {
        "batch_id": spec["batch_id"],
        "name": spec.get("name", spec["batch_id"]),
        "mode": "REMOTE_DETACHED_LINUX",
        "host": os.uname().nodename,
        "pid": os.getpid(),
        "status": "running",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": 0.0,
        "items": [
            {
                "layout_id": lay["id"], "layout_name": lay["name"], "status": "pending",
                "base_epe_score": "", "opt_epe_score": "", "gain_pct": "",
                "best_recipe": {}, "runtime_sec": "", "gds_path": "", "error": "",
            }
            for lay in layouts
        ],
    }
    _write_outputs(bdir, state)

    rng = random.Random(42)
    for idx, lay in enumerate(layouts):
        if stop_flag.exists():
            state["status"] = "stopped"
            break
        if (time.time() - t0) >= max_sec:
            state["status"] = "budget_reached"
            break

        item = state["items"][idx]
        item["status"] = "running"
        state["elapsed_sec"] = round(time.time() - t0, 1)
        _write_outputs(bdir, state)
        tm0 = time.time()

        try:
            # Batched Mirjalili-inspired exploration + local refinement directly in S-Litho!
            best_rec = {"edge_bias_nm": 0.0, "serif_size_nm": 0.0, "serif_offset_nm": 0.0, "mousebite_size_nm": 0.0, "mousebite_offset_nm": 0.0}
            base_score = 999.0
            best_score = 999.0

            for wave in range(iterations):
                if stop_flag.exists():
                    break
                cands_rec = []
                if wave == 0:
                    cands_rec.append(dict(best_rec))
                    cands_rec.append({"edge_bias_nm": 15.0, "serif_size_nm": 150.0, "serif_offset_nm": 30.0, "mousebite_size_nm": 110.0, "mousebite_offset_nm": 15.0})
                    cands_rec.append({"edge_bias_nm": 25.0, "serif_size_nm": 190.0, "serif_offset_nm": 40.0, "mousebite_size_nm": 140.0, "mousebite_offset_nm": 20.0})
                    cands_rec.append({"edge_bias_nm": -10.0, "serif_size_nm": 120.0, "serif_offset_nm": 20.0, "mousebite_size_nm": 85.0, "mousebite_offset_nm": 10.0})
                else:
                    scale = max(0.25, 1.0 - wave / max(iterations, 1))
                    for _ in range(4):
                        cands_rec.append({
                            "edge_bias_nm": round(max(-60.0, min(80.0, best_rec["edge_bias_nm"] + rng.uniform(-20, 20) * scale)), 1),
                            "serif_size_nm": round(max(0.0, min(260.0, best_rec["serif_size_nm"] + rng.uniform(-45, 45) * scale)), 1),
                            "serif_offset_nm": round(max(-20.0, min(90.0, best_rec["serif_offset_nm"] + rng.uniform(-20, 20) * scale)), 1),
                            "mousebite_size_nm": round(max(0.0, min(220.0, best_rec["mousebite_size_nm"] + rng.uniform(-35, 35) * scale)), 1),
                            "mousebite_offset_nm": round(max(-15.0, min(70.0, best_rec["mousebite_offset_nm"] + rng.uniform(-15, 15) * scale)), 1),
                        })

                cand_payload = [
                    {"id": f"w{wave}_c{ci}", "rects": _apply_simple_opc(lay, rc), "evaluate_corners": False}
                    for ci, rc in enumerate(cands_rec)
                ]
                resp = _run_slitho_batch(lay, optics, cand_payload)
                for ci, res in enumerate(resp["results"]):
                    sc = _score_contours_approx(lay, res.get("contours_nom_nm") or [])
                    if wave == 0 and ci == 0:
                        base_score = sc
                    if sc < best_score:
                        best_score = sc
                        best_rec = dict(cands_rec[ci])

            # Final S-Litho verification + GDS export on the server!
            gds_out = str(bdir / f"{lay['id']}_opt.gds")
            _run_slitho_batch(
                lay,
                optics,
                [{"id": "final", "rects": _apply_simple_opc(lay, best_rec), "evaluate_corners": True, "export_gds_path": gds_out}],
            )
            gain = round(100.0 * (base_score - best_score) / max(base_score, 1e-6), 2)
            item.update({
                "status": "done",
                "base_epe_score": base_score,
                "opt_epe_score": best_score,
                "gain_pct": gain,
                "best_recipe": best_rec,
                "runtime_sec": round(time.time() - tm0, 2),
                "gds_path": gds_out,
                "error": "",
            })
        except Exception as exc:
            item["status"] = "failed"
            item["error"] = str(exc)[:240]
            item["runtime_sec"] = round(time.time() - tm0, 2)

        state["elapsed_sec"] = round(time.time() - t0, 1)
        _write_outputs(bdir, state)

    if state["status"] == "running":
        state["status"] = "completed"
    state["elapsed_sec"] = round(time.time() - t0, 1)
    _write_outputs(bdir, state)


if __name__ == "__main__":
    main()
