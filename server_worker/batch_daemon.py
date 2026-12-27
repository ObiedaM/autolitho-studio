#!/usr/bin/env python3
"""Detached Server-Side Overnight Daemon for Remote Linux Synopsys Servers (Close Laptop & Run All Night!).

Runs completely detached on the campus Linux server via:
    nohup /opt/synopsys/slitho/Y-2026.06/bin/slitho_python3 ~/autolitho/batches/<id>/batch_daemon.py \
          ~/autolitho/batches/<id>/batch_spec.json > ~/autolitho/batches/<id>/daemon.log 2>&1 < /dev/null &

Hardened v6.4 Features:
- Symmetric bidirectional contour EPE + area-coverage scoring (eliminates wire-vanishing reward hacking)
- Per-mask Rayleigh Auto-Match Exposure (automatically selects 193i NA 1.35 Dipole-Y/Quasar, 193 Dry, 248 KrF, or 405 h-Line)
- Plateau early-stopping (exits cleanly once converged instead of wasting hours on flatlines)
- Inner-loop max_hours hard time cutoff + mid-mask checkpointing + polite inter-wave license yield pause
- Guaranteed floating-license safety via slitho_worker.py flock + --adapt-omp <= 8 + sl.appTerminateAll()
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
from typing import Any, Dict, List, Tuple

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
    if s_sz >= 10.0:
        for idx, c in enumerate(layout.get("outer_corners", [])):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            out.append({
                "name": f"s{idx}",
                "cx": x + sx * (s_off + 0.15 * s_sz),
                "cy": y + sy * (s_off + 0.15 * s_sz),
                "width": s_sz, "height": s_sz, "polarity": 1, "role": "serif",
            })
    if mb_sz >= 10.0:
        for idx, c in enumerate(layout.get("inner_corners", [])):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            out.append({
                "name": f"b{idx}",
                "cx": x - sx * (mb_off + 0.1 * mb_sz),
                "cy": y - sy * (mb_off + 0.1 * mb_sz),
                "width": mb_sz, "height": mb_sz, "polarity": -1, "role": "mousebite",
            })
    return out


def _recommend_mask_optics(layout: Dict[str, Any], base_optics: Dict[str, Any]) -> Dict[str, Any]:
    """Per-mask Rayleigh Auto-Match Exposure (mirrors backend/layouts/library.py::recommend_exposure_for_layout)."""
    rects = [r for r in layout.get("rects", []) if int(r.get("polarity", 1)) > 0]
    win = float(layout.get("window_nm") or base_optics.get("window_nm") or 3200.0)
    if not rects:
        return dict(base_optics)

    min_cd = min(min(float(r["width"]), float(r["height"])) for r in rects)
    vert_len = sum(float(r["height"]) for r in rects if float(r["height"]) > float(r["width"]) * 1.35)
    horiz_len = sum(float(r["width"]) for r in rects if float(r["width"]) > float(r["height"]) * 1.35)
    square_cnt = sum(1 for r in rects if 0.72 <= (float(r["width"]) / max(float(r["height"]), 1.0)) <= 1.38)
    n_feats = len(rects)

    min_gap = win
    lim = min(n_feats, 40)
    for i in range(lim):
        ri = rects[i]
        ax0, ax1 = float(ri["cx"]) - float(ri["width"]) / 2.0, float(ri["cx"]) + float(ri["width"]) / 2.0
        ay0, ay1 = float(ri["cy"]) - float(ri["height"]) / 2.0, float(ri["cy"]) + float(ri["height"]) / 2.0
        for j in range(i + 1, lim):
            rj = rects[j]
            bx0, bx1 = float(rj["cx"]) - float(rj["width"]) / 2.0, float(rj["cx"]) + float(rj["width"]) / 2.0
            by0, by1 = float(rj["cy"]) - float(rj["height"]) / 2.0, float(rj["cy"]) + float(rj["height"]) / 2.0
            gx = max(0.0, max(bx0 - ax1, ax0 - bx1))
            gy = max(0.0, max(by0 - ay1, ay0 - by1))
            if gx > 5.0 and gy == 0.0:
                min_gap = min(min_gap, gx)
            elif gy > 5.0 and gx == 0.0:
                min_gap = min(min_gap, gy)
    eff_cd = min(min_cd, min_gap) if min_gap < win * 0.9 else min_cd

    if eff_cd < 200.0 or (n_feats >= 6 and min_cd < 260.0):
        lam, na, imm, defoc = 193.0, 1.35, 1.44, 80.0
    elif eff_cd < 340.0:
        lam, na, imm, defoc = 193.0, 0.85, 1.00, 120.0
    elif eff_cd < 420.0:
        lam, na, imm, defoc = 248.0, 0.70, 1.00, 180.0
    else:
        lam, na, imm, defoc = 405.0, 0.45, 1.00, 220.0

    if square_cnt == n_feats and n_feats >= 2:
        stype, si, so, pol, ang = "quasar", 0.55, 0.88, "azimuthal", 40.0
    elif vert_len > 2.4 * max(horiz_len, 1.0) and n_feats >= 2:
        stype, si, so, pol, ang = "dipole_x", 0.52, 0.88, "te", 48.0
    elif horiz_len > 2.4 * max(vert_len, 1.0) and n_feats >= 2:
        stype, si, so, pol, ang = "dipole_y", 0.52, 0.88, "te", 48.0
    elif vert_len > 0 and horiz_len > 0:
        stype = "quasar" if lam <= 193.0 else "quadrupole"
        si, so, pol, ang = (0.58, 0.90, "azimuthal" if imm > 1.0 else "te", 40.0)
    else:
        stype, si, so, pol, ang = "annular", 0.48, 0.82, "unpolarized", 45.0

    out = dict(base_optics)
    out.update({
        "window_nm": win,
        "resolution_xy_nm": round(max(12.0, min(40.0, win / 80.0)), 1),
        "wavelength_nm": lam,
        "na": na,
        "immersion_index": imm,
        "source_type": stype,
        "sigma_outer": so,
        "sigma_inner": si,
        "pole_angle_deg": ang,
        "source_rotation_deg": 0.0,
        "polarization": pol,
        "dose_nominal": float(base_optics.get("dose_nominal") or 45.0),
        "defocus_delta_nm": defoc,
        "dose_delta_pct": float(base_optics.get("dose_delta_pct") or 8.0),
        "template_slo": "",  # let slitho_worker auto-select matching 193i / 248 / 405 .slo stack
    })
    return out


def _sample_target_boundary(rects: List[Dict[str, Any]], max_pts: int = 160) -> Tuple[List[Tuple[float, float]], float]:
    """Sample boundary points along target rectangle perimeters (skipping internal overlapped edges) + total area."""
    pos_rects = [r for r in rects if int(r.get("polarity", 1)) > 0]
    if not pos_rects:
        return [], 0.0
    bounds = []
    tot_perim = 0.0
    tot_area = 0.0
    for r in pos_rects:
        hw, hh = float(r["width"]) / 2.0, float(r["height"]) / 2.0
        cx, cy = float(r["cx"]), float(r["cy"])
        bounds.append((cx - hw, cy - hh, cx + hw, cy + hh))
        tot_perim += 2.0 * (float(r["width"]) + float(r["height"]))
        tot_area += float(r["width"]) * float(r["height"])

    step = max(25.0, tot_perim / max(max_pts, 40))

    def _inside_other(px: float, py: float, skip_i: int) -> bool:
        for bi, (x0, y0, x1, y1) in enumerate(bounds):
            if bi == skip_i:
                continue
            if (x0 + 1.0) < px < (x1 - 1.0) and (y0 + 1.0) < py < (y1 - 1.0):
                return True
        return False

    pts: List[Tuple[float, float]] = []
    for ri, (x0, y0, x1, y1) in enumerate(bounds):
        nx = max(2, int(round((x1 - x0) / step)))
        ny = max(2, int(round((y1 - y0) / step)))
        for k in range(nx):
            t = (k + 0.5) / nx
            px = x0 + t * (x1 - x0)
            if not _inside_other(px, y0, ri):
                pts.append((px, y0))
            if not _inside_other(px, y1, ri):
                pts.append((px, y1))
        for k in range(ny):
            t = (k + 0.5) / ny
            py = y0 + t * (y1 - y0)
            if not _inside_other(x0, py, ri):
                pts.append((x0, py))
            if not _inside_other(x1, py, ri):
                pts.append((x1, py))
    if len(pts) > max_pts * 2:
        stride = max(1, len(pts) // (max_pts * 2))
        pts = pts[::stride]
    return pts, max(tot_area, 1.0)


def _poly_area(poly: List[List[float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = float(poly[i][0]), float(poly[i][1])
        x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def _score_contours_symmetric(layout: Dict[str, Any], contours: List[List[List[float]]]) -> float:
    """Symmetric bidirectional contour EPE + area-coverage score (pure stdlib, immune to wire-vanishing reward hacking).

    Combines:
      1. Forward EPE (printed resist contours -> nearest target rect edge) [penalizes bridging/overprint]
      2. Reverse EPE (target boundary points -> nearest printed contour vertex) [penalizes pinching/missing wires]
      3. Area-coverage penalty (penalizes total printed resist area shrinking or bloating away from target area)
    """
    rects = [r for r in layout.get("rects", []) if int(r.get("polarity", 1)) > 0]
    if not rects:
        return 999.0

    printed_pts: List[Tuple[float, float]] = []
    printed_area = 0.0
    for poly in (contours or []):
        if len(poly) >= 3:
            printed_area += _poly_area(poly)
            stride = 1 if len(poly) <= 80 else max(1, len(poly) // 80)
            for pt in poly[::stride]:
                printed_pts.append((float(pt[0]), float(pt[1])))

    if len(printed_pts) < 3:
        return 999.0

    # 1. Forward EPE: printed contour vertices -> nearest target rectangle boundary
    fwd_errs: List[float] = []
    for px, py in printed_pts:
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
        fwd_errs.append(best_d)

    # 2. Reverse EPE: sampled target edges -> nearest printed resist contour vertex
    tgt_pts, tgt_area = _sample_target_boundary(rects, max_pts=140)
    rev_errs: List[float] = []
    for tx, ty in tgt_pts:
        best_d2 = 1e18
        for px, py in printed_pts:
            dx = tx - px
            dy = ty - py
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
        rev_errs.append(math.sqrt(best_d2))

    fwd_mean = sum(fwd_errs) / max(len(fwd_errs), 1)
    rev_mean = sum(rev_errs) / max(len(rev_errs), 1)
    sym_mean = 0.45 * fwd_mean + 0.55 * rev_mean
    sym_max = max(max(fwd_errs, default=0.0), max(rev_errs, default=0.0))

    # 3. Area coverage guard (prevents vanishing/pinched features from gaming contour distance!)
    area_ratio = printed_area / max(tgt_area, 1.0)
    area_pen = 0.0
    if area_ratio < 0.85 or area_ratio > 1.25:
        area_pen = 160.0 * abs(1.0 - area_ratio)
    if area_ratio < 0.35:
        area_pen += 250.0 * (0.35 - area_ratio)

    return round(sym_mean + 0.12 * sym_max + area_pen, 2)


# Backward-compatible alias
_score_contours_approx = _score_contours_symmetric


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
    tmp = bdir / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(bdir / "state.json")
    with (bdir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = [
            "index", "layout_id", "layout_name", "status",
            "base_epe_score", "opt_epe_score", "gain_pct",
            "total_evals", "runtime_sec", "gds_path", "error",
        ]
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
    base_optics = spec.get("optics", {})
    auto_match = bool(spec.get("auto_exposure_per_mask", True))
    iterations = max(1, min(int(spec.get("iterations", 4)), 5000))
    early_stop_patience = max(5, int(spec.get("early_stop_patience", 25)))
    yield_pause_sec = max(0.0, min(float(spec.get("yield_pause_sec", 0.8)), 5.0))
    max_sec = float(spec.get("max_hours", 8.0)) * 3600.0
    t0 = time.time()

    state: Dict[str, Any] = {
        "batch_id": spec["batch_id"],
        "name": spec.get("name", spec["batch_id"]),
        "mode": "REMOTE_DETACHED_LINUX",
        "daemon_version": "6.4-hardened",
        "host": os.uname().nodename,
        "pid": os.getpid(),
        "status": "running",
        "auto_exposure_per_mask": auto_match,
        "early_stop_patience": early_stop_patience,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": 0.0,
        "items": [
            {
                "layout_id": lay["id"], "layout_name": lay["name"], "status": "pending",
                "base_epe_score": "", "opt_epe_score": "", "gain_pct": "",
                "best_recipe": {}, "optics_used": {}, "total_evals": 0,
                "early_stopped": False, "runtime_sec": "", "gds_path": "", "error": "",
            }
            for lay in layouts
        ],
    }
    _write_outputs(bdir, state)

    rng = random.Random(42)
    budget_hit = False
    stopped_by_user = False

    for idx, lay in enumerate(layouts):
        if stop_flag.exists():
            stopped_by_user = True
            state["status"] = "stopped"
            break
        if (time.time() - t0) >= max_sec:
            budget_hit = True
            state["status"] = "budget_reached"
            break

        mask_optics = _recommend_mask_optics(lay, base_optics) if auto_match else dict(base_optics)
        item = state["items"][idx]
        item["status"] = "running"
        item["optics_used"] = {
            k: mask_optics.get(k)
            for k in ("wavelength_nm", "na", "immersion_index", "source_type", "sigma_inner", "sigma_outer", "pole_angle_deg", "polarization", "defocus_delta_nm", "dose_nominal", "window_nm")
            if k in mask_optics
        }
        state["elapsed_sec"] = round(time.time() - t0, 1)
        _write_outputs(bdir, state)
        tm0 = time.time()

        try:
            # Scale exploration bounds proportionally to min feature CD so 100nm 193i clips aren't hit by 250nm 405nm serifs!
            pos_rects = [r for r in lay.get("rects", []) if int(r.get("polarity", 1)) > 0]
            min_cd = min((min(float(r["width"]), float(r["height"])) for r in pos_rects), default=400.0)
            cd_scale = max(0.25, min(1.0, min_cd / 400.0))

            best_rec = {"edge_bias_nm": 0.0, "serif_size_nm": 0.0, "serif_offset_nm": 0.0, "mousebite_size_nm": 0.0, "mousebite_offset_nm": 0.0}
            base_score = 999.0
            best_score = 999.0
            stale_waves = 0
            evals_done = 0
            early_stopped = False

            max_bias = round(60.0 * cd_scale, 1)
            max_serif = round(240.0 * cd_scale, 1)
            max_mb = round(200.0 * cd_scale, 1)

            for wave in range(iterations):
                if stop_flag.exists():
                    stopped_by_user = True
                    break
                if (time.time() - t0) >= max_sec:
                    budget_hit = True
                    break

                cands_rec = []
                if wave == 0:
                    cands_rec.append(dict(best_rec))
                    cands_rec.append({
                        "edge_bias_nm": round(12.0 * cd_scale, 1),
                        "serif_size_nm": round(130.0 * cd_scale, 1),
                        "serif_offset_nm": round(24.0 * cd_scale, 1),
                        "mousebite_size_nm": round(90.0 * cd_scale, 1),
                        "mousebite_offset_nm": round(12.0 * cd_scale, 1),
                    })
                    cands_rec.append({
                        "edge_bias_nm": round(22.0 * cd_scale, 1),
                        "serif_size_nm": round(170.0 * cd_scale, 1),
                        "serif_offset_nm": round(32.0 * cd_scale, 1),
                        "mousebite_size_nm": round(120.0 * cd_scale, 1),
                        "mousebite_offset_nm": round(18.0 * cd_scale, 1),
                    })
                    cands_rec.append({
                        "edge_bias_nm": round(-8.0 * cd_scale, 1),
                        "serif_size_nm": round(100.0 * cd_scale, 1),
                        "serif_offset_nm": round(16.0 * cd_scale, 1),
                        "mousebite_size_nm": round(70.0 * cd_scale, 1),
                        "mousebite_offset_nm": round(8.0 * cd_scale, 1),
                    })
                else:
                    scale = max(0.18, 1.0 - wave / max(min(iterations, 80), 1)) * cd_scale
                    for _ in range(4):
                        cands_rec.append({
                            "edge_bias_nm": round(max(-max_bias, min(max_bias, best_rec["edge_bias_nm"] + rng.uniform(-18, 18) * scale)), 1),
                            "serif_size_nm": round(max(0.0, min(max_serif, best_rec["serif_size_nm"] + rng.uniform(-42, 42) * scale)), 1),
                            "serif_offset_nm": round(max(-20.0 * cd_scale, min(85.0 * cd_scale, best_rec["serif_offset_nm"] + rng.uniform(-18, 18) * scale)), 1),
                            "mousebite_size_nm": round(max(0.0, min(max_mb, best_rec["mousebite_size_nm"] + rng.uniform(-34, 34) * scale)), 1),
                            "mousebite_offset_nm": round(max(-15.0 * cd_scale, min(65.0 * cd_scale, best_rec["mousebite_offset_nm"] + rng.uniform(-14, 14) * scale)), 1),
                        })

                cand_payload = [
                    {"id": f"w{wave}_c{ci}", "rects": _apply_simple_opc(lay, rc), "evaluate_corners": False}
                    for ci, rc in enumerate(cands_rec)
                ]
                resp = _run_slitho_batch(lay, mask_optics, cand_payload)
                evals_done += len(resp.get("results", []))
                improved_this_wave = False
                for ci, res in enumerate(resp["results"]):
                    sc = _score_contours_symmetric(lay, res.get("contours_nom_nm") or [])
                    if wave == 0 and ci == 0:
                        base_score = sc
                    if sc < best_score - 0.05:
                        best_score = sc
                        best_rec = dict(cands_rec[ci])
                        improved_this_wave = True

                if improved_this_wave:
                    stale_waves = 0
                else:
                    stale_waves += 1

                # Mid-mask live checkpoint every 10 waves so UI sees progress on long sweeps
                if (wave + 1) % 10 == 0:
                    item.update({
                        "base_epe_score": base_score,
                        "opt_epe_score": best_score,
                        "gain_pct": round(100.0 * (base_score - best_score) / max(base_score, 1e-6), 2),
                        "best_recipe": best_rec,
                        "total_evals": evals_done,
                        "runtime_sec": round(time.time() - tm0, 2),
                    })
                    state["elapsed_sec"] = round(time.time() - t0, 1)
                    _write_outputs(bdir, state)

                if wave >= 4 and stale_waves >= early_stop_patience:
                    early_stopped = True
                    break

                # Polite inter-wave yield so other lab members can acquire shared floating licenses smoothly
                if yield_pause_sec > 0 and wave + 1 < iterations:
                    time.sleep(yield_pause_sec)

            # Final S-Litho verification + GDS export on the server (even if stopped/budgeted mid-mask, saves best found!)
            gds_out = str(bdir / f"{lay['id']}_opt.gds")
            _run_slitho_batch(
                lay,
                mask_optics,
                [{"id": "final", "rects": _apply_simple_opc(lay, best_rec), "evaluate_corners": True, "export_gds_path": gds_out}],
            )
            evals_done += 1
            gain = round(100.0 * (base_score - best_score) / max(base_score, 1e-6), 2)
            item.update({
                "status": "done",
                "base_epe_score": base_score,
                "opt_epe_score": best_score,
                "gain_pct": gain,
                "best_recipe": best_rec,
                "total_evals": evals_done,
                "early_stopped": early_stopped,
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

        if stopped_by_user:
            state["status"] = "stopped"
            break
        if budget_hit:
            state["status"] = "budget_reached"
            break

    if state["status"] == "running":
        state["status"] = "completed"
    state["elapsed_sec"] = round(time.time() - t0, 1)
    _write_outputs(bdir, state)


if __name__ == "__main__":
    main()
