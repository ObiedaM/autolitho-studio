#!/usr/bin/env python3
"""Headless Synopsys Sentaurus Lithography (S-Litho Y-2026.06) Batch Worker v2.

Runs directly under:
    /opt/synopsys/slitho/Y-2026.06/bin/slitho_python3 ~/autolitho/worker/slitho_worker.py

Supports:
- Custom .slo process templates (user home or built-in Synopsys examples)
- Custom optics overrides (NA, Dose, Defocus delta, Dose delta %, Window nm, Resolution XY)
- Additive chrome rectangles (Layer 0:0), clear mousebite cutouts (Layer 1:0),
  AND arbitrary polygons (SL_Layout_Add_Polygon) imported from GDSII files
- Batched multi-candidate evaluation inside one headless session (--no-gui --adapt-omp <=8)
- Strict file-lock queuing + guaranteed sl.appTerminateAll() license release.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import socket
import sys
import time
from typing import Any, Dict, List

from slitho import SLitho


def _handle_termination_signal(signum: int, _frame: Any) -> None:
    """Convert SIGTERM/SIGHUP into SystemExit so finally: sl.appTerminateAll() + flock release ALWAYS run."""
    raise SystemExit(128 + signum)


for _sig_name in ("SIGTERM", "SIGHUP"):
    _sig = getattr(signal, _sig_name, None)
    if _sig is not None:
        try:
            signal.signal(_sig, _handle_termination_signal)
        except Exception:
            pass

DEFAULT_TEMPLATE = "/opt/synopsys/slitho/Y-2026.06/examples/Firm/FIRM_Serif_Correction.slo"
DEFAULT_TEMPLATE_248 = "/opt/synopsys/slitho/Y-2026.06/examples/Firm/start_UV113_PDB.slo"
DEFAULT_TEMPLATE_193 = "/opt/synopsys/slitho/Y-2026.06/examples/resist_calibrator/training/optical/ptd/GDS_Kirchh_template_45nm_node.slo"
SHARED_LOCK_FILE = "/tmp/autolitho_slitho_global.lock"
FALLBACK_LOCK_FILE = os.path.expanduser("~/autolitho/slitho.lock")


def _acquire_slitho_lock() -> tuple[Any, str]:
    """Acquire cross-user flock on /tmp/autolitho_slitho_global.lock so multiple lab users never collide on SL_ELITE."""
    # Opening with O_CREAT|O_RDONLY + flock works across different Linux users even with RHEL 8 fs.protected_regular=1!
    for candidate in (SHARED_LOCK_FILE, FALLBACK_LOCK_FILE):
        try:
            parent = os.path.dirname(candidate)
            if parent:
                os.makedirs(parent, exist_ok=True)
            fd_num = os.open(candidate, os.O_CREAT | os.O_RDONLY, 0o666)
            try:
                os.chmod(candidate, 0o666)
            except Exception:
                pass
            fh = os.fdopen(fd_num, "r")
            fcntl.flock(fh, fcntl.LOCK_EX)
            return fh, candidate
        except Exception:
            continue
    fh = open(FALLBACK_LOCK_FILE, "w")
    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh, FALLBACK_LOCK_FILE


def _extract_intensity_2d(sl: SLitho, ch: Any, win: str) -> Dict[str, Any]:
    eh = sl.exportCreate(ch, "SingleRun", "Intensity", 2)
    try:
        sl.exportSetMetrologyWindow(eh, win)
        sl.exportSetProcessComponent(eh, "Exposure")
        xs, ys, vals = sl.exportGetData2D(eh)
        return {
            "x_nm": [round(float(x), 2) for x in xs],
            "y_nm": [round(float(y), 2) for y in ys],
            "grid": [[round(float(v), 5) for v in row] for row in vals],
        }
    finally:
        sl.exportDestroy(eh)


def _extract_resist_contours(sl: SLitho, ch: Any, win: str) -> List[List[List[float]]]:
    sl.contourCollectorRelease(ch)
    sl.contourCollectorSetDataSource(ch, "single_run")
    sl.contourCollectorSetMetrologyWindows(ch, [win])
    sl.contourCollectorAddResist(ch, "Development", "Bottom", 0.0)
    sl.contourCollectorExtractComputedResults(ch)
    cdata = sl.contourCollectorGetData(ch)
    polys: List[List[List[float]]] = []
    if isinstance(cdata, (list, tuple)) and len(cdata) >= 2:
        groups = cdata[1]
        for grp in groups:
            if not isinstance(grp, (list, tuple)):
                continue
            for poly in grp:
                if isinstance(poly, (list, tuple)) and len(poly) >= 3:
                    polys.append([[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in poly])
    return polys


def _configure_layers(sl: SLitho, ch: Any) -> None:
    try:
        sl.setValue(ch, "/Process/Exposure/Mask/Overlap Correction", "Brightest")
    except Exception:
        pass
    try:
        sl.setValue(ch, "/Process/Exposure/Mask/Layout/Layers/{0:0}/Enabled", "true")
        sl.setValueFloat(ch, "/Process/Exposure/Mask/Layer Properties/Layers/{0:0}/Transmission", 0.0)
    except Exception:
        pass
    try:
        sl.setValue(ch, "/Process/Exposure/Mask/Layout/Layers/{1:0}/Enabled", "true")
        sl.setValueFloat(ch, "/Process/Exposure/Mask/Layer Properties/Layers/{1:0}/Transmission", 1.0)
        sl.setValueFloat(ch, "/Process/Exposure/Mask/Layer Properties/Layers/{1:0}/Phase", 0.0)
    except Exception:
        pass


def _apply_exposure_settings(sl: SLitho, ch: Any, optics: Dict[str, Any]) -> Dict[str, Any]:
    """Apply real Synopsys S-Litho Y-2026.06 Exposure settings (Immersion, NA, OAI Pupil, Polarization)."""
    applied: Dict[str, Any] = {}

    def _try_float(paths: List[str], val: Any, label: str) -> bool:
        if val is None:
            return False
        for p in paths:
            try:
                sl.setValueFloat(ch, p, float(val))
                applied[label] = {"path": p, "value": float(val)}
                return True
            except Exception:
                continue
        return False

    def _try_int(paths: List[str], val: Any, label: str) -> bool:
        if val is None:
            return False
        for p in paths:
            try:
                sl.setValueInt(ch, p, int(val))
                applied[label] = {"path": p, "value": int(val)}
                return True
            except Exception:
                continue
        return False

    def _try_str(paths: List[str], vals: List[str], label: str) -> bool:
        for p in paths:
            for v in vals:
                try:
                    sl.setValue(ch, p, v)
                    applied[label] = {"path": p, "value": v}
                    return True
                except Exception:
                    continue
        return False

    # 1. Liquid Immersion + Projection NA ordering (S-Litho requires immersion n>1 BEFORE NA > 0.9999,
    #    and lowering NA <= 0.95 BEFORE turning Liquid Immersion OFF when switching optics mid-session!)
    req_na = float(optics["na"]) if optics.get("na") is not None else None
    req_imm = float(optics.get("immersion_index") or 1.0)
    need_imm = (req_imm > 1.01) or (req_na is not None and req_na > 0.98)
    imm_active = False
    if need_imm:
        n_fluid = max(1.44, req_imm) if (req_na is not None and req_na > 0.98) else req_imm
        if _try_str(["/Process/Exposure/Liquid Immersion/Enabled"], ["true"], "immersion_enabled"):
            _try_float(["/Process/Exposure/Liquid Immersion/Refraction"], n_fluid, "immersion_index")
            imm_active = True
        if req_na is not None:
            max_na = (max(1.44, req_imm) * 0.97) if imm_active else 0.95
            safe_na = max(0.15, min(req_na, max_na))
            _try_float(["/Process/Exposure/Projection/NA"], safe_na, "na")
    else:
        if req_na is not None:
            safe_na = max(0.15, min(req_na, 0.95))
            _try_float(["/Process/Exposure/Projection/NA"], safe_na, "na")
        _try_str(["/Process/Exposure/Liquid Immersion/Enabled"], ["false"], "immersion_enabled")

    # 3. Illumination Pupil (exact S-Litho Y-2026.06 Multi Shape / Annular / Circle parameter tree)
    stype = (optics.get("source_type") or "").lower().strip()
    s_out = float(optics.get("sigma_outer") or 0.85)
    s_in = float(optics.get("sigma_inner") or 0.50)
    s_out = max(0.15, min(s_out, 0.98))
    s_in = max(0.05, min(s_in, s_out - 0.05))
    pole_ang = max(10.0, min(float(optics.get("pole_angle_deg") or 35.0), 80.0))
    rot_extra = float(optics.get("source_rotation_deg") or 0.0)

    if stype == "conventional":
        _try_str(["/Process/Exposure/Illumination/Pupil/Shape"], ["Circle"], "source_type")
        _try_float(["/Process/Exposure/Illumination/Pupil/Coherence"], s_out, "sigma_outer")
    elif stype == "annular":
        if _try_str(["/Process/Exposure/Illumination/Pupil/Shape"], ["Annular"], "source_type"):
            _try_float(["/Process/Exposure/Illumination/Pupil/Center Radius"], 0.5 * (s_in + s_out), "sigma_center")
            _try_float(["/Process/Exposure/Illumination/Pupil/Width"], max(0.05, s_out - s_in), "sigma_width")
    elif stype in ("dipole_x", "dipole_y", "quadrupole", "quasar"):
        n_seg = 2 if stype in ("dipole_x", "dipole_y") else 4
        rot = rot_extra
        if stype == "dipole_y":
            rot += 90.0
        elif stype == "quasar":
            rot += 45.0
        _try_str(["/Process/Exposure/Illumination/Pupil/Shape"], ["Multi Shape"], "source_type")
        _try_int(["/Process/Exposure/Illumination/Pupil/Number Of Elements"], 1, "pupil_elements")
        _try_str(["/Process/Exposure/Illumination/Pupil/Element:0/Enabled"], ["true"], "el0_enabled")
        _try_str(["/Process/Exposure/Illumination/Pupil/Element:0/Shape"], ["Multisegment"], "el0_shape")
        _try_int(["/Process/Exposure/Illumination/Pupil/Element:0/Number Of Segments"], n_seg, "segments")
        _try_float(["/Process/Exposure/Illumination/Pupil/Element:0/Inner Radius"], s_in, "sigma_inner")
        _try_float(["/Process/Exposure/Illumination/Pupil/Element:0/Outer Radius"], s_out, "sigma_outer")
        _try_float(["/Process/Exposure/Illumination/Pupil/Element:0/Angle"], pole_ang, "pole_angle_deg")
        _try_float(["/Process/Exposure/Illumination/Pupil/Element:0/Rotation Angle"], rot % 360.0, "source_rotation_deg")

    # 4. Polarization (exact S-Litho Y-2026.06 Polarization paths)
    pol = (optics.get("polarization") or "").lower().strip()
    if pol == "unpolarized":
        _try_str(["/Process/Exposure/Illumination/Polarization/Enabled"], ["false"], "polarization")
    elif pol in ("te", "azimuthal", "tm"):
        if _try_str(["/Process/Exposure/Illumination/Polarization/Enabled"], ["true"], "polarization"):
            _try_str(["/Process/Exposure/Illumination/Polarization/Type"], ["Sector", "Linear"], "polarization_type")

    return applied


def _load_candidate_mask(
    sl: SLitho,
    ch: Any,
    rects: List[Dict[str, Any]],
    polygons: List[Dict[str, Any]],
) -> int:
    sl.layoutClear(ch, "Exposure/Mask")
    added = 0
    for idx, r in enumerate(rects):
        w_nm = float(r.get("width", 0.0))
        h_nm = float(r.get("height", 0.0))
        if w_nm <= 1.0 or h_nm <= 1.0:
            continue
        cx_um = float(r.get("cx", 0.0)) / 1000.0
        cy_um = float(r.get("cy", 0.0)) / 1000.0
        w_um = w_nm / 1000.0
        h_um = h_nm / 1000.0
        pol = int(r.get("polarity", 1))
        layer = "0:0" if pol > 0 else "1:0"
        try:
            sl.layoutAddRectangle(ch, "Exposure/Mask", layer, f"r{idx}", cx_um, cy_um, w_um, h_um)
            added += 1
        except Exception:
            # Some templates (e.g. 193i AttPSM) only define primary layer 0:0
            continue

    for pidx, p in enumerate(polygons):
        pts = p.get("points_nm") or []
        if len(pts) < 3:
            continue
        xs = [float(pt[0]) / 1000.0 for pt in pts]
        ys = [float(pt[1]) / 1000.0 for pt in pts]
        pol = int(p.get("polarity", 1))
        layer = "0:0" if pol > 0 else "1:0"
        try:
            sl.layoutAddPolygon(ch, "Exposure/Mask", layer, f"p{pidx}", xs, ys)
            added += 1
        except Exception:
            pass
    return added


def _optics_signature(opt: Dict[str, Any]) -> tuple:
    """Normalized key of exposure/pupil settings so S-Litho is only reconfigured when optics actually change."""
    na_val = round(float(opt["na"]), 5) if opt.get("na") is not None else None
    return (
        na_val,
        round(float(opt.get("immersion_index") or 1.0), 4),
        str(opt.get("source_type") or "").lower().strip(),
        round(float(opt.get("sigma_outer") or 0.85), 4),
        round(float(opt.get("sigma_inner") or 0.50), 4),
        round(float(opt.get("pole_angle_deg") or 35.0), 3),
        round(float(opt.get("source_rotation_deg") or 0.0), 3),
        str(opt.get("polarization") or "").lower().strip(),
    )


def _merge_candidate_optics(base_optics: Dict[str, Any], override: Any) -> Dict[str, Any]:
    """Merge an optional per-candidate optics dict (e.g. for 13D Joint SMO) onto base optics."""
    if not isinstance(override, dict) or not override:
        return base_optics
    merged = dict(base_optics)
    for k, v in override.items():
        if v is not None:
            merged[k] = v
    return merged


def _pick_template(requested: str | None, optics: Dict[str, Any]) -> tuple[str, bool]:
    """Select the physically matching Synopsys resist template when no explicit custom .slo was chosen."""
    if requested and os.path.isfile(requested):
        return requested, False
    wl = float(optics.get("wavelength_nm") or 405.0)
    na = float(optics.get("na") or 0.40)
    imm = float(optics.get("immersion_index") or 1.0)
    if (wl <= 210.0 or na > 0.98 or imm > 1.01) and os.path.isfile(DEFAULT_TEMPLATE_193):
        return DEFAULT_TEMPLATE_193, True
    if (210.0 < wl <= 280.0) and os.path.isfile(DEFAULT_TEMPLATE_248):
        return DEFAULT_TEMPLATE_248, True
    return DEFAULT_TEMPLATE, False


def run_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    t_total = time.time()
    optics = payload.get("optics", {})
    template, auto_switched_resist = _pick_template(payload.get("template_slo"), optics)

    omp_threads = max(1, min(int(payload.get("omp_threads", 8)), 8))
    candidates = payload.get("candidates", [])

    dose_nom = float(optics.get("dose_nominal", 45.0))
    defocus_delta = float(optics.get("defocus_delta_nm", 250.0))
    dose_delta_pct = float(optics.get("dose_delta_pct", 8.0))
    window_nm = optics.get("window_nm")
    res_xy_nm = float(optics.get("resolution_xy_nm", 40.0))

    t_lock = time.time()
    lock_fd, lock_path_used = _acquire_slitho_lock()
    lock_wait = time.time() - t_lock

    sl = SLitho()
    results: List[Dict[str, Any]] = []
    try:
        t_start = time.time()
        ch = sl.appStart(["slitho", "--no-gui", "--adapt-omp", str(omp_threads), "--wait-for-license", "20"])
        startup_sec = time.time() - t_start

        sl.fileLoad(ch, template)
        _configure_layers(sl, ch)

        # Collect verifiable proof-of-execution directly from the live Synopsys S-Litho binary!
        slitho_ver = "Y-2026.06"
        checked_licenses: List[str] = []
        try:
            slitho_ver = str(sl.appGetVersion(ch))
        except Exception:
            pass
        try:
            lics = sl.appListCheckedOutLicenseKeys(ch)
            if isinstance(lics, (list, tuple)):
                checked_licenses = [str(x) for x in lics]
            elif lics:
                checked_licenses = [str(lics)]
        except Exception:
            pass

        wins = sl.metrologyGetWindowNames(ch)
        if not wins:
            raise RuntimeError("No metrology windows found in S-Litho .slo template.")
        win = wins[0]

        if window_nm is not None:
            win_f = max(400.0, min(float(window_nm), 12000.0))
            try:
                sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Center/X", 0.0)
                sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Center/Y", 0.0)
                sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Width", win_f)
                sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Height", win_f)
            except Exception:
                pass
            # Adapt spatial resolution proportionally so grid stays ~80x80 (fast + crisp)
            res_xy_nm = max(10.0, min(res_xy_nm, win_f / 64.0))

        # When auto-switching to a 193i/248nm resist template, adapt default i-Line dose & DoF cleanly
        if auto_switched_resist:
            try:
                tpl_dose = float(sl.getValueFloat(ch, "/Process/Exposure/Dose"))
                if abs(dose_nom - 45.0) < 0.05 and tpl_dose > 1.0:
                    dose_nom = tpl_dose
            except Exception:
                pass
            if template == DEFAULT_TEMPLATE_193 and defocus_delta > 80.0:
                defocus_delta = 50.0
            elif template == DEFAULT_TEMPLATE_248 and defocus_delta > 140.0:
                defocus_delta = 100.0

        try:
            sl.setValueFloat(ch, "/Resolution/X", res_xy_nm)
            sl.setValueFloat(ch, "/Resolution/Y", res_xy_nm)
        except Exception:
            pass

        applied_exposure = _apply_exposure_settings(sl, ch, optics)
        current_opt_sig = _optics_signature(optics)
        optics_reconfigs = 1
        current_win_nm = float(window_nm) if window_nm is not None else None
        current_res_nm = float(res_xy_nm)
        default_include_aerial = bool(payload.get("include_aerial", True))

        for cand in candidates:
            t_c = time.time()
            cid = str(cand.get("id", "cand"))
            rects = cand.get("rects", [])
            polygons = cand.get("polygons", [])
            eval_corners = bool(cand.get("evaluate_corners", True))
            export_gds_path = cand.get("export_gds_path")
            include_aerial = bool(cand.get("include_aerial", default_include_aerial))

            # Per-candidate optics override (13D Joint SMO): only reconfigure S-Litho when optics actually change!
            cand_override = cand.get("optics") if isinstance(cand.get("optics"), dict) else None
            eff_optics = _merge_candidate_optics(optics, cand_override)
            eff_sig = _optics_signature(eff_optics)
            cand_applied_exp = None
            if eff_sig != current_opt_sig:
                cand_applied_exp = _apply_exposure_settings(sl, ch, eff_optics)
                current_opt_sig = eff_sig
                optics_reconfigs += 1

            # Optional per-candidate window / resolution override
            if cand_override and cand_override.get("window_nm") is not None:
                c_win = max(400.0, min(float(cand_override["window_nm"]), 12000.0))
                if current_win_nm is None or abs(c_win - current_win_nm) > 1e-3:
                    try:
                        sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Center/X", 0.0)
                        sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Center/Y", 0.0)
                        sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Width", c_win)
                        sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Height", c_win)
                    except Exception:
                        pass
                    current_win_nm = c_win
            if cand_override and cand_override.get("resolution_xy_nm") is not None:
                c_res = max(10.0, min(float(cand_override["resolution_xy_nm"]), 120.0))
                if abs(c_res - current_res_nm) > 1e-3:
                    try:
                        sl.setValueFloat(ch, "/Resolution/X", c_res)
                        sl.setValueFloat(ch, "/Resolution/Y", c_res)
                    except Exception:
                        pass
                    current_res_nm = c_res

            c_dose_nom = (
                float(cand_override["dose_nominal"])
                if (cand_override and cand_override.get("dose_nominal") is not None)
                else dose_nom
            )
            c_defocus_delta = (
                float(cand_override["defocus_delta_nm"])
                if (cand_override and cand_override.get("defocus_delta_nm") is not None)
                else defocus_delta
            )
            c_dose_delta_pct = (
                float(cand_override["dose_delta_pct"])
                if (cand_override and cand_override.get("dose_delta_pct") is not None)
                else dose_delta_pct
            )

            n_added = _load_candidate_mask(sl, ch, rects, polygons)

            # Nominal condition
            sl.setValueFloat(ch, "/Process/Exposure/Defocus", 0.0)
            sl.setValueFloat(ch, "/Process/Exposure/Dose", c_dose_nom)
            sl.singleRun(ch)
            aerial_nom = _extract_intensity_2d(sl, ch, win) if include_aerial else None
            contour_nom = _extract_resist_contours(sl, ch, win)

            contour_min = contour_nom
            contour_max = contour_nom
            if eval_corners:
                dose_hi = c_dose_nom * (1.0 + c_dose_delta_pct / 100.0)
                dose_lo = c_dose_nom * (1.0 - c_dose_delta_pct / 100.0)

                sl.setValueFloat(ch, "/Process/Exposure/Defocus", c_defocus_delta)
                sl.setValueFloat(ch, "/Process/Exposure/Dose", dose_hi)
                sl.singleRun(ch)
                contour_min = _extract_resist_contours(sl, ch, win)

                sl.setValueFloat(ch, "/Process/Exposure/Defocus", -c_defocus_delta)
                sl.setValueFloat(ch, "/Process/Exposure/Dose", dose_lo)
                sl.singleRun(ch)
                contour_max = _extract_resist_contours(sl, ch, win)

            gds_saved = None
            if export_gds_path:
                try:
                    gds_expanded = os.path.expanduser(str(export_gds_path))
                    gds_parent = os.path.dirname(gds_expanded)
                    if gds_parent:
                        os.makedirs(gds_parent, exist_ok=True)
                    sl.fileSaveLayout(ch, gds_expanded, "Exposure/Mask", "GDS")
                    gds_saved = gds_expanded
                except Exception as gerr:
                    gds_saved = f"error:{gerr}"

            res_entry: Dict[str, Any] = {
                "id": cid,
                "features_loaded": n_added,
                "runtime_sec": round(time.time() - t_c, 3),
                "aerial_nom": aerial_nom,
                "contours_nom_nm": contour_nom,
                "contours_min_nm": contour_min,
                "contours_max_nm": contour_max,
                "gds_saved": gds_saved,
            }
            if cand_applied_exp is not None:
                res_entry["applied_exposure"] = cand_applied_exp
            results.append(res_entry)

        save_slo_path = payload.get("save_slo_path")
        saved_slo = None
        if save_slo_path:
            try:
                slo_expanded = os.path.expanduser(str(save_slo_path))
                slo_parent = os.path.dirname(slo_expanded)
                if slo_parent:
                    os.makedirs(slo_parent, exist_ok=True)
                sl.fileSave(ch, slo_expanded)
                saved_slo = slo_expanded
            except Exception as serr:
                saved_slo = f"error:{serr}"

        return {
            "ok": True,
            "engine": "Synopsys S-Litho Y-2026.06",
            "worker_version": "6.6.0",
            "slitho_version": slitho_ver,
            "checked_out_licenses": checked_licenses,
            "linux_pid": os.getpid(),
            "linux_user": os.environ.get("USER", "unknown"),
            "template_used": template,
            "applied_exposure": applied_exposure,
            "optics_reconfigs": optics_reconfigs,
            "saved_slo": saved_slo,
            "host": socket.gethostname(),
            "omp_threads": omp_threads,
            "lock_wait_sec": round(lock_wait, 3),
            "startup_sec": round(startup_sec, 3),
            "total_sec": round(time.time() - t_total, 3),
            "results": results,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "total_sec": round(time.time() - t_total, 3),
        }
    finally:
        try:
            sl.appTerminateAll()
        except Exception:
            pass
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()
        except Exception:
            pass


def main() -> None:
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        with open(sys.argv[1], "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    else:
        payload = json.loads(sys.stdin.read())

    out = run_job(payload)
    sys.stdout.write("\n__AUTOLITHO_JSON_BEGIN__\n")
    sys.stdout.write(json.dumps(out))
    sys.stdout.write("\n__AUTOLITHO_JSON_END__\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
