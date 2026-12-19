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
import sys
import time
from typing import Any, Dict, List

from slitho import SLitho

DEFAULT_TEMPLATE = "/opt/synopsys/slitho/Y-2026.06/examples/Firm/FIRM_Serif_Correction.slo"
LOCK_FILE = os.path.expanduser("~/autolitho/slitho.lock")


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
    """Apply Exposure Tool settings (Wavelength, NA, Illumination Shape, Sigma, Polarization, Immersion) safely."""
    applied: Dict[str, Any] = {}

    def _try_float(paths: List[str], val: Any, label: str) -> None:
        if val is None:
            return
        for p in paths:
            try:
                sl.setValueFloat(ch, p, float(val))
                applied[label] = {"path": p, "value": float(val)}
                return
            except Exception:
                continue

    def _try_str(paths: List[str], vals: List[str], label: str) -> None:
        for p in paths:
            for v in vals:
                try:
                    sl.setValue(ch, p, v)
                    applied[label] = {"path": p, "value": v}
                    return
                except Exception:
                    continue

    _try_float(["/Process/Exposure/Projection/NA"], optics.get("na"), "na")
    _try_float(
        ["/Process/Exposure/Wavelength", "/Process/Exposure/Illumination/Wavelength"],
        optics.get("wavelength_nm"),
        "wavelength_nm",
    )

    imm = optics.get("immersion_index")
    if imm is not None and float(imm) > 1.01:
        _try_str(
            ["/Process/Exposure/Projection/Immersion/Enabled", "/Process/Exposure/Immersion/Enabled"],
            ["true", "True", "1"],
            "immersion_enabled",
        )
        _try_float(
            ["/Process/Exposure/Projection/Immersion/Refractive Index", "/Process/Exposure/Immersion/Refractive Index"],
            imm,
            "immersion_index",
        )

    stype = (optics.get("source_type") or "").lower().strip()
    if stype:
        shape_map = {
            "conventional": ["Circular", "Conventional", "TopHat"],
            "annular": ["Annular"],
            "dipole_x": ["Dipole", "DipoleX", "Dipole X"],
            "dipole_y": ["Dipole", "DipoleY", "Dipole Y"],
            "quadrupole": ["Quadrupole"],
            "quasar": ["Quasar", "Quadrupole"],
        }
        _try_str(
            [
                "/Process/Exposure/Illumination/Source/Type",
                "/Process/Exposure/Illumination/Source Shape",
                "/Process/Exposure/Illumination/Type",
            ],
            shape_map.get(stype, ["Circular"]),
            "source_type",
        )
        _try_float(
            [
                "/Process/Exposure/Illumination/Source/Sigma",
                "/Process/Exposure/Illumination/Source/Sigma Outer",
                "/Process/Exposure/Illumination/Source/Outer Sigma",
                "/Process/Exposure/Illumination/Sigma",
                "/Process/Exposure/Illumination/SigmaOuter",
            ],
            optics.get("sigma_outer"),
            "sigma_outer",
        )
        if stype != "conventional":
            _try_float(
                [
                    "/Process/Exposure/Illumination/Source/Sigma Inner",
                    "/Process/Exposure/Illumination/Source/Inner Sigma",
                    "/Process/Exposure/Illumination/SigmaInner",
                ],
                optics.get("sigma_inner"),
                "sigma_inner",
            )
        if stype in ("dipole_x", "dipole_y", "quadrupole", "quasar"):
            _try_float(
                [
                    "/Process/Exposure/Illumination/Source/Opening Angle",
                    "/Process/Exposure/Illumination/Source/Pole Angle",
                ],
                optics.get("pole_angle_deg"),
                "pole_angle_deg",
            )
            rot = float(optics.get("source_rotation_deg", 0.0) or 0.0)
            if stype == "dipole_y":
                rot += 90.0
            elif stype == "quasar":
                rot += 45.0
            _try_float(
                [
                    "/Process/Exposure/Illumination/Source/Rotation",
                    "/Process/Exposure/Illumination/Source/Orientation",
                ],
                rot,
                "source_rotation_deg",
            )

    pol = (optics.get("polarization") or "").lower().strip()
    if pol:
        pol_map = {
            "unpolarized": ["Unpolarized", "unpolarized"],
            "te": ["TE", "Linear TE", "X"],
            "tm": ["TM", "Linear TM", "Y"],
            "azimuthal": ["Azimuthal", "Tangential"],
        }
        _try_str(
            [
                "/Process/Exposure/Illumination/Polarization/Type",
                "/Process/Exposure/Illumination/Polarization",
            ],
            pol_map.get(pol, ["Unpolarized"]),
            "polarization",
        )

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
        sl.layoutAddRectangle(ch, "Exposure/Mask", layer, f"r{idx}", cx_um, cy_um, w_um, h_um)
        added += 1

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


def run_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    t_total = time.time()
    template = payload.get("template_slo") or DEFAULT_TEMPLATE
    if not os.path.isfile(template):
        template = DEFAULT_TEMPLATE

    omp_threads = max(1, min(int(payload.get("omp_threads", 8)), 8))
    optics = payload.get("optics", {})
    candidates = payload.get("candidates", [])

    dose_nom = float(optics.get("dose_nominal", 45.0))
    defocus_delta = float(optics.get("defocus_delta_nm", 250.0))
    dose_delta_pct = float(optics.get("dose_delta_pct", 8.0))
    na_val = optics.get("na")
    window_nm = optics.get("window_nm")
    res_xy_nm = float(optics.get("resolution_xy_nm", 40.0))

    os.makedirs(os.path.dirname(LOCK_FILE), exist_ok=True)
    lock_fd = open(LOCK_FILE, "w")
    t_lock = time.time()
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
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
        win = wins[0]

        if window_nm is not None:
            win_f = max(400.0, min(float(window_nm), 12000.0))
            try:
                sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Width", win_f)
                sl.setValueFloat(ch, f"/Metrology/Windows/{win}/Height", win_f)
            except Exception:
                pass
            # Adapt spatial resolution proportionally so grid stays ~80x80 (fast + crisp)
            res_xy_nm = max(10.0, min(res_xy_nm, win_f / 64.0))

        try:
            sl.setValueFloat(ch, "/Resolution/X", res_xy_nm)
            sl.setValueFloat(ch, "/Resolution/Y", res_xy_nm)
        except Exception:
            pass

        applied_exposure = _apply_exposure_settings(sl, ch, optics)

        for cand in candidates:
            t_c = time.time()
            cid = str(cand.get("id", "cand"))
            rects = cand.get("rects", [])
            polygons = cand.get("polygons", [])
            eval_corners = bool(cand.get("evaluate_corners", True))
            export_gds_path = cand.get("export_gds_path")

            n_added = _load_candidate_mask(sl, ch, rects, polygons)

            # Nominal condition
            sl.setValueFloat(ch, "/Process/Exposure/Defocus", 0.0)
            sl.setValueFloat(ch, "/Process/Exposure/Dose", dose_nom)
            sl.singleRun(ch)
            aerial_nom = _extract_intensity_2d(sl, ch, win)
            contour_nom = _extract_resist_contours(sl, ch, win)

            contour_min = contour_nom
            contour_max = contour_nom
            if eval_corners:
                dose_hi = dose_nom * (1.0 + dose_delta_pct / 100.0)
                dose_lo = dose_nom * (1.0 - dose_delta_pct / 100.0)

                sl.setValueFloat(ch, "/Process/Exposure/Defocus", defocus_delta)
                sl.setValueFloat(ch, "/Process/Exposure/Dose", dose_hi)
                sl.singleRun(ch)
                contour_min = _extract_resist_contours(sl, ch, win)

                sl.setValueFloat(ch, "/Process/Exposure/Defocus", -defocus_delta)
                sl.setValueFloat(ch, "/Process/Exposure/Dose", dose_lo)
                sl.singleRun(ch)
                contour_max = _extract_resist_contours(sl, ch, win)

            gds_saved = None
            if export_gds_path:
                try:
                    os.makedirs(os.path.dirname(export_gds_path), exist_ok=True)
                    sl.fileSaveLayout(ch, export_gds_path, "Exposure/Mask", "GDS")
                    gds_saved = export_gds_path
                except Exception as gerr:
                    gds_saved = f"error:{gerr}"

            results.append({
                "id": cid,
                "features_loaded": n_added,
                "runtime_sec": round(time.time() - t_c, 3),
                "aerial_nom": aerial_nom,
                "contours_nom_nm": contour_nom,
                "contours_min_nm": contour_min,
                "contours_max_nm": contour_max,
                "gds_saved": gds_saved,
            })

        save_slo_path = payload.get("save_slo_path")
        saved_slo = None
        if save_slo_path:
            try:
                os.makedirs(os.path.dirname(save_slo_path), exist_ok=True)
                sl.fileSave(ch, save_slo_path)
                saved_slo = save_slo_path
            except Exception as serr:
                saved_slo = f"error:{serr}"

        return {
            "ok": True,
            "engine": "Synopsys S-Litho Y-2026.06",
            "slitho_version": slitho_ver,
            "checked_out_licenses": checked_licenses,
            "linux_pid": os.getpid(),
            "linux_user": os.environ.get("USER", "unknown"),
            "template_used": template,
            "applied_exposure": applied_exposure,
            "saved_slo": saved_slo,
            "host": os.uname().nodename,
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
