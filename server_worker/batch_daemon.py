#!/usr/bin/env python3
"""Detached Server-Side Overnight Daemon v6.6.0 for Campus Linux Synopsys S-Litho Servers.

Runs completely detached on the campus Linux server via:
    nohup /opt/synopsys/slitho/Y-2026.06/bin/slitho_python3 ~/autolitho/batches/<id>/batch_daemon.py \
          ~/autolitho/batches/<id>/batch_spec.json > ~/autolitho/batches/<id>/daemon.log 2>&1 < /dev/null &

Single-Source-of-Truth Two-Tier Architecture (v6.6.0):
  - Mode A (Full Desktop Parity): When ~/autolitho/core/ exists and numpy + scipy are importable
    (auto-reexecing into ~/autolitho/venv/bin/python or /usr/bin/python3 with the same PID when needed),
    dynamically imports the EXACT synced desktop `backend.*` solvers & metrics and drives Synopsys
    S-Litho via `SubprocessSLithoEngine` (`metrics_source="native_slitho"`).
  - Mode B (Upgraded Pure-Stdlib Fallback): Zero external dependencies! Runs true 9-knob Mirjalili
    GWO (`gwo_opc`), true 13D Joint SMO (`smo_gwo` with per-candidate optics), and hotspot-guided
    diagnostic OPC (`agentic_opc` / `adaptive_opc`) scored directly on native S-Litho resist contours
    (`metrics_source="native_slitho_contour"`).

Hardened Guarantees:
  - best_score = float("inf") anchored to baseline (NEVER 999.0 — eliminates fake +97% zero-recipe gains)
  - 0-rect empty layouts skipped immediately with 0 S-Litho evals wasted
  - Automatic (layout_id, solver) duplicate queue deduplication
  - Honest solver labels + full Masks x Selected Solvers execution matrix
  - Full 3-corner PVBand OR Fast Nominal + Mandatory Final 3-Corner S-Litho Signoff
  - Optional pure-stdlib HTTPS/SMTP home result delivery with chmod 600 secret isolation & air-gap resilience
"""

from __future__ import annotations

import csv
import email.message
import ipaddress
import json
import math
import os
import random
import re
import shutil
import smtplib
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

WORKER_PATH = os.path.expanduser("~/autolitho/worker/slitho_worker.py")
DEFAULT_SLITHO_PY = "/opt/synopsys/slitho/Y-2026.06/bin/slitho_python3"
SLITHO_PY = (
    os.environ.get("AUTOLITHO_SLITHO_PY")
    or (sys.executable if "slitho" in sys.executable.lower() else DEFAULT_SLITHO_PY)
)
BEGIN_TAG = "__AUTOLITHO_JSON_BEGIN__"
END_TAG = "__AUTOLITHO_JSON_END__"
DAEMON_VERSION = "6.6.0"

SOLVER_ALIASES: Dict[str, str] = {
    "agentic_opc": "agentic_opc",
    "agentic": "agentic_opc",
    "adaptive_opc": "adaptive_opc",
    "adaptive": "adaptive_opc",
    "gwo_opc": "gwo_opc",
    "gwo": "gwo_opc",
    "smo_gwo": "smo_gwo",
    "smo": "smo_gwo",
    "gradient_ilt": "gradient_ilt",
    "ilt": "gradient_ilt",
}

SOLVER_LABELS: Dict[str, str] = {
    "agentic_opc": "AutoLitho Agentic AI (Closed-Loop OPC)",
    "adaptive_opc": "Adaptive Diagnostic OPC",
    "gwo_opc": "Mirjalili GWO-OPC (9-Knob)",
    "smo_gwo": "Joint Source-Mask Optimization (13D SMO-GWO)",
    "gradient_ilt": "Gradient ILT + S-Litho Signoff",
}

OPC_PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "edge_bias_nm": (-90.0, 120.0),
    "serif_size_nm": (0.0, 280.0),
    "serif_offset_nm": (-40.0, 130.0),
    "hammerhead_ext_nm": (0.0, 220.0),
    "hammerhead_flare_nm": (0.0, 160.0),
    "mousebite_size_nm": (0.0, 240.0),
    "mousebite_offset_nm": (-60.0, 100.0),
    "sraf_width_nm": (0.0, 145.0),
    "sraf_shift_nm": (-120.0, 160.0),
}
OPC_PARAM_NAMES: List[str] = list(OPC_PARAM_BOUNDS.keys())
SMO_SOURCE_MODES: List[str] = ["conventional", "annular", "dipole_x", "dipole_y", "quadrupole", "quasar"]

_DISCORD_HOSTS = frozenset({"discord.com", "discordapp.com", "ptb.discord.com", "canary.discord.com"})


def _normalize_solver_id(raw: str) -> str:
    key = str(raw or "gwo_opc").strip().lower()
    return SOLVER_ALIASES.get(key, "gwo_opc")


def _safe_pct_reduction(base: float, opt: float) -> float:
    b = float(base)
    o = float(opt)
    if not math.isfinite(b) or not math.isfinite(o) or b <= 1e-6:
        return 0.0
    return round(100.0 * (b - o) / b, 2)


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return lo if val < lo else (hi if val > hi else val)


def _positive_rects(layout: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in layout.get("rects", []) or []:
        try:
            pol = int(r.get("polarity", 1))
            w = float(r.get("width", 0.0))
            h = float(r.get("height", 0.0))
            if pol > 0 and w > 1e-6 and h > 1e-6:
                out.append(r)
        except (TypeError, ValueError):
            continue
    return out


# -------------------- Pure-Stdlib Geometry, MRC & 9-Knob OPC Synthesizer --------------------

def _box_gap_d(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    gx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    gy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(gx, gy)


def _max_safe_bias_d(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], req_space: float) -> float:
    gx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    gy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    if math.hypot(gx, gy) <= req_space:
        return 0.0
    g_max, g_min = max(gx, gy), min(gx, gy)
    if g_max - g_min >= req_space:
        return max(0.0, 0.5 * (g_max - req_space))
    disc = max(0.0, 2.0 * req_space * req_space - (gx - gy) * (gx - gy))
    return max(0.0, 0.25 * ((gx + gy) - math.sqrt(disc)))


def _group_pos_dicts(pos_rects: List[Dict[str, Any]]) -> Tuple[List[int], Dict[Tuple[int, int], float], float]:
    n = len(pos_rects)
    if n == 0:
        return [], {}, 1e9
    boxes = [
        (float(r["cx"]) - 0.5 * float(r["width"]), float(r["cy"]) - 0.5 * float(r["height"]),
         float(r["cx"]) + 0.5 * float(r["width"]), float(r["cy"]) + 0.5 * float(r["height"]))
        for r in pos_rects
    ]
    groups = [-1] * n
    gid = 0
    for i in range(n):
        if groups[i] != -1:
            continue
        q = [i]
        groups[i] = gid
        while q:
            u = q.pop()
            bu = boxes[u]
            for v in range(n):
                if groups[v] == -1 and _box_gap_d(bu, boxes[v]) <= 1.0:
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
            d = _box_gap_d(boxes[i], boxes[j])
            k = (min(gi, gj), max(gi, gj))
            if d < pair_gap.get(k, 1e9):
                pair_gap[k] = d
            if d < gmin:
                gmin = d
    return groups, pair_gap, gmin


def _clip_box_d(
    box: Tuple[float, float, float, float],
    obs: Tuple[float, float, float, float],
    req_space: float,
    anchor_x: float,
    anchor_y: float,
) -> Optional[Tuple[float, float, float, float]]:
    if _box_gap_d(box, obs) >= req_space - 1e-6:
        return box
    ax0, ay0, ax1, ay1 = box
    bx0, by0, bx1, by1 = obs
    fx0, fy0, fx1, fy1 = bx0 - req_space, by0 - req_space, bx1 + req_space, by1 + req_space
    cands = []
    if ax0 < fx0 and anchor_x <= 0.5 * (bx0 + bx1):
        c = (ax0, ay0, min(ax1, fx0), ay1)
        if c[2] - c[0] >= 12.0 and c[3] - c[1] >= 12.0:
            cands.append(((c[2] - c[0]) * (c[3] - c[1]), c))
    if ax1 > fx1 and anchor_x >= 0.5 * (bx0 + bx1):
        c = (max(ax0, fx1), ay0, ax1, ay1)
        if c[2] - c[0] >= 12.0 and c[3] - c[1] >= 12.0:
            cands.append(((c[2] - c[0]) * (c[3] - c[1]), c))
    if ay0 < fy0 and anchor_y <= 0.5 * (by0 + by1):
        c = (ax0, ay0, ax1, min(ay1, fy0))
        if c[2] - c[0] >= 12.0 and c[3] - c[1] >= 12.0:
            cands.append(((c[2] - c[0]) * (c[3] - c[1]), c))
    if ay1 > fy1 and anchor_y >= 0.5 * (by0 + by1):
        c = (ax0, max(ay0, fy1), ax1, ay1)
        if c[2] - c[0] >= 12.0 and c[3] - c[1] >= 12.0:
            cands.append(((c[2] - c[0]) * (c[3] - c[1]), c))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0], reverse=True)
    return cands[0][1]


def _sanitize_recipe_dict(rec: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, (lo, hi) in OPC_PARAM_BOUNDS.items():
        try:
            v = float(rec.get(k, 0.0) or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        v = _clamp(v, lo, hi)
        if k in ("serif_size_nm", "mousebite_size_nm", "sraf_width_nm") and v < 12.0:
            v = 0.0
        if k == "hammerhead_ext_nm" and v < 8.0:
            v = 0.0
        out[k] = round(v, 2)
    return out


def _apply_opc_recipe_stdlib(
    layout: Dict[str, Any],
    rec: Dict[str, Any],
    optics: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Full 9-knob MRC-compliant pure-stdlib OPC synthesizer (matches backend/optimizers/opc_recipe.py)."""
    clean = _sanitize_recipe_dict(rec)
    bias = clean["edge_bias_nm"]
    s_sz = clean["serif_size_nm"]
    s_off = clean["serif_offset_nm"]
    hh_ext = clean["hammerhead_ext_nm"]
    hh_flare = clean["hammerhead_flare_nm"]
    mb_sz = clean["mousebite_size_nm"]
    mb_off = clean["mousebite_offset_nm"]
    sraf_w = clean["sraf_width_nm"]
    sraf_shift = clean["sraf_shift_nm"]

    raw_rects = layout.get("rects", []) or []
    pos_rects = [r for r in raw_rects if int(r.get("polarity", 1)) > 0]
    pos_boxes = [
        (float(r["cx"]) - 0.5 * float(r["width"]), float(r["cy"]) - 0.5 * float(r["height"]),
         float(r["cx"]) + 0.5 * float(r["width"]), float(r["cy"]) + 0.5 * float(r["height"]))
        for r in pos_rects
    ]
    groups, pair_gap, global_min_gap = _group_pos_dicts(pos_rects)
    lam = float((optics or {}).get("wavelength_nm") or layout.get("wavelength_nm") or 193.0)
    na = max(float((optics or {}).get("na") or layout.get("na") or 1.35), 0.05)
    rayleigh_nm = 0.5 * lam / na

    # MRC Rule 1: Cap positive uniform bias to preserve Euclidean inter-net spacing
    if global_min_gap < 1e8 and bias > 0.0:
        max_b = bias
        for i in range(len(pos_boxes)):
            for j in range(i + 1, len(pos_boxes)):
                gi, gj = groups[i], groups[j]
                if gi == gj:
                    continue
                pgap = pair_gap.get((min(gi, gj), max(gi, gj)), global_min_gap)
                req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                bl = _max_safe_bias_d(pos_boxes[i], pos_boxes[j], req)
                if bl < max_b:
                    max_b = bl
        bias = min(bias, round(max_b, 2))

    out: List[Dict[str, Any]] = []
    main_pos_entries: List[Tuple[int, Tuple[float, float, float, float]]] = []
    pos_i = 0
    for idx, r in enumerate(raw_rects):
        rw = float(r["width"])
        rh = float(r["height"])
        w = max(min(24.0, rw), rw + 2.0 * bias)
        h = max(min(24.0, rh), rh + 2.0 * bias)
        cx, cy = float(r["cx"]), float(r["cy"])
        pol = int(r.get("polarity", 1))
        out.append({
            "name": f"m{idx}", "cx": cx, "cy": cy,
            "width": round(w, 2), "height": round(h, 2), "polarity": pol, "role": "main",
        })
        if pol > 0:
            main_pos_entries.append((groups[pos_i], (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)))
            pos_i += 1

    def _owner_gid(px: float, py: float) -> int:
        if not pos_boxes:
            return -1
        best_i = min(range(len(pos_boxes)), key=lambda i_: _box_gap_d((px, py, px, py), pos_boxes[i_]))
        return groups[best_i]

    placed_assists: List[Tuple[int, Tuple[float, float, float, float]]] = []

    def _mrc_safe_assist(
        cx: float, cy: float, w: float, h: float,
        ogid: int, ax: float, ay: float,
    ) -> Optional[Tuple[float, float, float, float]]:
        box: Optional[Tuple[float, float, float, float]] = (
            cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h
        )
        if ogid >= 0 and global_min_gap < 1e8:
            for other_gid, ob in main_pos_entries:
                if other_gid == ogid or box is None:
                    continue
                pgap = pair_gap.get((min(ogid, other_gid), max(ogid, other_gid)), global_min_gap)
                req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                box = _clip_box_d(box, ob, req, ax, ay)
            for other_gid, ab in placed_assists:
                if other_gid == ogid or box is None:
                    continue
                pgap = pair_gap.get((min(ogid, other_gid), max(ogid, other_gid)), global_min_gap)
                req = min(pgap * 0.80, max(28.0, 0.65 * rayleigh_nm))
                box = _clip_box_d(box, ab, req, ax, ay)
        if box is not None and ogid >= 0:
            if not any(_box_gap_d(box, ob) <= 0.5 for og, ob in main_pos_entries if og == ogid):
                return None
        return box

    # 2. Outer corner serifs
    if s_sz >= 12.0:
        for idx, c in enumerate(layout.get("outer_corners", []) or []):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            ogid = _owner_gid(x, y)
            box = _mrc_safe_assist(x + sx * (bias + s_off), y + sy * (bias + s_off), s_sz, s_sz, ogid, x, y)
            if box is None:
                continue
            out.append({
                "name": f"s{idx}",
                "cx": round(0.5 * (box[0] + box[2]), 2),
                "cy": round(0.5 * (box[1] + box[3]), 2),
                "width": round(box[2] - box[0], 2),
                "height": round(box[3] - box[1], 2),
                "polarity": 1, "role": "serif",
            })
            placed_assists.append((ogid, box))

    # 3. Line-end hammerheads
    if hh_ext >= 8.0 or hh_flare >= 10.0:
        for idx, le in enumerate(layout.get("line_ends", []) or []):
            ex, ey, direction, span_w = float(le[0]), float(le[1]), str(le[2]), float(le[3])
            ogid = _owner_gid(ex, ey)
            cap_w = span_w + 2.0 * (bias + hh_flare)
            cap_depth = max(0.0, hh_ext) + max(24.0, min(70.0, span_w * 0.25))
            if direction == "N":
                cx, cy, w, h = ex, ey + bias + hh_ext - cap_depth * 0.5, cap_w, cap_depth
            elif direction == "S":
                cx, cy, w, h = ex, ey - bias - hh_ext + cap_depth * 0.5, cap_w, cap_depth
            elif direction == "E":
                cx, cy, w, h = ex + bias + hh_ext - cap_depth * 0.5, ey, cap_depth, cap_w
            else:
                cx, cy, w, h = ex - bias - hh_ext + cap_depth * 0.5, ey, cap_depth, cap_w
            box = _mrc_safe_assist(cx, cy, max(24.0, w), max(24.0, h), ogid, ex, ey)
            if box is None:
                continue
            out.append({
                "name": f"h{idx}",
                "cx": round(0.5 * (box[0] + box[2]), 2),
                "cy": round(0.5 * (box[1] + box[3]), 2),
                "width": round(box[2] - box[0], 2),
                "height": round(box[3] - box[1], 2),
                "polarity": 1, "role": "hammerhead",
            })
            placed_assists.append((ogid, box))

    # 4. Sub-resolution Assist Features (SRAFs)
    if sraf_w >= 12.0:
        sw = min(sraf_w, max(24.0, 0.58 * rayleigh_nm))
        sraf_clear = max(28.0, 0.55 * rayleigh_nm)
        for idx, sl in enumerate(layout.get("sraf_slots", []) or []):
            sx, sy, slot_w, slot_h = float(sl[0]), float(sl[1]), float(sl[2]), float(sl[3])
            if slot_h >= slot_w:
                scx, scy, cw, ch = sx + (1.0 if sx >= 0 else -1.0) * sraf_shift, sy, sw, slot_h
            else:
                scx, scy, cw, ch = sx, sy + (1.0 if sy >= 0 else -1.0) * sraf_shift, slot_w, sw
            sbox = (scx - 0.5 * cw, scy - 0.5 * ch, scx + 0.5 * cw, scy + 0.5 * ch)
            too_close = any(_box_gap_d(sbox, ob) < sraf_clear for _, ob in main_pos_entries) or any(
                _box_gap_d(sbox, ab) < sraf_clear for _, ab in placed_assists
            )
            if too_close:
                continue
            out.append({
                "name": f"a{idx}", "cx": round(scx, 2), "cy": round(scy, 2),
                "width": round(cw, 2), "height": round(ch, 2), "polarity": 1, "role": "sraf",
            })

    # 5. Inner concave corner mousebites (polarity = -1)
    if mb_sz >= 12.0:
        eff_mb_off = min(mb_off, 0.30 * mb_sz)
        for idx, c in enumerate(layout.get("inner_corners", []) or []):
            x, y, sx, sy = float(c[0]), float(c[1]), float(c[2]), float(c[3])
            out.append({
                "name": f"b{idx}",
                "cx": round(x + sx * (bias - eff_mb_off), 2),
                "cy": round(y + sy * (bias - eff_mb_off), 2),
                "width": round(mb_sz, 2), "height": round(mb_sz, 2), "polarity": -1, "role": "mousebite",
            })
    return out


# Backward-compatible alias
_apply_simple_opc = _apply_opc_recipe_stdlib


def _recommend_mask_optics(layout: Dict[str, Any], base_optics: Dict[str, Any]) -> Dict[str, Any]:
    """Per-mask Rayleigh Auto-Match Exposure (mirrors backend/layouts/library.py::recommend_exposure_for_layout)."""
    rects = _positive_rects(layout)
    win = float(layout.get("window_nm") or base_optics.get("window_nm") or 3200.0)
    if not rects:
        return dict(base_optics)

    min_cd = min(min(float(r["width"]), float(r["height"])) for r in rects)
    square_cnt = sum(1 for r in rects if 0.72 <= (float(r["width"]) / max(float(r["height"]), 1.0)) <= 1.38)
    n_feats = len(rects)

    g_n = 64
    half = win / 2.0
    grid = [[0] * g_n for _ in range(g_n)]
    for r in rects:
        rx0 = float(r["cx"]) - float(r["width"]) / 2.0
        rx1 = float(r["cx"]) + float(r["width"]) / 2.0
        ry0 = float(r["cy"]) - float(r["height"]) / 2.0
        ry1 = float(r["cy"]) + float(r["height"]) / 2.0
        c0 = max(0, min(g_n - 1, int(((rx0 + half) / win) * g_n)))
        c1 = max(0, min(g_n, int(((rx1 + half) / win) * g_n) + 1))
        r0 = max(0, min(g_n - 1, int(((half - ry1) / win) * g_n)))
        r1 = max(0, min(g_n, int(((half - ry0) / win) * g_n) + 1))
        for rr in range(r0, r1):
            row = grid[rr]
            for cc in range(c0, c1):
                row[cc] = 1
    ve = sum(abs(grid[rr][cc] - grid[rr][cc - 1]) for rr in range(g_n) for cc in range(1, g_n))
    he = sum(abs(grid[rr][cc] - grid[rr - 1][cc]) for rr in range(1, g_n) for cc in range(g_n))
    vh_ratio = ve / max(float(he), 1e-6)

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
    elif n_feats == 1:
        stype, si, so, pol, ang = "annular", 0.48, 0.82, "unpolarized", 45.0
    elif vh_ratio > 2.8:
        stype, si, so, pol, ang = "dipole_x", 0.52, 0.88, "te", 48.0
    elif vh_ratio < (1.0 / 2.8):
        stype, si, so, pol, ang = "dipole_y", 0.52, 0.88, "te", 48.0
    else:
        stype = "quasar" if lam <= 193.0 else "quadrupole"
        si, so, pol, ang = (0.58, 0.90, "azimuthal" if imm > 1.0 else "te", 40.0)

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
        "template_slo": "",
    })
    return out


# -------------------- Exact Seam-Free Union Boundary & Pure-Stdlib Contour Metrology --------------------

def _merge_intervals(ivs: List[Tuple[float, float]], tol: float = 1e-6) -> List[Tuple[float, float]]:
    if not ivs:
        return []
    ivs_sorted = sorted(ivs)
    merged: List[Tuple[float, float]] = [ivs_sorted[0]]
    for a, b in ivs_sorted[1:]:
        if b <= a + tol:
            continue
        la, lb = merged[-1]
        if a <= lb + tol:
            if b > lb:
                merged[-1] = (la, b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if b > a + tol]


def _xor_intervals(
    a: List[Tuple[float, float]],
    b: List[Tuple[float, float]],
    tol: float = 1e-6,
) -> List[Tuple[float, float]]:
    if not a and not b:
        return []
    raw_pts = sorted({p for iv in a for p in iv} | {p for iv in b for p in iv})
    pts: List[float] = []
    for p in raw_pts:
        if not pts or (p - pts[-1]) > tol:
            pts.append(p)
    out: List[Tuple[float, float]] = []
    ia = 0
    ib = 0
    na, nb = len(a), len(b)
    for k in range(len(pts) - 1):
        p0, p1 = pts[k], pts[k + 1]
        if (p1 - p0) <= tol:
            continue
        mid = 0.5 * (p0 + p1)
        while ia < na and a[ia][1] < mid - tol:
            ia += 1
        while ib < nb and b[ib][1] < mid - tol:
            ib += 1
        in_a = (ia < na and a[ia][0] - tol <= mid <= a[ia][1] + tol)
        in_b = (ib < nb and b[ib][0] - tol <= mid <= b[ib][1] + tol)
        if in_a != in_b:
            if out and abs(p0 - out[-1][1]) <= tol:
                out[-1] = (out[-1][0], p1)
            else:
                out.append((p0, p1))
    return out


def _extract_target_union_boundary(
    rects: List[Dict[str, Any]],
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]], float]:
    """Extract exact seam-free union boundary segments and exact union area of positive rects (pure stdlib)."""
    pos_rects = [r for r in rects if int(r.get("polarity", 1)) > 0]
    if not pos_rects:
        return [], [], 0.0

    bounds: List[Tuple[float, float, float, float]] = []
    raw_xs: List[float] = []
    raw_ys: List[float] = []
    for r in pos_rects:
        w = float(r["width"])
        h = float(r["height"])
        if w <= 1e-6 or h <= 1e-6:
            continue
        cx, cy = float(r["cx"]), float(r["cy"])
        x0, x1 = cx - w * 0.5, cx + w * 0.5
        y0, y1 = cy - h * 0.5, cy + h * 0.5
        bounds.append((x0, y0, x1, y1))
        raw_xs.extend((x0, x1))
        raw_ys.extend((y0, y1))
    if not bounds:
        return [], [], 0.0

    tol = 1e-6
    xs: List[float] = []
    for v in sorted(raw_xs):
        if not xs or (v - xs[-1]) > tol:
            xs.append(v)
    ys: List[float] = []
    for v in sorted(raw_ys):
        if not ys or (v - ys[-1]) > tol:
            ys.append(v)

    y_slabs: List[List[Tuple[float, float]]] = []
    union_area = 0.0
    for i in range(len(ys) - 1):
        dy = ys[i + 1] - ys[i]
        y_mid = 0.5 * (ys[i] + ys[i + 1])
        ivs = _merge_intervals([(x0, x1) for (x0, y0, x1, y1) in bounds if y0 <= y_mid <= y1], tol=tol)
        y_slabs.append(ivs)
        union_area += dy * sum(b - a for a, b in ivs)

    h_segs: List[Tuple[float, float, float]] = []
    n_ys = len(y_slabs)
    for k, yv in enumerate(ys):
        below = y_slabs[k - 1] if k > 0 else []
        above = y_slabs[k] if k < n_ys else []
        for xa, xb in _xor_intervals(below, above, tol=tol):
            h_segs.append((yv, xa, xb))

    x_slabs: List[List[Tuple[float, float]]] = []
    for i in range(len(xs) - 1):
        x_mid = 0.5 * (xs[i] + xs[i + 1])
        ivs = _merge_intervals([(y0, y1) for (x0, y0, x1, y1) in bounds if x0 <= x_mid <= x1], tol=tol)
        x_slabs.append(ivs)

    v_segs: List[Tuple[float, float, float]] = []
    n_xs = len(x_slabs)
    for k, xv in enumerate(xs):
        left = x_slabs[k - 1] if k > 0 else []
        right = x_slabs[k] if k < n_xs else []
        for ya, yb in _xor_intervals(left, right, tol=tol):
            v_segs.append((xv, ya, yb))

    return h_segs, v_segs, union_area


def _sample_target_boundary(rects: List[Dict[str, Any]], max_pts: int = 160) -> Tuple[List[Tuple[float, float]], float]:
    h_segs, v_segs, union_area = _extract_target_union_boundary(rects)
    if not h_segs and not v_segs:
        return [], 0.0

    tot_perim = sum(xb - xa for _, xa, xb in h_segs) + sum(yb - ya for _, ya, yb in v_segs)
    step = max(20.0, tot_perim / max(max_pts, 40))

    pts: List[Tuple[float, float]] = []
    for yv, xa, xb in h_segs:
        seg_len = xb - xa
        n_s = max(1, int(round(seg_len / step)))
        for k in range(n_s):
            t = (k + 0.5) / n_s
            pts.append((xa + t * seg_len, yv))
    for xv, ya, yb in v_segs:
        seg_len = yb - ya
        n_s = max(1, int(round(seg_len / step)))
        for k in range(n_s):
            t = (k + 0.5) / n_s
            pts.append((xv, ya + t * seg_len))

    if len(pts) > max_pts * 2:
        stride = max(1, len(pts) // (max_pts * 2))
        pts = pts[::stride]
    return pts, max(union_area, 1.0)


def _poly_area(poly: Sequence[Sequence[float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = float(poly[i][0]), float(poly[i][1])
        x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def _point_in_poly(px: float, py: float, poly: Sequence[Sequence[float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _pt_to_union_boundary_dist(
    px: float,
    py: float,
    h_segs: List[Tuple[float, float, float]],
    v_segs: List[Tuple[float, float, float]],
) -> float:
    best_d2 = 1e18
    for yv, xa, xb in h_segs:
        dy = py - yv
        dx = (xa - px) if px < xa else ((px - xb) if px > xb else 0.0)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
    for xv, ya, yb in v_segs:
        dx = px - xv
        dy = (ya - py) if py < ya else ((py - yb) if py > yb else 0.0)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
    return math.sqrt(best_d2)


def _rasterize_rects_stdlib(rects: List[Dict[str, Any]], window_nm: float, grid_n: int = 64) -> List[int]:
    """Fast pure-stdlib row-bitmask rasterization of target rects (returns list of grid_n integer row bitmasks)."""
    rows = [0] * grid_n
    half = window_nm * 0.5
    inv_w = grid_n / max(window_nm, 1.0)
    full_mask = (1 << grid_n) - 1
    for r in rects:
        cx, cy = float(r["cx"]), float(r["cy"])
        w, h = float(r["width"]), float(r["height"])
        pol = int(r.get("polarity", 1))
        c0 = max(0, min(grid_n, int((cx - 0.5 * w + half) * inv_w)))
        c1 = max(0, min(grid_n, int(math.ceil((cx + 0.5 * w + half) * inv_w))))
        r0 = max(0, min(grid_n, int((half - (cy + 0.5 * h)) * inv_w)))
        r1 = max(0, min(grid_n, int(math.ceil((half - (cy - 0.5 * h)) * inv_w))))
        if c1 <= c0 or r1 <= r0:
            continue
        span_bits = ((1 << (c1 - c0)) - 1) << c0
        if pol > 0:
            for rr in range(r0, r1):
                rows[rr] |= span_bits
        else:
            clear_mask = full_mask ^ span_bits
            for rr in range(r0, r1):
                rows[rr] &= clear_mask
    return rows


def _rasterize_contours_stdlib(
    contours: Sequence[Sequence[Sequence[float]]],
    window_nm: float,
    grid_n: int = 64,
) -> List[int]:
    """Fast pure-stdlib scanline XOR rasterizer of resist contours (returns grid_n integer row bitmasks)."""
    rows = [0] * grid_n
    if not contours:
        return rows
    half = window_nm * 0.5
    step = window_nm / float(grid_n)
    inv_step = float(grid_n) / max(window_nm, 1.0)

    # Pre-extract edges per polygon
    poly_edges: List[List[Tuple[float, float, float, float]]] = []
    for poly in contours:
        n = len(poly)
        if n < 3:
            continue
        edges = []
        pts = [(float(p[0]), float(p[1])) for p in poly]
        x1, y1 = pts[-1]
        for x2, y2 in pts:
            if y1 != y2:
                edges.append((x1, y1, x2, y2))
            x1, y1 = x2, y2
        if edges:
            poly_edges.append(edges)

    if not poly_edges:
        return rows

    for rr in range(grid_n):
        y = half - (rr + 0.5) * step
        row_mask = 0
        for edges in poly_edges:
            xs_hit: List[float] = []
            for x1, y1, x2, y2 in edges:
                if (y1 > y) != (y2 > y):
                    xs_hit.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
            if len(xs_hit) < 2:
                continue
            xs_hit.sort()
            for k in range(0, len(xs_hit) - 1, 2):
                c0 = max(0, min(grid_n, int((xs_hit[k] + half) * inv_step)))
                c1 = max(0, min(grid_n, int(math.ceil((xs_hit[k + 1] + half) * inv_step))))
                if c1 > c0:
                    row_mask ^= ((1 << (c1 - c0)) - 1) << c0
        rows[rr] = row_mask
    return rows


def _bitcount_rows(rows: List[int]) -> int:
    return sum(r.bit_count() for r in rows)


def _min_poly_pair_dist_nm(poly_a: Sequence[Sequence[float]], poly_b: Sequence[Sequence[float]]) -> float:
    """Fast Euclidean minimum vertex-to-segment distance between two closed polygons."""
    if not poly_a or not poly_b:
        return 1e9
    # Downsample very dense contours to <= 48 vertices for speed
    sa = poly_a[:: max(1, len(poly_a) // 48)]
    sb = poly_b[:: max(1, len(poly_b) // 48)]
    best_d2 = 1e18
    for pa in sa:
        ax, ay = float(pa[0]), float(pa[1])
        for pb in sb:
            dx = ax - float(pb[0])
            dy = ay - float(pb[1])
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
    return math.sqrt(best_d2)


def _downsample_contours(
    contours: Sequence[Sequence[Sequence[float]]],
    max_polys: int = 24,
    max_pts: int = 64,
) -> List[List[List[float]]]:
    """Compact downsampled contours safe to embed in state.json for UI preview without bloating disk."""
    out: List[List[List[float]]] = []
    for poly in list(contours or [])[:max_polys]:
        if len(poly) < 3:
            continue
        stride = max(1, len(poly) // max_pts)
        pts = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in poly[::stride]]
        if len(pts) >= 3:
            out.append(pts)
    return out


def _evaluate_contours_native_stdlib(
    layout: Dict[str, Any],
    contours_nom: Sequence[Sequence[Sequence[float]]],
    contours_min: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    contours_max: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    mrc_shots: int = 1,
) -> Dict[str, Any]:
    """Full native S-Litho contour metrology in pure stdlib (zero numpy/scipy required!).

    Computes real L2%, bidirectional EPE (mean/max/p95/violations/cd_bias), 3-corner PVBand%,
    LRC bridging/pinching topology counts, worst-corner inter-net wafer clearance (nm),
    spatial hotspots, and composite_score aligned with backend/metrics.py.
    """
    rects = _positive_rects(layout)
    window_nm = float(layout.get("window_nm") or 1600.0)
    epe_spec_nm = max(1.0, float(layout.get("epe_spec_nm") or 24.0))
    if not rects:
        return {
            "composite_score": 0.0, "l2_pct": 0.0, "epe_mean_nm": 0.0, "epe_max_nm": 0.0,
            "epe_p95_nm": 0.0, "epe_violations": 0, "pvband_pct": 0.0, "cd_bias_nm": 0.0,
            "bridging_count": 0, "pinching_count": 0, "sraf_print_count": 0, "pw_topology_errors": 0,
            "topology_ok": True, "min_wafer_clearance_nm": None, "mrc_shots": mrc_shots, "hotspots": [],
        }

    h_segs, v_segs, tgt_area = _extract_target_union_boundary(rects)
    groups, _, target_min_gap = _group_pos_dicts(rects)
    n_nets = len(set(groups)) if groups else 0

    c_nom = list(contours_nom or [])
    c_min = list(contours_min) if contours_min is not None else c_nom
    c_max = list(contours_max) if contours_max is not None else c_nom

    grid_n = 128
    t_rows = _rasterize_rects_stdlib(rects, window_nm, grid_n=grid_n)
    tgt_px = max(1, _bitcount_rows(t_rows))
    w_nom_rows = _rasterize_contours_stdlib(c_nom, window_nm, grid_n=grid_n)
    w_min_rows = _rasterize_contours_stdlib(c_min, window_nm, grid_n=grid_n)
    w_max_rows = _rasterize_contours_stdlib(c_max, window_nm, grid_n=grid_n)

    l2_px = sum((w_nom_rows[r] ^ t_rows[r]).bit_count() for r in range(grid_n))
    l2_pct = round(100.0 * l2_px / float(tgt_px), 3)

    pv_px = sum(((w_nom_rows[r] | w_min_rows[r] | w_max_rows[r]) ^ (w_nom_rows[r] & w_min_rows[r] & w_max_rows[r])).bit_count() for r in range(grid_n))
    pvband_pct = round(100.0 * pv_px / float(tgt_px), 3)

    # Check total washout (no valid printed contours)
    valid_polys: List[Tuple[Sequence[Sequence[float]], float]] = []
    contour_segs: List[Tuple[float, float, float, float, float]] = []
    printed_pts: List[Tuple[float, float]] = []
    for poly in c_nom:
        n = len(poly)
        if n < 3:
            continue
        area = _poly_area(poly)
        if area <= 1e-6:
            continue
        valid_polys.append((poly, area))
        pts_xy = [(float(pt[0]), float(pt[1])) for pt in poly]
        for i in range(n):
            x1, y1 = pts_xy[i]
            x2, y2 = pts_xy[(i + 1) % n]
            dx, dy = x2 - x1, y2 - y1
            l2 = dx * dx + dy * dy
            if l2 > 1e-9:
                contour_segs.append((x1, y1, dx, dy, 1.0 / l2))
        stride = 1 if n <= 96 else max(1, n // 96)
        for i in range(0, n, stride):
            printed_pts.append(pts_xy[i])

    mrc_pen = (max(0.0, float(mrc_shots - 12)) * 0.15) if mrc_shots <= 80 else (10.2 + 2.5 * math.log1p((float(mrc_shots) - 80.0) / 40.0))

    if not valid_polys or not contour_segs:
        wash_epe = round(0.25 * window_nm, 2)
        topo_pen = 80.0 * float(max(1, n_nets))
        comp = round(
            100.0 + 1.4 * (wash_epe / epe_spec_nm) * 25.0 + 0.35 * (wash_epe / epe_spec_nm) * 12.0
            + 0.04 * mrc_pen * 10.0 + topo_pen,
            3,
        )
        return {
            "composite_score": comp, "l2_pct": 100.0, "epe_mean_nm": wash_epe, "epe_max_nm": wash_epe,
            "epe_p95_nm": wash_epe, "epe_violations": max(1, len(rects) * 4), "pvband_pct": pvband_pct,
            "cd_bias_nm": -wash_epe, "bridging_count": 0, "pinching_count": max(1, n_nets),
            "sraf_print_count": 0, "pw_topology_errors": 0, "topology_ok": False,
            "min_wafer_clearance_nm": None, "mrc_shots": mrc_shots,
            "hotspots": [{"kind": "SUB_RAYLEIGH_WASHOUT", "severity": 1.0, "x_nm": 0.0, "y_nm": 0.0,
                          "error_nm": wash_epe, "recommendation": "Total wafer washout — check Rayleigh NA/λ or increase positive bias"}],
        }

    # Parity nesting to separate outer islands vs enclosed holes
    printed_area = 0.0
    poly_depths: List[int] = []
    for i, (poly_i, area_i) in enumerate(valid_polys):
        tx, ty = float(poly_i[0][0]), float(poly_i[0][1])
        depth = 0
        for j, (poly_j, area_j) in enumerate(valid_polys):
            if i != j and area_j > area_i and _point_in_poly(tx, ty, poly_j):
                depth += 1
        poly_depths.append(depth)
        printed_area += (-area_i if (depth % 2 == 1) else area_i)
    printed_area = max(0.0, printed_area)

    outer_polys: List[Tuple[int, Sequence[Sequence[float]], List[Sequence[Sequence[float]]]]] = []
    for i, (poly_i, area_i) in enumerate(valid_polys):
        if poly_depths[i] % 2 == 0:
            holes_i = [
                poly_j for j, (poly_j, area_j) in enumerate(valid_polys)
                if poly_depths[j] % 2 == 1 and area_j < area_i
                and _point_in_poly(float(poly_j[0][0]), float(poly_j[0][1]), poly_i)
            ]
            outer_polys.append((i, poly_i, holes_i))

    # Forward EPE (printed contour -> target union boundary)
    fwd_errs = [_pt_to_union_boundary_dist(px, py, h_segs, v_segs) for px, py in printed_pts]
    # Reverse EPE (target boundary samples -> exact printed contour segments) + signed bias
    tgt_pts, _ = _sample_target_boundary(rects, max_pts=120)
    rev_errs: List[float] = []
    signed_rev: List[float] = []
    for tx, ty in tgt_pts:
        best_d2 = 1e18
        for x1, y1, dx, dy, inv_l2 in contour_segs:
            t = ((tx - x1) * dx + (ty - y1) * dy) * inv_l2
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            rx = tx - (x1 + t * dx)
            ry = ty - (y1 + t * dy)
            d2 = rx * rx + ry * ry
            if d2 < best_d2:
                best_d2 = d2
        dist = math.sqrt(best_d2)
        rev_errs.append(dist)
        inside_wafer = any(
            _point_in_poly(tx, ty, pi) and not any(_point_in_poly(tx, ty, hp) for hp in hi)
            for _, pi, hi in outer_polys
        )
        signed_rev.append(dist if inside_wafer else -dist)

    fwd_mean = sum(fwd_errs) / max(len(fwd_errs), 1)
    rev_mean = sum(rev_errs) / max(len(rev_errs), 1)
    epe_mean_nm = round(0.45 * fwd_mean + 0.55 * rev_mean, 2)
    all_errs = sorted(rev_errs + fwd_errs)
    epe_max_nm = round(all_errs[-1] if all_errs else 0.0, 2)
    epe_p95_nm = round(all_errs[min(len(all_errs) - 1, int(0.95 * len(all_errs)))] if all_errs else 0.0, 2)
    epe_violations = int(sum(1 for e in rev_errs if e > epe_spec_nm))
    cd_bias_nm = round(sum(signed_rev) / max(len(signed_rev), 1), 2)

    # Topology check (Bridging Shorts, Pinching Opens, Inter-net Wafer Clearance)
    net_samples: Dict[int, List[Tuple[float, float]]] = {}
    for r, gid in zip(rects, groups):
        cx, cy = float(r["cx"]), float(r["cy"])
        w, h = float(r["width"]), float(r["height"])
        pts_r = [(cx, cy)]
        if w >= 20.0 and h >= 20.0:
            pts_r.extend([(cx - 0.25 * w, cy), (cx + 0.25 * w, cy), (cx, cy - 0.25 * h), (cx, cy + 0.25 * h)])
        net_samples.setdefault(gid, []).extend(pts_r)

    def _topo_for_contours(c_list: Sequence[Sequence[Sequence[float]]]) -> Tuple[int, int, Optional[float]]:
        v_p = [(p, _poly_area(p)) for p in c_list if len(p) >= 3 and _poly_area(p) > 1e-6]
        if not v_p:
            return 0, max(1, len(net_samples)), None
        depths = []
        for i, (pi, ai) in enumerate(v_p):
            tx, ty = float(pi[0][0]), float(pi[0][1])
            d = sum(1 for j, (pj, aj) in enumerate(v_p) if i != j and aj > ai and _point_in_poly(tx, ty, pj))
            depths.append(d)
        outers = [
            (i, pi, [pj for j, (pj, aj) in enumerate(v_p) if depths[j] % 2 == 1 and aj < ai and _point_in_poly(float(pj[0][0]), float(pj[0][1]), pi)])
            for i, (pi, ai) in enumerate(v_p) if depths[i] % 2 == 0
        ]
        p_nets: Dict[int, set] = {}
        n_polys: Dict[int, List[Sequence[Sequence[float]]]] = {gid: [] for gid in net_samples}
        for p_idx, poly_i, holes_i in outers:
            hits = set()
            for gid, spts in net_samples.items():
                for sx, sy in spts:
                    if _point_in_poly(sx, sy, poly_i) and not any(_point_in_poly(sx, sy, hp) for hp in holes_i):
                        hits.add(gid)
                        n_polys[gid].append(poly_i)
                        break
            p_nets[p_idx] = hits
        br = sum(max(0, len(gs) - 1) for gs in p_nets.values())
        op = sum(1 if len(ps) == 0 else max(0, len(ps) - 1) for ps in n_polys.values())
        min_clr: Optional[float] = None
        if len(net_samples) >= 2:
            if br > 0:
                min_clr = 0.0
            else:
                gids = sorted(net_samples.keys())
                best_c = 1e9
                for a_i in range(len(gids)):
                    for b_i in range(a_i + 1, len(gids)):
                        for pa in n_polys[gids[a_i]]:
                            for pb in n_polys[gids[b_i]]:
                                d_ab = _min_poly_pair_dist_nm(pa, pb)
                                if d_ab < best_c:
                                    best_c = d_ab
                if best_c < 1e8:
                    min_clr = round(best_c, 2)
        return br, op, min_clr

    bridging_count, pinching_count, clr_nom = _topo_for_contours(c_nom)
    pw_b_max, _, clr_max = _topo_for_contours(c_max) if c_max is not c_nom else (bridging_count, pinching_count, clr_nom)
    _, pw_p_min, clr_min = _topo_for_contours(c_min) if c_min is not c_nom else (bridging_count, pinching_count, clr_nom)
    pw_topo_errs = max(0, pw_b_max - bridging_count) + max(0, pw_p_min - pinching_count)
    topology_ok = (bridging_count == 0) and (pinching_count == 0)

    clr_vals = [c for c in (clr_nom, clr_min, clr_max) if c is not None]
    min_wafer_clearance_nm = round(min(clr_vals), 2) if clr_vals else None

    near_bridge_pen = 0.0
    hotspots: List[Dict[str, Any]] = []
    if bridging_count > 0:
        hotspots.append({"kind": "BRIDGING_SHORT", "severity": 1.0, "x_nm": 0.0, "y_nm": 0.0,
                         "error_nm": round(epe_max_nm, 1), "recommendation": "Reduce edge bias/serifs near inter-wire gap"})
    if pinching_count > 0:
        hotspots.append({"kind": "PINCHING_OPEN", "severity": 1.0, "x_nm": 0.0, "y_nm": 0.0,
                         "error_nm": round(epe_max_nm, 1), "recommendation": "Increase positive edge bias or hammerhead"})
    if min_wafer_clearance_nm is not None and bridging_count == 0 and target_min_gap < 1e8:
        clear_spec = min(25.0, 0.55 * target_min_gap)
        if 0.0 < min_wafer_clearance_nm < clear_spec:
            near_bridge_pen = 25.0 * (((clear_spec - min_wafer_clearance_nm) / max(clear_spec, 1.0)) ** 2)
            hotspots.append({
                "kind": "NEAR_BRIDGE_MARGIN",
                "severity": round(min(0.95, (clear_spec - min_wafer_clearance_nm) / max(clear_spec, 1.0)), 2),
                "x_nm": 0.0, "y_nm": 0.0, "error_nm": min_wafer_clearance_nm,
                "recommendation": f"Inter-net wafer clearance ({min_wafer_clearance_nm:.1f} nm) below {clear_spec:.1f} nm guard",
            })
    if abs(cd_bias_nm) > epe_spec_nm * 0.35:
        hotspots.append({"kind": "CD_BIAS", "severity": round(min(0.9, abs(cd_bias_nm) / (epe_spec_nm * 2.0)), 2),
                         "x_nm": 0.0, "y_nm": 0.0, "error_nm": abs(cd_bias_nm),
                         "recommendation": "Adjust global mask edge bias"})
    if epe_max_nm > epe_spec_nm * 0.75:
        hotspots.append({"kind": "CORNER_ROUNDING", "severity": round(min(0.85, epe_max_nm / (epe_spec_nm * 2.5)), 2),
                         "x_nm": 0.0, "y_nm": 0.0, "error_nm": epe_max_nm,
                         "recommendation": "Tune outer serifs / hammerheads"})
    if pvband_pct > 18.0:
        hotspots.append({"kind": "HIGH_PVBAND", "severity": round(min(0.8, pvband_pct / 40.0), 2),
                         "x_nm": 0.0, "y_nm": 0.0, "error_nm": pvband_pct,
                         "recommendation": "Enable/tune SRAFs or off-axis illumination"})

    topo_pen = 80.0 * float(bridging_count + pinching_count) + 18.0 * float(pw_topo_errs)
    area_ratio = printed_area / max(tgt_area, 1.0)
    area_pen = 0.0
    if area_ratio < 0.75 or area_ratio > 1.35:
        area_pen = 60.0 * abs(1.0 - area_ratio)

    composite_score = round(
        l2_pct
        + 1.4 * (epe_mean_nm / epe_spec_nm) * 25.0
        + 0.35 * (epe_max_nm / epe_spec_nm) * 12.0
        + 0.75 * pvband_pct
        + 0.04 * mrc_pen * 10.0
        + topo_pen
        + near_bridge_pen
        + area_pen,
        3,
    )
    return {
        "composite_score": composite_score,
        "l2_pct": l2_pct,
        "epe_mean_nm": epe_mean_nm,
        "epe_max_nm": epe_max_nm,
        "epe_p95_nm": epe_p95_nm,
        "epe_violations": epe_violations,
        "pvband_pct": pvband_pct,
        "cd_bias_nm": cd_bias_nm,
        "bridging_count": bridging_count,
        "pinching_count": pinching_count,
        "sraf_print_count": 0,
        "pw_topology_errors": pw_topo_errs,
        "topology_ok": topology_ok,
        "min_wafer_clearance_nm": min_wafer_clearance_nm,
        "mrc_shots": mrc_shots,
        "hotspots": hotspots[:4],
    }


def _score_contours_symmetric(layout: Dict[str, Any], contours: List[List[List[float]]]) -> float:
    """Backward-compatible symmetric bidirectional contour score helper."""
    res = _evaluate_contours_native_stdlib(layout, contours, contours, contours, mrc_shots=len(layout.get("rects", [])))
    return float(res["composite_score"])


_score_contours_approx = _score_contours_symmetric


# -------------------- Subprocess S-Litho Worker Invocation --------------------

def _run_slitho_batch(
    layout: Dict[str, Any],
    optics: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    omp_threads: int = 8,
    slitho_python: Optional[str] = None,
    worker_path: Optional[str] = None,
) -> Dict[str, Any]:
    sl_py = slitho_python or SLITHO_PY
    w_py = worker_path or WORKER_PATH
    payload = {
        "template_slo": optics.get("template_slo") or "",
        "omp_threads": max(1, min(int(omp_threads), 8)),
        "optics": optics,
        "candidates": candidates,
    }
    proc = subprocess.Popen(
        [sl_py, w_py],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(input=json.dumps(payload), timeout=300)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
        raise RuntimeError("slitho_worker timed out after 300s (cleanly terminated to protect floating licenses)")
    out = out or ""
    if BEGIN_TAG not in out or END_TAG not in out:
        raise RuntimeError(f"slitho_worker failed (rc={proc.returncode}): {(err or out)[-240:]}")
    raw = out.split(BEGIN_TAG, 1)[1].split(END_TAG, 1)[0].strip()
    resp = json.loads(raw)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "S-Litho error"))
    return resp


# -------------------- Runtime Detection (Mode A Full Parity vs Mode B Pure Stdlib) --------------------

def _find_core_dir(spec: Optional[Dict[str, Any]] = None) -> Optional[Path]:
    cands: List[str] = []
    if spec and spec.get("core_dir"):
        cands.append(str(spec["core_dir"]))
    env_core = os.environ.get("AUTOLITHO_CORE_DIR", "").strip()
    if env_core:
        cands.append(env_core)
    cands.append(os.path.expanduser("~/autolitho/core"))
    for c in cands:
        p = Path(c).expanduser()
        if (p / "backend" / "optimizers" / "solvers.py").is_file():
            return p.resolve()
    return None


def _has_numpy_scipy_in_process() -> bool:
    try:
        __import__("numpy")
        __import__("scipy")
        return True
    except Exception:
        return False


def _maybe_reexec_parity_python(spec_arg: Optional[str] = None) -> None:
    """If launched under slitho_python3 without numpy/scipy, seamlessly execv into ~/autolitho/venv or /usr/bin/python3 (same PID!)."""
    if os.environ.get("AUTOLITHO_DAEMON_REEXEC") == "1":
        return
    if os.environ.get("AUTOLITHO_FORCE_STDLIB") == "1":
        return
    if _has_numpy_scipy_in_process():
        return

    spec: Optional[Dict[str, Any]] = None
    if spec_arg and os.path.isfile(spec_arg):
        try:
            spec = json.loads(Path(spec_arg).read_text(encoding="utf-8"))
        except Exception:
            spec = None
    if spec and spec.get("force_stdlib_fallback"):
        return
    if _find_core_dir(spec) is None:
        return

    cand_pys = [
        os.path.expanduser("~/autolitho/venv/bin/python"),
        "/usr/bin/python3",
        shutil.which("python3") or "",
    ]
    for py in cand_pys:
        if not py or os.path.abspath(py) == os.path.abspath(sys.executable):
            continue
        if not (os.path.isfile(py) and os.access(py, os.X_OK)):
            continue
        try:
            chk = subprocess.run(
                [py, "-c", "import numpy, scipy; print('OK')"],
                capture_output=True, text=True, timeout=4,
            )
            if chk.returncode == 0 and "OK" in (chk.stdout or ""):
                os.environ["AUTOLITHO_DAEMON_REEXEC"] = "1"
                os.environ["AUTOLITHO_SLITHO_PY"] = SLITHO_PY
                os.execv(py, [py, *sys.argv])
        except Exception:
            continue


def _detect_runtime_mode(spec: Dict[str, Any]) -> Tuple[str, Optional[Path]]:
    """Return ('full_parity', core_dir) if Mode A is available, else ('stdlib_fallback', None)."""
    if bool(spec.get("force_stdlib_fallback", False)) or os.environ.get("AUTOLITHO_FORCE_STDLIB") == "1":
        return "stdlib_fallback", None
    core_dir = _find_core_dir(spec)
    if core_dir is not None and _has_numpy_scipy_in_process():
        return "full_parity", core_dir
    return "stdlib_fallback", None


# -------------------- Mode A — Full Desktop Parity Execution Engine --------------------

def _run_item_mode_a(
    core_dir: Path,
    bdir: Path,
    lay: Dict[str, Any],
    mask_optics: Dict[str, Any],
    solver: str,
    iterations: int,
    pack_size: int,
    evaluate_corners: bool,
    omp_threads: int,
    yield_pause_sec: float,
    gds_out: str,
    stop_flag: Path,
    deadline_ts: float,
    checkpoint_cb: Callable[[Dict[str, Any]], None],
) -> Dict[str, Any]:
    """Execute exact synced desktop backend.* solver against real Synopsys S-Litho via SubprocessSLithoEngine."""
    core_str = str(core_dir)
    if core_str not in sys.path:
        sys.path.insert(0, core_str)

    import numpy as np
    from backend.agent.self_improving_agent import PlaybookStore, SelfImprovingLithoAgent
    from backend.engines.local_physics import LocalOpticalEngine, SimOutput
    from backend.engines.slitho_ssh import SLithoSSHEngine, _build_slitho_optics, _rasterize_contours, _resample_aerial
    from backend.layouts.library import LayoutSpec, RectFeature, rasterize_rects
    from backend.metrics import evaluate_lithography, safe_pct_reduction
    from backend.optimizers.solvers import run_adaptive_opc, run_gradient_ilt, run_gwo_opc, run_smo_gwo

    rects_objs = [
        RectFeature(
            name=str(r.get("name", f"r{ri}")),
            cx=float(r["cx"]), cy=float(r["cy"]),
            width=float(r["width"]), height=float(r["height"]),
            polarity=int(r.get("polarity", 1)), role=str(r.get("role", "main")),
        )
        for ri, r in enumerate(lay.get("rects", []))
    ]
    win_nm = float(mask_optics.get("window_nm") or lay.get("window_nm") or 1600.0)
    epe_spec = float(lay.get("epe_spec_nm") or max(12.0, min(60.0, win_nm * 0.015)))
    lay_spec = LayoutSpec(
        id=str(lay.get("id", "mask")),
        name=str(lay.get("name", lay.get("id", "mask"))),
        category=str(lay.get("category", "Server Batch")),
        description=str(lay.get("description", "")),
        window_nm=win_nm,
        wavelength_nm=float(mask_optics.get("wavelength_nm") or lay.get("wavelength_nm") or 193.0),
        na=float(mask_optics.get("na") or lay.get("na") or 1.35),
        dose_nominal=float(mask_optics.get("dose_nominal") or lay.get("dose_nominal") or 45.0),
        defocus_delta_nm=float(mask_optics.get("defocus_delta_nm") or lay.get("defocus_delta_nm") or 80.0),
        dose_delta_pct=float(mask_optics.get("dose_delta_pct") or lay.get("dose_delta_pct") or 8.0),
        epe_spec_nm=epe_spec,
        source_type=str(mask_optics.get("source_type") or lay.get("source_type") or "quasar"),
        sigma_outer=float(mask_optics.get("sigma_outer") or lay.get("sigma_outer") or 0.88),
        sigma_inner=float(mask_optics.get("sigma_inner") or lay.get("sigma_inner") or 0.55),
        pole_angle_deg=float(mask_optics.get("pole_angle_deg") or lay.get("pole_angle_deg") or 40.0),
        source_rotation_deg=float(mask_optics.get("source_rotation_deg") or lay.get("source_rotation_deg") or 0.0),
        polarization=str(mask_optics.get("polarization") or lay.get("polarization") or "azimuthal"),
        immersion_index=float(mask_optics.get("immersion_index") or lay.get("immersion_index") or 1.44),
        rects=rects_objs,
        outer_corners=[tuple(c) for c in (lay.get("outer_corners") or [])],
        inner_corners=[tuple(c) for c in (lay.get("inner_corners") or [])],
        line_ends=[tuple(le) for le in (lay.get("line_ends") or [])],
        sraf_slots=[tuple(s) for s in (lay.get("sraf_slots") or [])],
    )

    cancel_evt = threading.Event()
    res_xy_nm = float(mask_optics.get("resolution_xy_nm") or round(max(12.0, min(40.0, win_nm / 80.0)), 1))
    tpl_slo = str(mask_optics.get("template_slo") or "")

    class SubprocessSLithoEngine(SLithoSSHEngine):
        name = "Synopsys S-Litho Y-2026.06 (Server Parity)"

        def __init__(self, eval_corners_default: bool = True, grid_size: int = 128):
            super().__init__(ssh_manager=None, grid_size=grid_size)
            self.default_evaluate_corners = eval_corners_default
            self.batch_calls = 0

        def evaluate_batch(
            self,
            layout: LayoutSpec,
            candidates_rects: List[List[RectFeature]],
            weights: Optional[Dict[str, float]] = None,
            evaluate_corners: bool = True,
            timeout_sec: int = 300,
            template_slo: Optional[str] = None,
            save_slo_path: Optional[str] = None,
            candidates_optics: Optional[List[Optional[Dict[str, Any]]]] = None,
            export_gds_paths: Optional[List[Optional[str]]] = None,
            force_corners: bool = False,
        ) -> List[SimOutput]:
            if stop_flag.exists() or time.time() >= deadline_ts:
                cancel_evt.set()
            if self.batch_calls > 0 and yield_pause_sec > 0.0 and not force_corners:
                time.sleep(yield_pause_sec)

            eff_corners = True if force_corners else (bool(evaluate_corners) and self.default_evaluate_corners)
            base_opt = _build_slitho_optics(layout, resolution_xy_nm=res_xy_nm)
            base_opt["template_slo"] = template_slo or tpl_slo

            cand_payload: List[Dict[str, Any]] = []
            for idx, rects in enumerate(candidates_rects):
                c_ent: Dict[str, Any] = {
                    "id": f"w{self.batch_calls}_c{idx}",
                    "rects": [r.to_dict() for r in rects],
                    "evaluate_corners": eff_corners,
                }
                if candidates_optics is not None and idx < len(candidates_optics) and candidates_optics[idx]:
                    c_ent["optics"] = dict(candidates_optics[idx])
                if export_gds_paths is not None and idx < len(export_gds_paths) and export_gds_paths[idx]:
                    c_ent["export_gds_path"] = str(export_gds_paths[idx])
                cand_payload.append(c_ent)

            resp = _run_slitho_batch(lay, base_opt, cand_payload, omp_threads=omp_threads)
            self.batch_calls += 1

            target = rasterize_rects(layout.rects, layout.window_nm, self.grid_size)
            engine_label = f"Synopsys S-Litho Y-2026.06 ({resp.get('host', socket.gethostname())})"
            outputs: List[SimOutput] = []
            for idx, res in enumerate(resp.get("results", [])):
                rects = candidates_rects[idx]
                mask = rasterize_rects(rects, layout.window_nm, self.grid_size)
                c_nom = res.get("contours_nom_nm") or []
                c_min = res.get("contours_min_nm") or c_nom
                c_max = res.get("contours_max_nm") or c_nom
                raw_aer = res.get("aerial_nom")
                aerial_nom = _resample_aerial(raw_aer, self.grid_size) if (isinstance(raw_aer, dict) and raw_aer.get("grid")) else None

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

    sl_engine = SubprocessSLithoEngine(eval_corners_default=evaluate_corners, grid_size=128)
    signoff_engine = SubprocessSLithoEngine(eval_corners_default=True, grid_size=128)

    last_ckpt = [time.time()]
    best_seen_score = [float("inf")]

    def _on_progress(step_obj: Any, sim_obj: Optional[Any] = None) -> None:
        if stop_flag.exists() or time.time() >= deadline_ts:
            cancel_evt.set()
        sc_val = float(step_obj.metrics.get("composite_score", float("inf")))
        if sc_val < best_seen_score[0]:
            best_seen_score[0] = sc_val
        now = time.time()
        if (now - last_ckpt[0]) >= 8.0 or step_obj.step <= 1:
            last_ckpt[0] = now
            checkpoint_cb({
                "opt_score": round(best_seen_score[0], 3) if math.isfinite(best_seen_score[0]) else "",
                "opt_epe_score": round(best_seen_score[0], 3) if math.isfinite(best_seen_score[0]) else "",
                "best_recipe": step_obj.recipe,
            })

    if solver == "agentic_opc":
        pb = PlaybookStore(bdir / "server_playbook.json")
        agent = SelfImprovingLithoAgent(pb)
        opt_res = agent.run_agentic_loop(
            lay_spec, sl_engine, iterations=iterations, use_playbook=False, use_llm=False,
            on_progress=_on_progress, cancel_event=cancel_evt,
        )
    elif solver == "adaptive_opc":
        opt_res = run_adaptive_opc(
            lay_spec, sl_engine, iterations=iterations,
            on_progress=_on_progress, cancel_event=cancel_evt,
        )
    elif solver == "smo_gwo":
        opt_res = run_smo_gwo(
            lay_spec, sl_engine, pack_size=pack_size, iterations=iterations,
            on_progress=_on_progress, cancel_event=cancel_evt,
        )
    elif solver == "gradient_ilt":
        ilt_steps = max(20, min(iterations * 10, 120))
        opt_res = run_gradient_ilt(
            lay_spec, LocalOpticalEngine(grid_size=128), signoff_engine=signoff_engine,
            steps=ilt_steps, on_progress=_on_progress, cancel_event=cancel_evt,
        )
    else:
        opt_res = run_gwo_opc(
            lay_spec, sl_engine, pack_size=pack_size, iterations=iterations,
            on_progress=_on_progress, cancel_event=cancel_evt,
        )

    # Apply winning SMO optics (if any) for final 3-corner S-Litho signoff & GDS export
    final_lay = lay_spec
    final_optics_used = dict(mask_optics)
    smo_src = opt_res.best_recipe.get("smo_source") if isinstance(opt_res.best_recipe, dict) else None
    if isinstance(smo_src, dict):
        import copy
        final_lay = copy.deepcopy(lay_spec)
        final_lay.source_type = str(smo_src.get("source_type", final_lay.source_type))
        final_lay.sigma_outer = float(smo_src.get("sigma_outer", final_lay.sigma_outer))
        final_lay.sigma_inner = float(smo_src.get("sigma_inner", final_lay.sigma_inner))
        final_lay.pole_angle_deg = float(smo_src.get("pole_angle_deg", final_lay.pole_angle_deg))
        final_optics_used.update(smo_src)

    final_rects = opt_res.best.mask_rects or lay_spec.rects
    total_evals = int(opt_res.total_evals)

    # Mandatory final 3-corner S-Litho signoff + GDS export (guarantees real 3-corner PVBand even in fast nominal mode!)
    if not evaluate_corners and solver != "gradient_ilt":
        if isinstance(smo_src, dict):
            base_signoff = signoff_engine.evaluate_batch(lay_spec, [lay_spec.rects], force_corners=True)[0]
            opt_signoff = signoff_engine.evaluate_batch(final_lay, [final_rects], force_corners=True, export_gds_paths=[gds_out])[0]
        else:
            base_signoff, opt_signoff = signoff_engine.evaluate_batch(
                final_lay, [lay_spec.rects, final_rects], force_corners=True, export_gds_paths=[None, gds_out]
            )
        total_evals += 2
    else:
        base_signoff = opt_res.baseline
        opt_signoff = signoff_engine.evaluate_batch(final_lay, [final_rects], force_corners=True, export_gds_paths=[gds_out])[0]
        total_evals += 1

    # Monotonic signoff safety: never return a mask that scores worse than baseline at 3-corner signoff!
    best_recipe_out = dict(opt_res.best_recipe) if isinstance(opt_res.best_recipe, dict) else {}
    if opt_signoff.metrics.composite_score > base_signoff.metrics.composite_score + 1e-6:
        opt_signoff = base_signoff
        final_rects = lay_spec.rects
        if solver != "gradient_ilt":
            best_recipe_out = {k: 0.0 for k in OPC_PARAM_NAMES}

    bm = base_signoff.metrics
    om = opt_signoff.metrics
    imp_pct = safe_pct_reduction(bm.composite_score, om.composite_score)
    epe_red = safe_pct_reduction(bm.epe_mean_nm, om.epe_mean_nm)
    pvb_red = safe_pct_reduction(bm.pvband_pct, om.pvband_pct)
    base_clr = getattr(bm, "min_wafer_clearance_nm", None)
    opt_clr = getattr(om, "min_wafer_clearance_nm", None)

    return {
        "status": "done",
        "runtime_mode": "full_parity",
        "metrics_source": "native_slitho",
        "base_score": round(float(bm.composite_score), 3),
        "opt_score": round(float(om.composite_score), 3),
        "improvement_pct": imp_pct,
        "base_epe_score": round(float(bm.composite_score), 3),
        "opt_epe_score": round(float(om.composite_score), 3),
        "gain_pct": imp_pct,
        "base_epe_nm": round(float(bm.epe_mean_nm), 2),
        "opt_epe_nm": round(float(om.epe_mean_nm), 2),
        "epe_reduction_pct": epe_red,
        "base_epe_max_nm": round(float(bm.epe_max_nm), 2),
        "opt_epe_max_nm": round(float(om.epe_max_nm), 2),
        "base_l2_pct": round(float(bm.l2_pct), 3),
        "opt_l2_pct": round(float(om.l2_pct), 3),
        "base_pvb_pct": round(float(bm.pvband_pct), 3),
        "opt_pvb_pct": round(float(om.pvband_pct), 3),
        "pvband_reduction_pct": pvb_red,
        "base_violations": int(bm.epe_violations),
        "opt_violations": int(om.epe_violations),
        "bridging_count": int(om.bridging_count),
        "pinching_count": int(om.pinching_count),
        "sraf_print_count": int(om.sraf_print_count),
        "pw_topology_errors": int(om.pw_topology_errors),
        "topology_ok": bool(om.topology_ok),
        "base_min_wafer_clearance_nm": round(float(base_clr), 2) if base_clr is not None else None,
        "min_wafer_clearance_nm": round(float(opt_clr), 2) if opt_clr is not None else None,
        "mrc_shots": len(final_rects),
        "hotspots_after": [h.to_dict() for h in om.hotspots[:4]],
        "contours_nom_nm": _downsample_contours(opt_signoff.contours_nom_nm or []),
        "best_recipe": best_recipe_out,
        "optics_used": final_optics_used,
        "total_evals": total_evals,
        "early_stopped": bool(cancel_evt.is_set() or (len(opt_res.history) < iterations and solver != "gradient_ilt")),
        "gds_path": gds_out,
        "error": "",
    }


# -------------------- Mode B — Upgraded Pure-Stdlib Fallback (Zero External Deps) --------------------

def _active_opc_mask_stdlib(layout: Dict[str, Any]) -> List[float]:
    m = [1.0] * len(OPC_PARAM_NAMES)
    if not layout.get("outer_corners"):
        m[OPC_PARAM_NAMES.index("serif_size_nm")] = 0.0
        m[OPC_PARAM_NAMES.index("serif_offset_nm")] = 0.0
    if not layout.get("line_ends"):
        m[OPC_PARAM_NAMES.index("hammerhead_ext_nm")] = 0.0
        m[OPC_PARAM_NAMES.index("hammerhead_flare_nm")] = 0.0
    if not layout.get("inner_corners"):
        m[OPC_PARAM_NAMES.index("mousebite_size_nm")] = 0.0
        m[OPC_PARAM_NAMES.index("mousebite_offset_nm")] = 0.0
    if not layout.get("sraf_slots"):
        m[OPC_PARAM_NAMES.index("sraf_width_nm")] = 0.0
        m[OPC_PARAM_NAMES.index("sraf_shift_nm")] = 0.0
    return m


def _vec_to_recipe(vec: Sequence[float], active_mask: Sequence[float]) -> Dict[str, float]:
    raw = {}
    for i, name in enumerate(OPC_PARAM_NAMES):
        lo, hi = OPC_PARAM_BOUNDS[name]
        raw[name] = _clamp(float(vec[i]) * float(active_mask[i]), lo, hi)
    return _sanitize_recipe_dict(raw)


def _recipe_to_vec(rec: Dict[str, Any]) -> List[float]:
    return [float(rec.get(k, 0.0) or 0.0) for k in OPC_PARAM_NAMES]


def _scaled_bounds_stdlib(layout: Dict[str, Any]) -> Tuple[List[float], List[float], float]:
    pos = _positive_rects(layout)
    min_cd = min((min(float(r["width"]), float(r["height"])) for r in pos), default=400.0)
    sc = max(0.22, min(1.0, min_cd / 400.0))
    lo = [OPC_PARAM_BOUNDS[k][0] * sc for k in OPC_PARAM_NAMES]
    hi = [OPC_PARAM_BOUNDS[k][1] * sc for k in OPC_PARAM_NAMES]
    return lo, hi, sc


def _smart_wave0_recipes(sc: float, pack_size: int, lo: List[float], hi: List[float], active_mask: List[float], rng: random.Random) -> List[List[float]]:
    """CD-scaled multi-regime Wave-0 probes (baseline + gentle OPC + zero-bias assist + bias-only + anti-bridge + pullback)."""
    zero_v = [0.0] * len(OPC_PARAM_NAMES)
    probes = [
        zero_v,
        _recipe_to_vec({
            "edge_bias_nm": 10.0 * sc, "serif_size_nm": 115.0 * sc, "serif_offset_nm": 14.0 * sc,
            "hammerhead_ext_nm": 45.0 * sc, "hammerhead_flare_nm": 20.0 * sc,
            "mousebite_size_nm": 75.0 * sc, "mousebite_offset_nm": 8.0 * sc,
            "sraf_width_nm": 0.0, "sraf_shift_nm": 0.0,
        }),
        _recipe_to_vec({
            "edge_bias_nm": 0.0, "serif_size_nm": 95.0 * sc, "serif_offset_nm": 10.0 * sc,
            "hammerhead_ext_nm": 40.0 * sc, "hammerhead_flare_nm": 18.0 * sc,
            "mousebite_size_nm": 70.0 * sc, "mousebite_offset_nm": 4.0 * sc,
            "sraf_width_nm": 0.0, "sraf_shift_nm": 0.0,
        }),
        _recipe_to_vec({
            "edge_bias_nm": 14.0 * sc, "serif_size_nm": 0.0, "serif_offset_nm": 0.0,
            "hammerhead_ext_nm": 35.0 * sc, "hammerhead_flare_nm": 15.0 * sc,
            "mousebite_size_nm": 0.0, "mousebite_offset_nm": 0.0,
            "sraf_width_nm": 0.0, "sraf_shift_nm": 0.0,
        }),
        _recipe_to_vec({
            "edge_bias_nm": -12.0 * sc, "serif_size_nm": 75.0 * sc, "serif_offset_nm": 8.0 * sc,
            "hammerhead_ext_nm": 30.0 * sc, "hammerhead_flare_nm": 12.0 * sc,
            "mousebite_size_nm": 90.0 * sc, "mousebite_offset_nm": 10.0 * sc,
            "sraf_width_nm": 0.0, "sraf_shift_nm": 0.0,
        }),
        _recipe_to_vec({
            "edge_bias_nm": 18.0 * sc, "serif_size_nm": 145.0 * sc, "serif_offset_nm": 26.0 * sc,
            "hammerhead_ext_nm": 70.0 * sc, "hammerhead_flare_nm": 32.0 * sc,
            "mousebite_size_nm": 105.0 * sc, "mousebite_offset_nm": 14.0 * sc,
            "sraf_width_nm": 65.0 * sc, "sraf_shift_nm": 0.0,
        }),
    ]
    wolves: List[List[float]] = []
    for i in range(pack_size):
        if i < len(probes):
            w = [_clamp(probes[i][d], lo[d], hi[d]) * active_mask[d] for d in range(len(OPC_PARAM_NAMES))]
        else:
            w = [(lo[d] + rng.uniform(0.05, 0.75) * (hi[d] - lo[d])) * active_mask[d] for d in range(len(OPC_PARAM_NAMES))]
        wolves.append(w)
    return wolves


def _run_item_mode_b(
    lay: Dict[str, Any],
    mask_optics: Dict[str, Any],
    solver: str,
    iterations: int,
    pack_size: int,
    evaluate_corners: bool,
    omp_threads: int,
    early_stop_patience: int,
    yield_pause_sec: float,
    gds_out: str,
    stop_flag: Path,
    deadline_ts: float,
    rng: random.Random,
    checkpoint_cb: Callable[[Dict[str, Any]], None],
) -> Dict[str, Any]:
    """Upgraded Pure-Stdlib Fallback (True 9-Knob GWO, 13D Joint SMO, and Hotspot-Guided Agentic/Adaptive OPC)."""
    if solver == "gradient_ilt":
        return {
            "status": "skipped",
            "runtime_mode": "stdlib_fallback",
            "metrics_source": "native_slitho_contour",
            "total_evals": 0,
            "error": "Requires numpy on Linux server; run Sync & Auto-Setup",
        }

    lo, hi, sc = _scaled_bounds_stdlib(lay)
    active_mask = _active_opc_mask_stdlib(lay)
    m_dim = len(OPC_PARAM_NAMES)

    # CRITICAL FIX: NEVER initialize best_score to 999.0! Always float("inf") anchored on baseline!
    base_metrics: Optional[Dict[str, Any]] = None
    best_metrics: Optional[Dict[str, Any]] = None
    best_score = float("inf")
    best_rec: Dict[str, Any] = {k: 0.0 for k in OPC_PARAM_NAMES}
    best_optics = dict(mask_optics)
    best_contours: List[List[List[float]]] = []
    evals_done = 0
    early_stopped = False
    stale_waves = 0
    stopped_early = False

    def _eval_candidates(
        wave_id: str,
        rec_list: List[Dict[str, Any]],
        opt_overrides: Optional[List[Optional[Dict[str, Any]]]] = None,
        eval_corners_flag: bool = True,
        export_gds_paths: Optional[List[Optional[str]]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[List[List[List[float]]]], List[int]]:
        cand_payload: List[Dict[str, Any]] = []
        shot_counts: List[int] = []
        for ci, rc in enumerate(rec_list):
            eff_opt = dict(mask_optics)
            if opt_overrides and ci < len(opt_overrides) and opt_overrides[ci]:
                eff_opt.update(opt_overrides[ci])
            rects = _apply_opc_recipe_stdlib(lay, rc, eff_opt)
            shot_counts.append(len(rects))
            c_ent: Dict[str, Any] = {
                "id": f"{wave_id}_c{ci}",
                "rects": rects,
                "evaluate_corners": eval_corners_flag,
            }
            if opt_overrides and ci < len(opt_overrides) and opt_overrides[ci]:
                c_ent["optics"] = dict(opt_overrides[ci])
            if export_gds_paths and ci < len(export_gds_paths) and export_gds_paths[ci]:
                c_ent["export_gds_path"] = str(export_gds_paths[ci])
            cand_payload.append(c_ent)

        resp = _run_slitho_batch(lay, mask_optics, cand_payload, omp_threads=omp_threads)
        results = resp.get("results", [])
        metrics_out: List[Dict[str, Any]] = []
        contours_out: List[List[List[List[float]]]] = []
        for ci, res in enumerate(results):
            cn = res.get("contours_nom_nm") or []
            cmin = res.get("contours_min_nm") if eval_corners_flag else cn
            cmax = res.get("contours_max_nm") if eval_corners_flag else cn
            m = _evaluate_contours_native_stdlib(lay, cn, cmin, cmax, mrc_shots=shot_counts[ci])
            metrics_out.append(m)
            contours_out.append(cn)
        return metrics_out, contours_out, shot_counts

    if solver == "gwo_opc":
        # True 9-Knob Mirjalili Grey Wolf Optimizer (pure stdlib)
        p_sz = max(4, int(pack_size))
        wolves = _smart_wave0_recipes(sc, p_sz, lo, hi, active_mask, rng)
        alpha_pos = list(wolves[0])
        beta_pos = list(wolves[min(1, p_sz - 1)])
        delta_pos = list(wolves[min(2, p_sz - 1)])
        alpha_sc = float("inf")
        beta_sc = float("inf")
        delta_sc = float("inf")

        for wave in range(iterations + 1):
            if stop_flag.exists() or time.time() >= deadline_ts:
                stopped_early = True
                break
            if wave > 0:
                a = 2.0 * (1.0 - (wave - 1) / max(iterations, 1))
                next_w: List[List[float]] = []
                for wi in range(p_sz):
                    if wi == 0:
                        cand = [
                            _clamp((alpha_pos[d] + rng.gauss(0.0, 0.06 * (a * 0.5 + 0.15)) * (hi[d] - lo[d])) * active_mask[d], lo[d], hi[d])
                            for d in range(m_dim)
                        ]
                    else:
                        cand = []
                        for d in range(m_dim):
                            r1, r2 = rng.random(), rng.random()
                            x1 = alpha_pos[d] - (2.0 * a * r1 - a) * abs(2.0 * r2 * alpha_pos[d] - wolves[wi][d])
                            r1, r2 = rng.random(), rng.random()
                            x2 = beta_pos[d] - (2.0 * a * r1 - a) * abs(2.0 * r2 * beta_pos[d] - wolves[wi][d])
                            r1, r2 = rng.random(), rng.random()
                            x3 = delta_pos[d] - (2.0 * a * r1 - a) * abs(2.0 * r2 * delta_pos[d] - wolves[wi][d])
                            cand.append(_clamp(((x1 + x2 + x3) / 3.0) * active_mask[d], lo[d], hi[d]))
                    next_w.append(cand)
                wolves = next_w

            rec_list = [_vec_to_recipe(w, active_mask) for w in wolves]
            m_list, c_list, _ = _eval_candidates(f"gwo{wave}", rec_list, eval_corners_flag=evaluate_corners)
            evals_done += len(m_list)
            improved = False
            for ci, m in enumerate(m_list):
                sc_v = float(m["composite_score"])
                if wave == 0 and ci == 0:
                    base_metrics = m
                    best_metrics = m
                    best_score = sc_v
                    best_rec = dict(rec_list[0])
                    best_contours = c_list[0]
                    alpha_sc, alpha_pos = sc_v, list(wolves[0])
                if sc_v < alpha_sc - 1e-4:
                    delta_sc, delta_pos = beta_sc, list(beta_pos)
                    beta_sc, beta_pos = alpha_sc, list(alpha_pos)
                    alpha_sc, alpha_pos = sc_v, list(wolves[ci])
                    best_score = sc_v
                    best_metrics = m
                    best_rec = dict(rec_list[ci])
                    best_contours = c_list[ci]
                    improved = True
                elif sc_v < beta_sc - 1e-4:
                    delta_sc, delta_pos = beta_sc, list(beta_pos)
                    beta_sc, beta_pos = sc_v, list(wolves[ci])
                elif sc_v < delta_sc - 1e-4:
                    delta_sc, delta_pos = sc_v, list(wolves[ci])

            stale_waves = 0 if improved else (stale_waves + 1)
            if (wave + 1) % 5 == 0 or wave == 0:
                checkpoint_cb({
                    "base_score": base_metrics["composite_score"] if base_metrics else "",
                    "opt_score": best_score if math.isfinite(best_score) else "",
                    "base_epe_score": base_metrics["composite_score"] if base_metrics else "",
                    "opt_epe_score": best_score if math.isfinite(best_score) else "",
                    "gain_pct": _safe_pct_reduction(base_metrics["composite_score"], best_score) if base_metrics else 0.0,
                    "best_recipe": best_rec,
                    "total_evals": evals_done,
                })
            if wave >= 4 and stale_waves >= early_stop_patience:
                early_stopped = True
                break
            if yield_pause_sec > 0 and wave < iterations:
                time.sleep(yield_pause_sec)

    elif solver == "smo_gwo":
        # True 13D Joint Source-Mask Mirjalili GWO (9 OPC knobs + 4 source knobs, batched per-candidate optics!)
        p_sz = max(4, int(pack_size))
        src_lo = [0.0, 0.45, 0.15, 25.0]
        src_hi = [float(len(SMO_SOURCE_MODES) - 1), 0.95, 0.78, 75.0]
        full_lo = lo + src_lo
        full_hi = hi + src_hi
        dim = m_dim + 4

        cur_st = str(mask_optics.get("source_type") or "quasar").lower()
        cur_m_idx = float(SMO_SOURCE_MODES.index(cur_st)) if cur_st in SMO_SOURCE_MODES else 5.0
        base_src_vec = [
            cur_m_idx,
            _clamp(float(mask_optics.get("sigma_outer") or 0.88), 0.45, 0.95),
            _clamp(float(mask_optics.get("sigma_inner") or 0.55), 0.15, 0.78),
            _clamp(float(mask_optics.get("pole_angle_deg") or 40.0), 25.0, 75.0),
        ]
        mask_w0 = _smart_wave0_recipes(sc, p_sz, lo, hi, active_mask, rng)
        seed_srcs = [
            base_src_vec,
            [1.0, 0.84, 0.50, 45.0],   # Annular
            [5.0, 0.88, 0.56, 40.0],   # Quasar
            [4.0, 0.86, 0.54, 40.0],   # Quadrupole
            [2.0, 0.88, 0.52, 48.0],   # Dipole-X
            [3.0, 0.88, 0.52, 48.0],   # Dipole-Y
        ]
        wolves = [
            mask_w0[i] + (list(seed_srcs[i]) if i < len(seed_srcs) else [
                float(rng.randint(0, len(SMO_SOURCE_MODES) - 1)),
                rng.uniform(0.70, 0.93), rng.uniform(0.32, 0.62), rng.uniform(30.0, 65.0),
            ])
            for i in range(p_sz)
        ]

        def _decode_smo(vec: Sequence[float]) -> Tuple[Dict[str, float], Dict[str, Any]]:
            rec = _vec_to_recipe(vec[:m_dim], active_mask)
            mi = int(_clamp(round(vec[m_dim]), 0, len(SMO_SOURCE_MODES) - 1))
            so = round(_clamp(float(vec[m_dim + 1]), 0.45, 0.95), 2)
            si = round(max(0.05, min(_clamp(float(vec[m_dim + 2]), 0.15, 0.78), so - 0.12)), 2)
            ang = round(_clamp(float(vec[m_dim + 3]), 25.0, 75.0), 1)
            return rec, {"source_type": SMO_SOURCE_MODES[mi], "sigma_outer": so, "sigma_inner": si, "pole_angle_deg": ang}

        alpha_pos = list(wolves[0])
        beta_pos = list(wolves[min(1, p_sz - 1)])
        delta_pos = list(wolves[min(2, p_sz - 1)])
        alpha_sc = float("inf")
        beta_sc = float("inf")
        delta_sc = float("inf")

        for wave in range(iterations + 1):
            if stop_flag.exists() or time.time() >= deadline_ts:
                stopped_early = True
                break
            if wave > 0:
                a = 2.0 * (1.0 - (wave - 1) / max(iterations, 1))
                next_w = []
                for wi in range(p_sz):
                    if wi == 0:
                        cand = [
                            _clamp(alpha_pos[d] + rng.gauss(0.0, 0.07 * (a * 0.5 + 0.15)) * (full_hi[d] - full_lo[d]), full_lo[d], full_hi[d])
                            for d in range(dim)
                        ]
                    else:
                        cand = []
                        for d in range(dim):
                            r1, r2 = rng.random(), rng.random()
                            x1 = alpha_pos[d] - (2.0 * a * r1 - a) * abs(2.0 * r2 * alpha_pos[d] - wolves[wi][d])
                            r1, r2 = rng.random(), rng.random()
                            x2 = beta_pos[d] - (2.0 * a * r1 - a) * abs(2.0 * r2 * beta_pos[d] - wolves[wi][d])
                            r1, r2 = rng.random(), rng.random()
                            x3 = delta_pos[d] - (2.0 * a * r1 - a) * abs(2.0 * r2 * delta_pos[d] - wolves[wi][d])
                            cand.append(_clamp((x1 + x2 + x3) / 3.0, full_lo[d], full_hi[d]))
                    for d in range(m_dim):
                        cand[d] *= active_mask[d]
                    next_w.append(cand)
                wolves = next_w

            decoded = [_decode_smo(w) for w in wolves]
            rec_list = [d[0] for d in decoded]
            src_list = [d[1] for d in decoded]
            m_list, c_list, _ = _eval_candidates(f"smo{wave}", rec_list, opt_overrides=src_list, eval_corners_flag=evaluate_corners)
            evals_done += len(m_list)
            improved = False
            for ci, m in enumerate(m_list):
                sc_v = float(m["composite_score"])
                if wave == 0 and ci == 0:
                    base_metrics = m
                    best_metrics = m
                    best_score = sc_v
                    best_rec = {**rec_list[0], "smo_source": src_list[0]}
                    best_optics = {**mask_optics, **src_list[0]}
                    best_contours = c_list[0]
                    alpha_sc, alpha_pos = sc_v, list(wolves[0])
                if sc_v < alpha_sc - 1e-4:
                    delta_sc, delta_pos = beta_sc, list(beta_pos)
                    beta_sc, beta_pos = alpha_sc, list(alpha_pos)
                    alpha_sc, alpha_pos = sc_v, list(wolves[ci])
                    best_score = sc_v
                    best_metrics = m
                    best_rec = {**rec_list[ci], "smo_source": src_list[ci]}
                    best_optics = {**mask_optics, **src_list[ci]}
                    best_contours = c_list[ci]
                    improved = True
                elif sc_v < beta_sc - 1e-4:
                    delta_sc, delta_pos = beta_sc, list(beta_pos)
                    beta_sc, beta_pos = sc_v, list(wolves[ci])
                elif sc_v < delta_sc - 1e-4:
                    delta_sc, delta_pos = sc_v, list(wolves[ci])

            stale_waves = 0 if improved else (stale_waves + 1)
            if (wave + 1) % 5 == 0 or wave == 0:
                checkpoint_cb({
                    "base_score": base_metrics["composite_score"] if base_metrics else "",
                    "opt_score": best_score if math.isfinite(best_score) else "",
                    "base_epe_score": base_metrics["composite_score"] if base_metrics else "",
                    "opt_epe_score": best_score if math.isfinite(best_score) else "",
                    "gain_pct": _safe_pct_reduction(base_metrics["composite_score"], best_score) if base_metrics else 0.0,
                    "best_recipe": best_rec,
                    "total_evals": evals_done,
                })
            if wave >= 4 and stale_waves >= early_stop_patience:
                early_stopped = True
                break
            if yield_pause_sec > 0 and wave < iterations:
                time.sleep(yield_pause_sec)

    else:
        # Agentic / Adaptive Diagnostic Closed-Loop OPC (pure stdlib)
        # Wave 0 evaluates baseline + 3 diagnostic starter probes in ONE batch so dense 193i masks jump-start fast!
        init_vecs = _smart_wave0_recipes(sc, 4, lo, hi, active_mask, rng)
        init_recs = [_vec_to_recipe(v, active_mask) for v in init_vecs]
        if stop_flag.exists() or time.time() >= deadline_ts:
            stopped_early = True
        else:
            m0_list, c0_list, _ = _eval_candidates("diag0", init_recs, eval_corners_flag=evaluate_corners)
            evals_done += len(m0_list)
            base_metrics = m0_list[0]
            best_metrics = m0_list[0]
            best_score = float(m0_list[0]["composite_score"])
            best_rec = dict(init_recs[0])
            best_contours = c0_list[0]
            for ci, m in enumerate(m0_list[1:], 1):
                if float(m["composite_score"]) < best_score - 1e-4:
                    best_score = float(m["composite_score"])
                    best_metrics = m
                    best_rec = dict(init_recs[ci])
                    best_contours = c0_list[ci]

        step_scale = 1.0
        gain_mult = 1.15 if solver == "agentic_opc" else 1.0
        has_oc = bool(lay.get("outer_corners"))
        has_le = bool(lay.get("line_ends"))
        has_ic = bool(lay.get("inner_corners"))
        has_sr = bool(lay.get("sraf_slots"))

        for it in range(iterations):
            if stopped_early or stop_flag.exists() or time.time() >= deadline_ts:
                stopped_early = True
                break
            cur = dict(best_rec)
            hs = (best_metrics or {}).get("hotspots") or []
            cd_b = float((best_metrics or {}).get("cd_bias_nm") or 0.0)

            # Proposal 1: Primary hotspot counter-action
            d1 = dict(cur)
            for h in hs:
                hk = h.get("kind")
                if hk in ("BRIDGING_SHORT", "NEAR_BRIDGE_MARGIN"):
                    d1["edge_bias_nm"] = _clamp(d1["edge_bias_nm"] - 16.0 * sc * step_scale, lo[0], hi[0])
                    d1["serif_size_nm"] = max(0.0, d1["serif_size_nm"] - 30.0 * sc * step_scale)
                elif hk in ("PINCHING_OPEN", "SUB_RAYLEIGH_WASHOUT"):
                    d1["edge_bias_nm"] = _clamp(d1["edge_bias_nm"] + 20.0 * sc * step_scale, lo[0], hi[0])
                    d1["mousebite_size_nm"] = max(0.0, d1["mousebite_size_nm"] - 30.0 * sc * step_scale)
                elif hk == "CD_BIAS":
                    d1["edge_bias_nm"] = _clamp(d1["edge_bias_nm"] - 0.60 * gain_mult * cd_b * step_scale, lo[0], hi[0])
                elif hk == "CORNER_ROUNDING" and has_oc:
                    d1["serif_size_nm"] = _clamp(max(100.0 * sc, d1["serif_size_nm"] + 38.0 * sc * gain_mult * step_scale), lo[1], hi[1])
                    d1["serif_offset_nm"] = _clamp(d1["serif_offset_nm"] + 12.0 * sc * step_scale, lo[2], hi[2])
                elif hk == "HIGH_PVBAND" and has_sr:
                    d1["sraf_width_nm"] = _clamp(max(65.0 * sc, d1["sraf_width_nm"] + 24.0 * sc * step_scale), lo[7], hi[7])
            if has_le:
                d1["hammerhead_ext_nm"] = _clamp(max(45.0 * sc, d1["hammerhead_ext_nm"] + 28.0 * sc * step_scale), lo[3], hi[3])

            # Proposal 2: CD bias neutralization + balanced corner/line-end assist
            d2 = dict(cur)
            d2["edge_bias_nm"] = _clamp(cur["edge_bias_nm"] - 0.80 * cd_b * step_scale, lo[0], hi[0])
            if has_oc:
                d2["serif_size_nm"] = _clamp(max(120.0 * sc, cur["serif_size_nm"] + 25.0 * sc * step_scale), lo[1], hi[1])
            if has_le:
                d2["hammerhead_ext_nm"] = _clamp(max(55.0 * sc, cur["hammerhead_ext_nm"] + 24.0 * sc * step_scale), lo[3], hi[3])
                d2["hammerhead_flare_nm"] = _clamp(max(20.0 * sc, cur["hammerhead_flare_nm"] + 14.0 * sc * step_scale), lo[4], hi[4])

            # Proposal 3: Anti-overcorrection / negative bias pullback
            d3 = dict(cur)
            d3["edge_bias_nm"] = _clamp(cur["edge_bias_nm"] - 14.0 * sc * step_scale, lo[0], hi[0])
            d3["serif_size_nm"] = max(0.0, cur["serif_size_nm"] - 22.0 * sc * step_scale)

            # Proposal 4: SRAF or inner mousebite refinement
            d4 = dict(cur)
            if has_sr:
                d4["sraf_width_nm"] = _clamp((85.0 * sc) if cur["sraf_width_nm"] < 25.0 * sc else (cur["sraf_width_nm"] + 18.0 * sc * step_scale), lo[7], hi[7])
                d4["sraf_shift_nm"] = _clamp(cur["sraf_shift_nm"] + (24.0 if it % 2 == 0 else -24.0) * sc * step_scale, lo[8], hi[8])
            elif has_ic:
                d4["mousebite_size_nm"] = _clamp(max(85.0 * sc, cur["mousebite_size_nm"] + 32.0 * sc * step_scale), lo[5], hi[5])
                d4["mousebite_offset_nm"] = _clamp(cur["mousebite_offset_nm"] + 10.0 * sc * step_scale, lo[6], hi[6])
            else:
                d4["edge_bias_nm"] = _clamp(cur["edge_bias_nm"] + rng.uniform(-12.0, 12.0) * sc * step_scale, lo[0], hi[0])

            props = [_sanitize_recipe_dict(x) for x in (d1, d2, d3, d4)]
            m_list, c_list, _ = _eval_candidates(f"diag{it + 1}", props, eval_corners_flag=evaluate_corners)
            evals_done += len(m_list)
            best_i = min(range(len(m_list)), key=lambda idx_: float(m_list[idx_]["composite_score"]))
            win_m = m_list[best_i]
            if float(win_m["composite_score"]) < best_score - 1e-4:
                best_score = float(win_m["composite_score"])
                best_metrics = win_m
                best_rec = dict(props[best_i])
                best_contours = c_list[best_i]
                stale_waves = 0
            else:
                step_scale *= 0.62
                stale_waves += 1

            if (it + 1) % 5 == 0:
                checkpoint_cb({
                    "base_score": base_metrics["composite_score"] if base_metrics else "",
                    "opt_score": best_score if math.isfinite(best_score) else "",
                    "base_epe_score": base_metrics["composite_score"] if base_metrics else "",
                    "opt_epe_score": best_score if math.isfinite(best_score) else "",
                    "gain_pct": _safe_pct_reduction(base_metrics["composite_score"], best_score) if base_metrics else 0.0,
                    "best_recipe": best_rec,
                    "total_evals": evals_done,
                })
            if it >= 3 and (stale_waves >= min(early_stop_patience, 10) or step_scale < 0.015):
                early_stopped = True
                break
            if yield_pause_sec > 0 and it + 1 < iterations:
                time.sleep(yield_pause_sec)

    if evals_done == 0 or base_metrics is None or best_metrics is None:
        return {
            "status": "stopped" if stopped_early else "pending",
            "runtime_mode": "stdlib_fallback",
            "metrics_source": "native_slitho_contour",
            "total_evals": 0,
            "error": "",
        }

    # Final mandatory 3-corner S-Litho signoff + GDS export!
    smo_override = best_rec.get("smo_source") if isinstance(best_rec.get("smo_source"), dict) else None
    zero_rec = {k: 0.0 for k in OPC_PARAM_NAMES}
    if not evaluate_corners:
        fin_m, fin_c, fin_shots = _eval_candidates(
            "final",
            [zero_rec, best_rec],
            opt_overrides=[None, smo_override],
            eval_corners_flag=True,
            export_gds_paths=[None, gds_out],
        )
        evals_done += len(fin_m)
        base_final = fin_m[0]
        opt_final = fin_m[1]
        best_contours = fin_c[1]
        final_shots = fin_shots[1]
    else:
        fin_m, fin_c, fin_shots = _eval_candidates(
            "final",
            [best_rec],
            opt_overrides=[smo_override],
            eval_corners_flag=True,
            export_gds_paths=[gds_out],
        )
        evals_done += len(fin_m)
        base_final = base_metrics
        opt_final = fin_m[0]
        best_contours = fin_c[0]
        final_shots = fin_shots[0]

    # Monotonic guard: if 3-corner signoff is worse than 3-corner baseline, honestly revert!
    if float(opt_final["composite_score"]) > float(base_final["composite_score"]) + 1e-6:
        opt_final = base_final
        best_rec = dict(zero_rec)
        best_optics = dict(mask_optics)

    b_sc = float(base_final["composite_score"])
    o_sc = float(opt_final["composite_score"])
    imp_pct = _safe_pct_reduction(b_sc, o_sc)
    epe_red = _safe_pct_reduction(base_final["epe_mean_nm"], opt_final["epe_mean_nm"])
    pvb_red = _safe_pct_reduction(base_final["pvband_pct"], opt_final["pvband_pct"])

    return {
        "status": "done",
        "runtime_mode": "stdlib_fallback",
        "metrics_source": "native_slitho_contour",
        "base_score": round(b_sc, 3),
        "opt_score": round(o_sc, 3),
        "improvement_pct": imp_pct,
        "base_epe_score": round(b_sc, 3),
        "opt_epe_score": round(o_sc, 3),
        "gain_pct": imp_pct,
        "base_epe_nm": round(float(base_final["epe_mean_nm"]), 2),
        "opt_epe_nm": round(float(opt_final["epe_mean_nm"]), 2),
        "epe_reduction_pct": epe_red,
        "base_epe_max_nm": round(float(base_final["epe_max_nm"]), 2),
        "opt_epe_max_nm": round(float(opt_final["epe_max_nm"]), 2),
        "base_l2_pct": round(float(base_final["l2_pct"]), 3),
        "opt_l2_pct": round(float(opt_final["l2_pct"]), 3),
        "base_pvb_pct": round(float(base_final["pvband_pct"]), 3),
        "opt_pvb_pct": round(float(opt_final["pvband_pct"]), 3),
        "pvband_reduction_pct": pvb_red,
        "base_violations": int(base_final["epe_violations"]),
        "opt_violations": int(opt_final["epe_violations"]),
        "bridging_count": int(opt_final["bridging_count"]),
        "pinching_count": int(opt_final["pinching_count"]),
        "sraf_print_count": int(opt_final["sraf_print_count"]),
        "pw_topology_errors": int(opt_final["pw_topology_errors"]),
        "topology_ok": bool(opt_final["topology_ok"]),
        "base_min_wafer_clearance_nm": base_final.get("min_wafer_clearance_nm"),
        "min_wafer_clearance_nm": opt_final.get("min_wafer_clearance_nm"),
        "mrc_shots": final_shots,
        "hotspots_after": opt_final.get("hotspots") or [],
        "contours_nom_nm": _downsample_contours(best_contours),
        "best_recipe": best_rec,
        "optics_used": best_optics,
        "total_evals": evals_done,
        "early_stopped": early_stopped,
        "gds_path": gds_out,
        "error": "",
    }


# -------------------- Home Result Delivery (Pure Stdlib HTTPS / SMTP, Zero Secret Leaks) --------------------

_ORIG_URLOPEN = urllib.request.urlopen


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP 3xx redirects to prevent redirect-based SSRF into internal networks."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            int(code),
            f"HTTP redirect ({code}) blocked for SSRF protection",
            headers,
            fp,
        )


def _open_https_no_redirect(req: urllib.request.Request, timeout: int, context: ssl.SSLContext) -> Any:
    """Open HTTPS request via a strict no-redirect opener (compatible with unittest patch on urlopen)."""
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout, context=context)
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=context),
        _NoRedirectHandler(),
    )
    return opener.open(req, timeout=timeout)


def _is_blocked_host_d(hostname: str) -> bool:
    h = (hostname or "").strip().lower().rstrip(".").strip("[]")
    if not h or h in ("localhost", "localhost.localdomain", "metadata.google.internal"):
        return True
    if h.endswith(".local") or h.endswith(".internal"):
        return True
    if any(ch.isspace() for ch in h):
        return True
    try:
        ip = ipaddress.ip_address(h)
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            ip = mapped
        if (
            ip.is_private
            or ip.is_reserved
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_unspecified
            or ip.is_multicast
        ):
            return True
    except ValueError:
        pass
    return False


def _is_safe_https_url(url: str, allowed_hosts: Optional[frozenset] = None) -> bool:
    clean = (url or "").strip()
    if not clean or any(c in clean for c in ("\r", "\n", " ", "\t")):
        return False
    p = urllib.parse.urlparse(clean)
    if p.scheme.lower() != "https":
        return False
    host = (p.hostname or "").lower().rstrip(".")
    if _is_blocked_host_d(host):
        return False
    if allowed_hosts is not None and host not in allowed_hosts:
        return False
    return True


def _build_multipart_form(fields: Dict[str, str], files: Dict[str, Tuple[str, bytes, str]]) -> Tuple[bytes, str]:
    boundary = f"----AutoLithoBoundary{uuid.uuid4().hex}"
    chunks: List[bytes] = []
    for name, val in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        chunks.append(str(val).encode("utf-8"))
        chunks.append(b"\r\n")
    for name, (fname, data, ctype) in files.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"; filename="{fname}"\r\n'.encode("utf-8"))
        chunks.append(f"Content-Type: {ctype}\r\n\r\n".encode("utf-8"))
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _build_batch_summary_text(state: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    items = state.get("items") or []
    done = [it for it in items if it.get("status") == "done"]
    skipped = [it for it in items if it.get("status") == "skipped"]
    failed = [it for it in items if it.get("status") == "failed"]
    mean_gain = round(sum(float(it.get("improvement_pct") or 0.0) for it in done) / max(len(done), 1), 2) if done else 0.0
    mean_epe_red = round(sum(float(it.get("epe_reduction_pct") or 0.0) for it in done) / max(len(done), 1), 2) if done else 0.0
    elapsed_m = round(float(state.get("elapsed_sec") or 0.0) / 60.0, 1)
    top_lines = []
    for it in sorted(done, key=lambda x: float(x.get("improvement_pct") or 0.0), reverse=True)[:5]:
        top_lines.append(
            f"- {it.get('layout_name', it.get('layout_id'))} [{it.get('solver')}]: "
            f"Score {it.get('base_score')}->{it.get('opt_score')} ({it.get('improvement_pct')}%), "
            f"EPE {it.get('base_epe_nm')}->{it.get('opt_epe_nm')} nm"
        )
    summary = (
        f"AutoLitho Studio v{DAEMON_VERSION} Batch {str(state.get('status', 'completed')).upper()}\n"
        f"Batch: {state.get('name', state.get('batch_id'))} on {state.get('host', 'server')}\n"
        f"Mode: {state.get('runtime_mode')} ({state.get('metrics_source')}) | Elapsed: {elapsed_m} min\n"
        f"Results: {len(done)} done, {len(skipped)} skipped, {len(failed)} failed (total {len(items)})\n"
        f"Mean Score Gain: {mean_gain}% | Mean EPE Reduction: {mean_epe_red}%"
    )
    if top_lines:
        summary += "\nTop Masks:\n" + "\n".join(top_lines)
    stats = {
        "batch_id": state.get("batch_id"),
        "name": state.get("name"),
        "status": state.get("status"),
        "host": state.get("host"),
        "runtime_mode": state.get("runtime_mode"),
        "metrics_source": state.get("metrics_source"),
        "elapsed_sec": state.get("elapsed_sec"),
        "done_count": len(done),
        "skipped_count": len(skipped),
        "failed_count": len(failed),
        "total_count": len(items),
        "mean_gain_pct": mean_gain,
        "mean_epe_reduction_pct": mean_epe_red,
    }
    return summary, stats


def _send_completion_notification(bdir: Path, state: Dict[str, Any], notify_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Deliver batch summary + summary.csv via HTTPS webhook or SMTP (10s timeout, zero secrets logged, air-gap safe)."""
    secret_path = bdir / "notify_secret.json"
    cfg: Optional[Dict[str, Any]] = None
    loaded_from_secret_file = False
    if secret_path.is_file():
        try:
            cfg = json.loads(secret_path.read_text(encoding="utf-8"))
            loaded_from_secret_file = True
        except Exception:
            cfg = None
    elif isinstance(notify_cfg, dict) and notify_cfg:
        cfg = notify_cfg

    if not cfg or not isinstance(cfg, dict):
        return {"channel": "none", "sent": False, "note": ""}

    channel = str(cfg.get("channel") or "none").strip().lower()
    if channel in ("", "none") or cfg.get("enabled") is False:
        return {"channel": "none", "sent": False, "note": ""}

    summary_text, stats = _build_batch_summary_text(state)
    csv_path = bdir / "summary.csv"
    csv_bytes = csv_path.read_bytes() if csv_path.is_file() else b""
    timeout_sec = 10
    ssl_ctx = ssl.create_default_context()
    result = {"channel": channel, "sent": False, "note": ""}

    try:
        if channel == "discord_webhook":
            url = str(cfg.get("webhook_url") or cfg.get("url") or "").strip()
            if not _is_safe_https_url(url, allowed_hosts=_DISCORD_HOSTS) or not urllib.parse.urlparse(url).path.startswith("/api/webhooks/"):
                result["note"] = "Notification skipped (invalid Discord webhook URL)"
                return result
            embed = {
                "title": f"AutoLitho Batch {str(stats['status']).upper()}: {stats['name']}",
                "description": summary_text[:3800],
                "color": 0x22C55E if stats["failed_count"] == 0 else 0xF59E0B,
                "fields": [
                    {"name": "Completed", "value": f"{stats['done_count']}/{stats['total_count']}", "inline": True},
                    {"name": "Mean Gain", "value": f"{stats['mean_gain_pct']}%", "inline": True},
                    {"name": "Mode", "value": str(stats["runtime_mode"]), "inline": True},
                ],
            }
            payload_json = json.dumps({"username": "AutoLitho Studio", "embeds": [embed]})
            if csv_bytes:
                body, ctype = _build_multipart_form(
                    {"payload_json": payload_json},
                    {"files[0]": ("summary.csv", csv_bytes, "text/csv")},
                )
            else:
                body, ctype = payload_json.encode("utf-8"), "application/json"
            req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype, "User-Agent": f"AutoLitho/{DAEMON_VERSION}"}, method="POST")
            with _open_https_no_redirect(req, timeout=timeout_sec, context=ssl_ctx) as resp:
                if 200 <= resp.status < 300:
                    result = {"channel": channel, "sent": True, "note": "Delivered summary + summary.csv to Discord"}

        elif channel == "ntfy":
            url = str(cfg.get("url") or "").strip()
            topic = str(cfg.get("topic") or "").strip()
            if not url and topic and re.fullmatch(r"[A-Za-z0-9_-]{3,64}", topic):
                url = f"https://ntfy.sh/{topic}"
            if not _is_safe_https_url(url):
                result["note"] = "Notification skipped (invalid https:// ntfy URL)"
                return result
            headers = {
                "Title": f"AutoLitho Batch {str(stats['status']).upper()}",
                "Priority": "default",
                "Tags": "white_check_mark" if stats["failed_count"] == 0 else "warning",
                "User-Agent": f"AutoLitho/{DAEMON_VERSION}",
            }
            tok = str(cfg.get("token") or "").strip()
            if tok and "\r" not in tok and "\n" not in tok:
                headers["Authorization"] = f"Bearer {tok}"
            req = urllib.request.Request(url, data=summary_text.encode("utf-8"), headers=headers, method="POST")
            with _open_https_no_redirect(req, timeout=timeout_sec, context=ssl_ctx) as resp:
                if 200 <= resp.status < 300:
                    result = {"channel": channel, "sent": True, "note": "Delivered summary via ntfy"}

        elif channel == "telegram":
            bot_token = str(cfg.get("bot_token") or "").strip()
            chat_id = str(cfg.get("chat_id") or "").strip()
            if not re.fullmatch(r"\d{5,20}:[A-Za-z0-9_-]{20,100}", bot_token) or not re.fullmatch(r"(?:-?\d{3,24}|@[A-Za-z0-9_]{3,64})", chat_id):
                result["note"] = "Notification skipped (invalid Telegram credentials format)"
                return result
            msg_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            msg_body = json.dumps({"chat_id": chat_id, "text": summary_text[:4000]}).encode("utf-8")
            req = urllib.request.Request(msg_url, data=msg_body, headers={"Content-Type": "application/json"}, method="POST")
            with _open_https_no_redirect(req, timeout=timeout_sec, context=ssl_ctx) as resp:
                if 200 <= resp.status < 300:
                    result = {"channel": channel, "sent": True, "note": "Delivered summary via Telegram"}
            if result["sent"] and csv_bytes:
                try:
                    doc_url = f"https://api.telegram.org/bot{bot_token}/sendDocument"
                    body, ctype = _build_multipart_form(
                        {"chat_id": chat_id},
                        {"document": ("summary.csv", csv_bytes, "text/csv")},
                    )
                    dreq = urllib.request.Request(doc_url, data=body, headers={"Content-Type": ctype}, method="POST")
                    with _open_https_no_redirect(dreq, timeout=timeout_sec, context=ssl_ctx):
                        result["note"] = "Delivered summary + summary.csv via Telegram"
                except Exception:
                    pass

        elif channel == "webhook_json":
            url = str(cfg.get("webhook_url") or cfg.get("url") or "").strip()
            if not _is_safe_https_url(url):
                result["note"] = "Notification skipped (invalid https:// webhook URL)"
                return result
            headers = {"Content-Type": "application/json", "User-Agent": f"AutoLitho/{DAEMON_VERSION}"}
            tok = str(cfg.get("bearer_token") or cfg.get("token") or "").strip()
            if tok and "\r" not in tok and "\n" not in tok:
                headers["Authorization"] = f"Bearer {tok}"
            body = json.dumps({"summary": summary_text, "stats": stats}).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with _open_https_no_redirect(req, timeout=timeout_sec, context=ssl_ctx) as resp:
                if 200 <= resp.status < 300:
                    result = {"channel": channel, "sent": True, "note": "Delivered JSON summary to HTTPS webhook"}

        elif channel == "smtp":
            smtp_host = str(cfg.get("smtp_host") or "").strip()
            smtp_port = int(cfg.get("smtp_port") or 587)
            smtp_user = str(cfg.get("smtp_user") or "").strip()
            smtp_pass = str(cfg.get("smtp_password") or "")
            to_email = str(cfg.get("to_email") or "").strip()
            from_email = str(cfg.get("from_email") or smtp_user).strip()
            use_ssl = bool(cfg.get("use_ssl", smtp_port == 465))
            if _is_blocked_host_d(smtp_host) or not to_email or "@" not in to_email:
                result["note"] = "Notification skipped (invalid SMTP host or recipient)"
                return result
            msg = email.message.EmailMessage()
            msg["Subject"] = f"AutoLitho Batch {str(stats['status']).upper()}: {stats['name']}"
            msg["From"] = from_email
            msg["To"] = to_email
            msg.set_content(summary_text)
            if csv_bytes:
                msg.add_attachment(csv_bytes, maintype="text", subtype="csv", filename="summary.csv")
            if use_ssl:
                with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=timeout_sec, context=ssl_ctx) as srv:
                    srv.login(smtp_user, smtp_pass)
                    srv.send_message(msg)
            else:
                with smtplib.SMTP(smtp_host, smtp_port, timeout=timeout_sec) as srv:
                    srv.ehlo()
                    srv.starttls(context=ssl_ctx)
                    srv.ehlo()
                    srv.login(smtp_user, smtp_pass)
                    srv.send_message(msg)
            result = {"channel": channel, "sent": True, "note": "Delivered summary + summary.csv via SMTP"}
        else:
            result["note"] = f"Notification skipped (unsupported channel '{channel}')"
    except Exception:
        # NEVER log URLs, tokens, or passwords; air-gapped campus servers fail gracefully here!
        result = {
            "channel": channel,
            "sent": False,
            "note": "Notification skipped (no outbound internet or unreachable)",
        }
        print(f"[NOTIFY] {result['note']}", flush=True)
    finally:
        # Delete notify_secret.json right after delivery attempt so credentials never linger on server disk!
        if loaded_from_secret_file and not bool((cfg or {}).get("keep_secret_file", False)):
            try:
                secret_path.unlink(missing_ok=True)
            except Exception:
                pass

    if result["sent"]:
        print(f"[NOTIFY] {result['note']}", flush=True)
    return result


# -------------------- Output Writer & Main Orchestrator --------------------

def _write_outputs(bdir: Path, state: Dict[str, Any]) -> None:
    tmp = bdir / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(bdir / "state.json")
    with (bdir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = [
            "index", "layout_id", "layout_name", "solver", "runtime_mode", "metrics_source", "status",
            "base_score", "opt_score", "improvement_pct",
            "base_epe_score", "opt_epe_score", "gain_pct",
            "base_epe_nm", "opt_epe_nm", "epe_reduction_pct",
            "base_l2_pct", "opt_l2_pct", "base_pvb_pct", "opt_pvb_pct",
            "base_violations", "opt_violations", "bridging_count", "pinching_count", "min_wafer_clearance_nm",
            "total_evals", "runtime_sec", "gds_path", "error",
        ]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for idx, it in enumerate(state.get("items", []), 1):
            w.writerow({k: it.get(k, "") for k in fields} | {"index": idx})


def _self_check() -> int:
    core_dir = _find_core_dir()
    has_np_sp = _has_numpy_scipy_in_process()
    mode = "full_parity" if (core_dir is not None and has_np_sp) else "stdlib_fallback"
    import_ok = True
    import_err = ""
    if mode == "full_parity" and core_dir is not None:
        if str(core_dir) not in sys.path:
            sys.path.insert(0, str(core_dir))
        try:
            import backend.optimizers.solvers  # noqa: F401
            import backend.agent.self_improving_agent  # noqa: F401
            import backend.metrics  # noqa: F401
        except Exception as exc:
            import_ok = False
            import_err = str(exc)
            mode = "stdlib_fallback"
    info = {
        "ok": True,
        "daemon_version": DAEMON_VERSION,
        "python": sys.executable,
        "runtime_mode": mode,
        "core_dir": str(core_dir) if core_dir else "",
        "has_numpy_scipy": has_np_sp,
        "parity_import_ok": import_ok,
        "parity_import_error": import_err,
        "worker_exists": os.path.isfile(WORKER_PATH),
    }
    print(json.dumps(info))
    return 0


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--self-check":
        raise SystemExit(_self_check())
    if len(sys.argv) < 2:
        sys.exit(2)

    spec_path = Path(sys.argv[1]).resolve()
    bdir = spec_path.parent
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    stop_flag = bdir / "stop.flag"

    # Optional per-spec worker/slitho_python overrides
    global SLITHO_PY, WORKER_PATH
    if spec.get("slitho_python"):
        SLITHO_PY = str(spec["slitho_python"])
    if spec.get("worker_py") and os.path.isfile(str(spec["worker_py"])):
        WORKER_PATH = str(spec["worker_py"])

    raw_layouts = spec.get("layouts", []) or []
    raw_solvers = spec.get("solvers")
    if isinstance(raw_solvers, list) and raw_solvers:
        solvers = []
        for s in raw_solvers:
            ns = _normalize_solver_id(s)
            if ns not in solvers:
                solvers.append(ns)
    elif spec.get("solver"):
        solvers = [_normalize_solver_id(str(spec["solver"]))]
    else:
        solvers = ["gwo_opc"]

    base_optics = spec.get("optics", {}) or {}
    auto_match = bool(spec.get("auto_exposure_per_mask", True))
    evaluate_corners = bool(spec.get("evaluate_corners", True))
    iterations = max(1, min(int(spec.get("iterations", 4)), 5000))
    pack_size = max(4, min(int(spec.get("pack_size", 6)), 16))
    omp_threads = max(1, min(int(spec.get("omp_threads", 8)), 8))
    early_stop_patience = max(5, int(spec.get("early_stop_patience", 25)))
    yield_pause_sec = max(0.0, min(float(spec.get("yield_pause_sec", 0.8)), 5.0))
    max_sec = float(spec.get("max_hours", 8.0)) * 3600.0
    t0 = time.time()
    deadline_ts = t0 + max_sec

    runtime_mode, core_dir = _detect_runtime_mode(spec)
    metrics_source_default = "native_slitho" if runtime_mode == "full_parity" else "native_slitho_contour"

    # Build deduplicated Masks x Selected Solvers execution queue
    queue_jobs: List[Tuple[Dict[str, Any], str]] = []
    seen_pairs: set = set()
    deduped_count = 0
    for lay in raw_layouts:
        lid = str(lay.get("id", ""))
        for slv in solvers:
            pair = (lid, slv)
            if pair in seen_pairs:
                deduped_count += 1
                continue
            seen_pairs.add(pair)
            queue_jobs.append((lay, slv))

    state: Dict[str, Any] = {
        "batch_id": spec["batch_id"],
        "name": spec.get("name", spec["batch_id"]),
        "mode": "REMOTE_DETACHED_LINUX",
        "daemon_version": DAEMON_VERSION,
        "runtime_mode": runtime_mode,
        "metrics_source": metrics_source_default,
        "evaluate_corners": evaluate_corners,
        "solvers": solvers,
        "deduped_count": deduped_count,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "status": "running",
        "auto_exposure_per_mask": auto_match,
        "early_stop_patience": early_stop_patience,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": 0.0,
        "notification": {"channel": "none", "sent": False, "note": ""},
        "items": [
            {
                "index": idx,
                "layout_id": lay.get("id", f"mask_{idx}"),
                "layout_name": lay.get("name", lay.get("id", f"mask_{idx}")),
                "solver": slv,
                "solver_label": SOLVER_LABELS.get(slv, slv),
                "engine_mode": "slitho",
                "runtime_mode": runtime_mode,
                "metrics_source": metrics_source_default,
                "status": "pending",
                "base_score": "",
                "opt_score": "",
                "improvement_pct": "",
                "base_epe_score": "",
                "opt_epe_score": "",
                "gain_pct": "",
                "base_epe_nm": "",
                "opt_epe_nm": "",
                "epe_reduction_pct": "",
                "base_epe_max_nm": "",
                "opt_epe_max_nm": "",
                "base_l2_pct": "",
                "opt_l2_pct": "",
                "base_pvb_pct": "",
                "opt_pvb_pct": "",
                "pvband_reduction_pct": "",
                "base_violations": "",
                "opt_violations": "",
                "bridging_count": 0,
                "pinching_count": 0,
                "sraf_print_count": 0,
                "pw_topology_errors": 0,
                "topology_ok": True,
                "min_wafer_clearance_nm": None,
                "mrc_shots": 0,
                "hotspots_after": [],
                "best_recipe": {},
                "optics_used": {},
                "total_evals": 0,
                "early_stopped": False,
                "runtime_sec": "",
                "gds_path": "",
                "error": "",
            }
            for idx, (lay, slv) in enumerate(queue_jobs)
        ],
    }
    _write_outputs(bdir, state)

    rng = random.Random(42)
    budget_hit = False
    stopped_by_user = False

    for idx, (lay, slv) in enumerate(queue_jobs):
        if stop_flag.exists():
            stopped_by_user = True
            state["status"] = "stopped"
            break
        if time.time() >= deadline_ts:
            budget_hit = True
            state["status"] = "budget_reached"
            break

        item = state["items"][idx]
        tm0 = time.time()

        # Empty 0-rect layout guard -> skip immediately with 0 S-Litho evals wasted!
        if not _positive_rects(lay):
            item["status"] = "skipped"
            item["error"] = "Empty layout (0 shapes)"
            item["total_evals"] = 0
            item["runtime_sec"] = 0.0
            state["elapsed_sec"] = round(time.time() - t0, 1)
            _write_outputs(bdir, state)
            continue

        mask_optics = _recommend_mask_optics(lay, base_optics) if auto_match else dict(base_optics)
        if "window_nm" not in mask_optics and lay.get("window_nm"):
            mask_optics["window_nm"] = float(lay["window_nm"])

        item["status"] = "running"
        item["optics_used"] = {
            k: mask_optics.get(k)
            for k in (
                "wavelength_nm", "na", "immersion_index", "source_type",
                "sigma_inner", "sigma_outer", "pole_angle_deg", "polarization",
                "defocus_delta_nm", "dose_nominal", "window_nm",
            )
            if k in mask_optics
        }
        state["elapsed_sec"] = round(time.time() - t0, 1)
        _write_outputs(bdir, state)

        safe_lid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(lay.get("id", f"mask_{idx}"))).strip("_")[:56] or f"mask_{idx}"
        gds_name = f"{safe_lid}_{slv}_opt.gds" if len(solvers) > 1 else f"{safe_lid}_opt.gds"
        gds_out = str(bdir / gds_name)

        def _checkpoint(partial: Dict[str, Any]) -> None:
            item.update(partial)
            item["runtime_sec"] = round(time.time() - tm0, 2)
            state["elapsed_sec"] = round(time.time() - t0, 1)
            _write_outputs(bdir, state)

        try:
            if runtime_mode == "full_parity" and core_dir is not None:
                res_dict = _run_item_mode_a(
                    core_dir=core_dir, bdir=bdir, lay=lay, mask_optics=mask_optics,
                    solver=slv, iterations=iterations, pack_size=pack_size,
                    evaluate_corners=evaluate_corners, omp_threads=omp_threads,
                    yield_pause_sec=yield_pause_sec, gds_out=gds_out,
                    stop_flag=stop_flag, deadline_ts=deadline_ts, checkpoint_cb=_checkpoint,
                )
            else:
                res_dict = _run_item_mode_b(
                    lay=lay, mask_optics=mask_optics, solver=slv,
                    iterations=iterations, pack_size=pack_size,
                    evaluate_corners=evaluate_corners, omp_threads=omp_threads,
                    early_stop_patience=early_stop_patience, yield_pause_sec=yield_pause_sec,
                    gds_out=gds_out, stop_flag=stop_flag, deadline_ts=deadline_ts,
                    rng=rng, checkpoint_cb=_checkpoint,
                )
            item.update(res_dict)
            item["runtime_sec"] = round(time.time() - tm0, 2)
        except Exception as exc:
            item["status"] = "failed"
            item["error"] = str(exc)[:240]
            item["runtime_sec"] = round(time.time() - tm0, 2)

        state["elapsed_sec"] = round(time.time() - t0, 1)
        _write_outputs(bdir, state)

        if stop_flag.exists():
            stopped_by_user = True
            state["status"] = "stopped"
            break
        if time.time() >= deadline_ts:
            budget_hit = True
            state["status"] = "budget_reached"
            break

    if state["status"] == "running":
        state["status"] = "completed"
    state["elapsed_sec"] = round(time.time() - t0, 1)
    _write_outputs(bdir, state)

    # Optional Home Result Delivery (reads chmod 600 notify_secret.json; never writes secrets to state.json/log!)
    notify_res = _send_completion_notification(bdir, state, notify_cfg=spec.get("notify"))
    state["notification"] = notify_res
    _write_outputs(bdir, state)


if __name__ == "__main__":
    _maybe_reexec_parity_python(sys.argv[1] if len(sys.argv) >= 2 else None)
    main()
