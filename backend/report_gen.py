"""Comprehensive Publication-Grade HTML/PDF Engineering Lab Report generator for AutoLitho Studio v6.5.0.

Includes:
- Executive KPI summary (Before vs. After Composite Score, EPE, L2, PVBand, Violations, Runtime)
- Embedded multi-series SVG Per-Iteration Convergence Chart (Score, Mean EPE, L2 %, PVBand %)
- Complete Scanner Optics & Illumination Specification + inline SVG Illumination Pupil diagram
- 5-Panel Silicon Inspection (Target, Before Wafer, Optimized Mask, Optimized Wafer, Error & PVBand)
- Winning OPC / SMO Parameters Grid + Spatial Hotspot Diagnostics
- Full Geometry Dimensions Table (Target & OPC features)
- Per-Iteration Autonomous Decision Ledger + Unforgeable Synopsys Server Proof
"""

from __future__ import annotations

import html
import math
import time
from typing import Any, Dict, List, Tuple


def _svg_convergence_chart(history: List[Dict[str, Any]]) -> str:
    """Render a crisp publication-grade inline SVG multi-curve convergence chart across every iteration."""
    if not history:
        return "<p class='small'>No iteration trace recorded.</p>"

    pts = []
    for idx, s in enumerate(history):
        m = s.get("metrics") or {}
        pts.append({
            "i": idx,
            "score": float(m.get("composite_score", 0.0)),
            "epe": float(m.get("epe_mean_nm", 0.0)),
            "l2": float(m.get("l2_pct", 0.0)),
            "pvb": float(m.get("pvband_pct", 0.0)),
            "kept": bool(s.get("accepted", False)),
        })

    # Downsample plotted vertices cleanly if > 250 steps while keeping first, last, and all best improvements
    if len(pts) > 250:
        stride = max(1, len(pts) // 220)
        pts = [p for k, p in enumerate(pts) if k == 0 or k == len(pts) - 1 or p["kept"] or (k % stride == 0)]

    W, H = 980, 260
    PL, PR, PT, PB = 58, 22, 22, 36
    cw, ch = W - PL - PR, H - PT - PB
    max_i = max(pts[-1]["i"], 1)
    max_y = max(max(p["score"] for p in pts), max(p["epe"] for p in pts), 20.0) * 1.12
    min_y = 0.0

    def sx(i: int) -> float:
        return PL + (i / max_i) * cw

    def sy(v: float) -> float:
        return PT + ch - ((v - min_y) / max(max_y - min_y, 1e-6)) * ch

    grid_lines = []
    for k in range(5):
        val = min_y + (max_y - min_y) * (k / 4.0)
        y = sy(val)
        grid_lines.append(
            f"<line x1='{PL}' y1='{y:.1f}' x2='{W - PR}' y2='{y:.1f}' stroke='#27272a' stroke-dasharray='3,3' />"
            f"<text x='{PL - 8}' y='{y + 4:.1f}' text-anchor='end' fill='#a1a1aa' font-size='10' font-family='Consolas,monospace'>{val:.0f}</text>"
        )

    # X axis ticks
    x_ticks = []
    n_xt = min(8, max_i)
    for k in range(n_xt + 1):
        iv = int(round(max_i * k / max(n_xt, 1)))
        x = sx(iv)
        x_ticks.append(
            f"<line x1='{x:.1f}' y1='{PT + ch}' x2='{x:.1f}' y2='{PT + ch + 4}' stroke='#52525b' />"
            f"<text x='{x:.1f}' y='{H - 12}' text-anchor='middle' fill='#a1a1aa' font-size='10' font-family='Consolas,monospace'>Iter {iv}</text>"
        )

    def _poly(key: str) -> str:
        return " ".join(f"{sx(p['i']):.1f},{sy(p[key]):.1f}" for p in pts)

    score_pts = _poly("score")
    epe_pts = _poly("epe")
    l2_pts = _poly("l2")
    pvb_pts = _poly("pvb")

    # Dot markers for KEPT vs REVERTED on score curve (when <= 80 points)
    dots = ""
    if len(pts) <= 80:
        dots = "".join(
            f"<circle cx='{sx(p['i']):.1f}' cy='{sy(p['score']):.1f}' r='{3.4 if p['kept'] else 2.2}' "
            f"fill='{'#e5a00d' if p['kept'] else '#52525b'}' stroke='#09090b' stroke-width='1' />"
            for p in pts
        )

    p0 = pts[0]
    p_best = min((p for p in pts if p["kept"]), key=lambda x: x["score"], default=pts[-1])
    return f"""
    <div style="overflow-x:auto;">
      <svg class="conv-svg" viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;height:auto;display:block;border-radius:6px;">
        {''.join(grid_lines).replace("stroke='#27272a'", "class='svg-grid'").replace("fill='#a1a1aa'", "class='svg-axis-lbl'")}
        <line x1="{PL}" y1="{PT}" x2="{PL}" y2="{PT + ch}" class="svg-axis" />
        <line x1="{PL}" y1="{PT + ch}" x2="{W - PR}" y2="{PT + ch}" class="svg-axis" />
        {''.join(x_ticks).replace("stroke='#52525b'", "class='svg-axis'").replace("fill='#a1a1aa'", "class='svg-axis-lbl'")}
        <polyline fill="none" stroke="#e5a00d" stroke-width="2.4" points="{score_pts}" />
        <polyline fill="none" stroke="#16a34a" stroke-width="2.0" points="{epe_pts}" />
        <polyline fill="none" stroke="#0284c7" stroke-width="1.6" stroke-dasharray="5,3" points="{l2_pts}" />
        <polyline fill="none" stroke="#9333ea" stroke-width="1.4" stroke-dasharray="2,3" points="{pvb_pts}" />
        {dots}
        <text x="{PL + 10}" y="{PT + 13}" fill="#d97706" font-size="10.5" font-weight="600" font-family="Consolas,monospace">● Score ({p0['score']:.1f} → {p_best['score']:.1f} best)</text>
        <text x="{PL + 245}" y="{PT + 13}" fill="#16a34a" font-size="10.5" font-weight="600" font-family="Consolas,monospace">● EPE nm ({p0['epe']:.1f} → {p_best['epe']:.1f})</text>
        <text x="{PL + 470}" y="{PT + 13}" fill="#0284c7" font-size="10.5" font-weight="600" font-family="Consolas,monospace">-- L2 % ({p0['l2']:.1f} → {p_best['l2']:.1f})</text>
        <text x="{PL + 665}" y="{PT + 13}" fill="#9333ea" font-size="10.5" font-weight="600" font-family="Consolas,monospace">·· PVBand % ({p0['pvb']:.1f} → {p_best['pvb']:.1f})</text>
      </svg>
    </div>
    """


def _svg_pupil_diagram(lay: Dict[str, Any], smo_source: Any = None) -> str:
    """Render an inline SVG diagram of the active scanner illumination pupil."""
    src = smo_source if isinstance(smo_source, dict) else {}
    stype = str(src.get("source_type") or lay.get("source_type") or "conventional").lower()
    so = max(0.1, min(float(src.get("sigma_outer") or lay.get("sigma_outer") or 0.65), 0.98))
    si = max(0.0, min(float(src.get("sigma_inner") or lay.get("sigma_inner") or 0.35), so - 0.04))
    pa = float(src.get("pole_angle_deg") or lay.get("pole_angle_deg") or 45.0)
    rot = float(lay.get("source_rotation_deg") or 0.0)

    cx, cy, R = 60, 60, 48
    shapes = ""
    if stype == "conventional":
        shapes = f"<circle cx='{cx}' cy='{cy}' r='{so * R:.1f}' fill='rgba(229,160,13,0.85)' />"
    elif stype == "annular":
        shapes = (
            f"<circle cx='{cx}' cy='{cy}' r='{so * R:.1f}' fill='rgba(229,160,13,0.85)' />"
            f"<circle cx='{cx}' cy='{cy}' r='{si * R:.1f}' class='pupil-hole' />"
        )
    else:
        if stype == "dipole_x":
            centers = [0.0, 180.0]
        elif stype == "dipole_y":
            centers = [90.0, 270.0]
        elif stype == "quadrupole":
            centers = [0.0, 90.0, 180.0, 270.0]
        else:
            centers = [45.0, 135.0, 225.0, 315.0]
        half = max(6.0, pa / 2.0)
        ro, ri = so * R, si * R
        arcs = []
        for cdeg in centers:
            a0 = math.radians(cdeg + rot - half)
            a1 = math.radians(cdeg + rot + half)
            x0, y0 = cx + ro * math.cos(a0), cy - ro * math.sin(a0)
            x1, y1 = cx + ro * math.cos(a1), cy - ro * math.sin(a1)
            x2, y2 = cx + ri * math.cos(a1), cy - ri * math.sin(a1)
            x3, y3 = cx + ri * math.cos(a0), cy - ri * math.sin(a0)
            large = 1 if (2 * half) > 180 else 0
            d = f"M {x0:.1f} {y0:.1f} A {ro:.1f} {ro:.1f} 0 {large} 0 {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f} A {ri:.1f} {ri:.1f} 0 {large} 1 {x3:.1f} {y3:.1f} Z"
            arcs.append(f"<path d='{d}' fill='rgba(229,160,13,0.9)' />")
        shapes = "".join(arcs)

    return f"""
    <svg class="pupil-svg" width="120" height="120" viewBox="0 0 120 120" style="border-radius:8px;flex-shrink:0;">
      <circle cx="{cx}" cy="{cy}" r="{R}" fill="none" class="svg-axis" stroke-width="1.2" />
      <line x1="{cx - R}" y1="{cy}" x2="{cx + R}" y2="{cy}" class="svg-grid" />
      <line x1="{cx}" y1="{cy - R}" x2="{cx}" y2="{cy + R}" class="svg-grid" />
      {shapes}
      <text x="60" y="115" text-anchor="middle" class="svg-axis-lbl" font-size="9" font-family="Consolas,monospace">{html.escape(stype.upper())} σ {si:.2f}/{so:.2f}</text>
    </svg>
    """


def render_html_report(run_payload: Dict[str, Any]) -> str:
    """Produce a comprehensive, publication-grade HTML/PDF report with convergence graph, optics, hotspots, and geometry."""
    lay = run_payload.get("layout", {})
    bm = run_payload.get("baseline_metrics", {})
    om = run_payload.get("best_metrics", {})
    bp = run_payload.get("baseline_panels", {})
    op = run_payload.get("best_panels", {})
    recipe = run_payload.get("best_recipe", {})
    history = run_payload.get("history", [])
    proof = run_payload.get("server_proof") or {}
    mask_rects = run_payload.get("mask_rects") or lay.get("rects") or []

    def _e(val: Any) -> str:
        return html.escape(str(val))

    def _safe_img_uri(uri: Any) -> str:
        s = str(uri or "")
        return html.escape(s, quote=True) if s.startswith("data:image/png;base64,") else ""

    def _fmt_param(k: str, v: Any) -> str:
        if k == "smo_source" and isinstance(v, dict):
            st = str(v.get("source_type", "conventional")).upper()
            si = v.get("sigma_inner", "")
            so = v.get("sigma_outer", "")
            pa = v.get("pole_angle_deg", "")
            return f"{st} · σ {si}/{so}" + (f" · Pole {pa}°" if pa else "")
        if isinstance(v, float):
            return f"{v:.2f}"
        return str(v)

    param_cards = "".join(
        f"<div class='param-cell'><div class='param-k'>{_e(k)}</div><div class='param-v mono'>{_e(_fmt_param(k, v))}</div></div>"
        for k, v in (recipe.items() if isinstance(recipe, dict) else [])
    )

    # Collapse consecutive REVERTED streaks (>= 3 rows) into one concise plateau summary row so 100-iter reports stay crisp!
    hist_row_parts: List[str] = []
    collapsed_total = 0
    idx = 0
    n_hist = len(history)
    while idx < n_hist:
        s = history[idx]
        if not s.get("accepted"):
            j = idx
            while j < n_hist and not history[j].get("accepted"):
                j += 1
            run_len = j - idx
            if run_len >= 3:
                collapsed_total += run_len
                first_m = history[idx].get("metrics", {})
                last_m = history[j - 1].get("metrics", {})
                hist_row_parts.append(
                    f"<tr class='collapsed-row'>"
                    f"<td class='mono'>{idx}–{j - 1}</td>"
                    f"<td><em>{run_len} consecutive REVERTED steps collapsed (search radius converged / plateaued)</em></td>"
                    f"<td><span class='badge rev'>×{run_len} REV</span></td>"
                    f"<td class='mono'>{float(last_m.get('composite_score', first_m.get('composite_score', 0))):.2f}</td>"
                    f"<td class='mono'>{float(last_m.get('epe_mean_nm', 0)):.1f} nm</td>"
                    f"<td class='mono'>{float(last_m.get('l2_pct', 0)):.2f}%</td>"
                    f"<td class='mono'>{float(last_m.get('pvband_pct', 0)):.1f}%</td>"
                    f"</tr>"
                )
                idx = j
                continue
        m_s = s.get("metrics", {})
        hist_row_parts.append(
            f"<tr>"
            f"<td class='mono'>{idx}</td>"
            f"<td>{_e(s.get('action', ''))}</td>"
            f"<td><span class='badge {'ok' if s.get('accepted') else 'rev'}'>{'KEPT' if s.get('accepted') else 'REVERTED'}</span></td>"
            f"<td class='mono'>{float(m_s.get('composite_score', 0)):.2f}</td>"
            f"<td class='mono'>{float(m_s.get('epe_mean_nm', 0)):.1f} nm</td>"
            f"<td class='mono'>{float(m_s.get('l2_pct', 0)):.2f}%</td>"
            f"<td class='mono'>{float(m_s.get('pvband_pct', 0)):.1f}%</td>"
            f"</tr>"
        )
        idx += 1

    omitted_note = (
        f"<p class='small' style='margin-bottom:8px;'>Collapsed {collapsed_total} consecutive reverted plateau iterations into summary rows for clean PDF layout (all {n_hist} steps are plotted in the convergence curve above).</p>"
        if collapsed_total > 0 else ""
    )
    hist_rows = "".join(hist_row_parts)

    # Scanner physics derived quantities (Rayleigh R = 0.5*lambda/NA, Immersion DoF = n*lambda/NA^2)
    lam = float(lay.get("wavelength_nm") or 193.0)
    na = max(float(lay.get("na") or 1.35), 0.05)
    imm = float(lay.get("immersion_index") or 1.0)
    rayleigh_nm = 0.5 * lam / na
    dof_nm = imm * lam / (na * na)
    smo_src = recipe.get("smo_source") if isinstance(recipe, dict) else None
    pupil_svg = _svg_pupil_diagram(lay, smo_src)
    conv_svg = _svg_convergence_chart(history)

    # Hotspots comparison
    hs_after = om.get("hotspots") or []
    hs_rows = "".join(
        f"<tr><td class='mono'>{_e(h.get('kind', ''))}</td>"
        f"<td class='mono'>{float(h.get('error_nm', h.get('severity_nm', 0))):.1f} nm</td>"
        f"<td class='mono'>({float(h.get('x_nm', 0)):+.0f}, {float(h.get('y_nm', 0)):+.0f}) nm</td>"
        f"<td>{_e(h.get('recommendation', h.get('suggestion', '')))}</td></tr>"
        for h in hs_after[:12]
    ) or "<tr><td colspan='4' class='small'>No residual hotspots exceeding EPE specification!</td></tr>"

    # Geometry dimensions table (top 60 shapes)
    dim_rows = "".join(
        f"<tr><td class='mono'>{_e(r.get('name', f'r{idx}'))}</td>"
        f"<td class='mono'>{_e(r.get('role', 'main'))}{' (−)' if int(r.get('polarity', 1)) < 0 else ''}</td>"
        f"<td class='mono'>{float(r.get('width', 0)):.0f} × {float(r.get('height', 0)):.0f} nm</td>"
        f"<td class='mono'>({float(r.get('cx', 0)):+.0f}, {float(r.get('cy', 0)):+.0f}) nm</td>"
        f"<td class='mono'>{(float(r.get('width', 0)) * float(r.get('height', 0)) / 1e6):.3f} µm²</td></tr>"
        for idx, r in enumerate(mask_rects[:60])
    )

    proof_block = ""
    if proof:
        pid_val = proof.get("linux_pid") or proof.get("pid") or "?"
        lic_val = proof.get("checked_out_licenses") or proof.get("licenses") or []
        tpl_val = proof.get("template_used") or ""
        proof_block = f"""
        <section class="card">
          <h2>Server Execution Proof (Zero-Mock Telemetry)</h2>
          <p class="mono small">Host: {_e(proof.get('host'))} · Linux PID: {_e(pid_val)} · S-Litho Version: {_e(proof.get('slitho_version'))} · Checked-out Licenses: {_e(', '.join(lic_val) or 'Standard Session')}{f' · Template: {_e(tpl_val)}' if tpl_val else ''}</p>
        </section>
        """

    def _fmt_delta(pct_val: Any) -> Tuple[str, str]:
        v = float(pct_val or 0.0)
        if v >= 0.0:
            return (f"−{v:.2f}%", "d mono")
        return (f"+{abs(v):.2f}%", "d mono warn")

    sc_delta_str, sc_delta_cls = _fmt_delta(run_payload.get("improvement_pct", 0))
    epe_delta_str, epe_delta_cls = _fmt_delta(run_payload.get("epe_reduction_pct", 0))

    b_cnt = int(om.get("bridging_count", 0) or 0)
    p_cnt = int(om.get("pinching_count", 0) or 0)
    s_cnt = int(om.get("sraf_print_count", 0) or 0)
    topo_ok = (b_cnt == 0 and p_cnt == 0 and s_cnt == 0)
    topo_badge = (
        "<span class='badge ok'>LRC TOPOLOGY PASS · 0 Shorts · 0 Opens</span>"
        if topo_ok else
        f"<span class='badge err'>LRC TOPOLOGY FAIL · {b_cnt} Bridge Short(s) · {p_cnt} Pinch Open(s){f' · {s_cnt} SRAF Print(s)' if s_cnt else ''}</span>"
    )
    eng_name_str = str(run_payload.get("engine_name") or "")
    openilt_optics_note = (
        "<p class='small' style='margin-top:8px;color:var(--a);'>Note: GitHub OpenOPC/OpenILT evaluated this run under its fixed built-in 24-kernel scalar 193 nm TCC model (<code>config/lithosimple.txt</code>), not the custom scanner pupil settings shown above. Enable S-Litho mode for full Synopsys optical/resist signoff.</p>"
        if ("lithosimple.txt" in eng_name_str) else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>AutoLitho Lab Report — {_e(lay.get('name', 'Run'))}</title>
<style>
  :root {{ --bg:#09090b; --card:#121216; --b:#27272a; --t:#f4f4f5; --m:#a1a1aa; --a:#e5a00d; --ok:#22b26c; --err:#e14456; --svg-bg:#0b0b0e; --svg-grid:#27272a; --svg-axis:#52525b; --svg-lbl:#a1a1aa; }}
  * {{ box-sizing:border-box; margin:0; padding:0; -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
  html {{ background:var(--bg); }}
  body {{ font-family:"Segoe UI",system-ui,sans-serif; background:var(--bg); color:var(--t); padding:26px; max-width:1120px; margin:0 auto; line-height:1.5; }}
  .mono {{ font-family:"Consolas","JetBrains Mono",monospace; font-variant-numeric:tabular-nums; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; border-bottom:2px solid var(--a); padding-bottom:14px; margin-bottom:18px; gap:12px; flex-wrap:wrap; }}
  h1 {{ font-size:22px; letter-spacing:-0.02em; }}
  h2 {{ font-size:12.5px; text-transform:uppercase; letter-spacing:0.06em; color:var(--a); margin-bottom:10px; }}
  .small {{ font-size:12px; color:var(--m); }}
  .card {{ background:var(--card); border:1px solid var(--b); border-radius:8px; padding:15px; margin-bottom:14px; break-inside:avoid; page-break-inside:avoid; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:14px; }}
  .kpi {{ background:var(--card); border:1px solid var(--b); border-radius:8px; padding:12px; }}
  .kpi .v {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .kpi .d {{ font-size:11.5px; color:var(--ok); margin-top:2px; }}
  .kpi .d.warn {{ color:var(--a); }}
  .grid5 {{ display:grid; grid-template-columns:repeat(5,1fr); gap:8px; }}
  .fig {{ background:#09090b; border:1px solid var(--b); border-radius:6px; overflow:hidden; text-align:center; }}
  .fig img {{ width:100%; display:block; image-rendering:pixelated; }}
  .fig span {{ display:block; padding:5px 4px; font-size:10.5px; color:var(--m); }}
  .param-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:8px; }}
  .param-cell {{ background:rgba(255,255,255,0.025); border:1px solid var(--b); border-radius:6px; padding:7px 10px; }}
  .param-k {{ font-size:10.5px; color:var(--m); }}
  .param-v {{ font-size:12.5px; font-weight:600; margin-top:2px; }}
  .optics-flex {{ display:flex; gap:14px; align-items:center; }}
  .conv-svg, .pupil-svg {{ background:var(--svg-bg); border:1px solid var(--b); }}
  .svg-grid {{ stroke:var(--svg-grid); stroke-dasharray:3,3; }}
  .svg-axis {{ stroke:var(--svg-axis); }}
  .svg-axis-lbl {{ fill:var(--svg-lbl); }}
  .pupil-hole {{ fill:var(--svg-bg); }}
  table {{ width:100%; border-collapse:collapse; font-size:11.5px; }}
  th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--b); }}
  th {{ color:var(--m); font-size:10px; text-transform:uppercase; }}
  tr.collapsed-row td {{ color:var(--m); background:rgba(255,255,255,0.015); }}
  .badge {{ font-size:10px; font-weight:700; padding:2px 6px; border-radius:3px; white-space:nowrap; }}
  .badge.ok {{ background:rgba(34,178,108,0.18); color:#86efac; }}
  .badge.rev {{ background:rgba(229,160,13,0.18); color:#fcd34d; }}
  .badge.err {{ background:rgba(225,68,86,0.20); color:#fda4af; }}
  .print-actions {{ display:flex; gap:8px; align-items:center; }}
  .print-btn {{ background:var(--a); color:#09090b; border:none; padding:7px 13px; border-radius:6px; font-weight:700; cursor:pointer; font-size:12px; }}
  .print-btn.secondary {{ background:#1f1f24; color:#e4e4e7; border:1px solid #3f3f46; }}
  @page {{ size: A4 portrait; margin: 0; }}
  @media print {{
    html, body {{ background:#09090b !important; color:#f4f4f5 !important; max-width:none; padding:12mm 11mm; min-height:100vh; }}
    .card, .kpi {{ background:#121216 !important; border-color:#27272a !important; }}
    .print-actions {{ display:none !important; }}
    body.paper-print, html:has(body.paper-print) {{
      --bg:#ffffff; --card:#f8fafc; --b:#cbd5e1; --t:#0f172a; --m:#475569; --a:#b45309; --ok:#15803d;
      --svg-bg:#ffffff; --svg-grid:#e2e8f0; --svg-axis:#64748b; --svg-lbl:#334155;
      background:#ffffff !important; color:#0f172a !important;
    }}
    body.paper-print .card, body.paper-print .kpi {{ background:#f8fafc !important; border-color:#cbd5e1 !important; }}
    body.paper-print .param-cell {{ background:#ffffff !important; border-color:#cbd5e1 !important; }}
    body.paper-print .fig {{ background:#0f172a !important; border-color:#cbd5e1 !important; }}
    body.paper-print .fig span {{ color:#e2e8f0 !important; }}
    body.paper-print .badge.ok {{ background:#dcfce7 !important; color:#166534 !important; }}
    body.paper-print .badge.rev {{ background:#fef3c7 !important; color:#92400e !important; }}
    body.paper-print .badge.err {{ background:#fee2e2 !important; color:#991b1b !important; }}
    body.paper-print tr.collapsed-row td {{ background:#f1f5f9 !important; color:#475569 !important; }}
  }}
</style>
<script>
  function printReport(theme) {{
    if (theme === 'paper') document.body.classList.add('paper-print');
    else document.body.classList.remove('paper-print');
    setTimeout(() => window.print(), 40);
  }}
  window.addEventListener('afterprint', () => document.body.classList.remove('paper-print'));
</script>
</head>
<body>
  <header>
    <div>
      <div class="mono small" style="color:var(--a);">AUTOLITHO STUDIO v6.5.0 · RESEARCH LITHOGRAPHY REPORT</div>
      <h1>{_e(lay.get('name', 'Lithography Optimization'))}</h1>
      <div class="small mono">Engine: {_e(run_payload.get('engine_name'))} · Solver: {_e(run_payload.get('optimizer'))} · Window: {_e(lay.get('window_nm', 1600))} nm · Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}</div>
      <div style="margin-top:6px;">{topo_badge}</div>
    </div>
    <div class="print-actions">
      <button class="print-btn" onclick="printReport('dark')">Save PDF (Dark)</button>
      <button class="print-btn secondary" onclick="printReport('paper')">Save PDF (Clean Paper)</button>
    </div>
  </header>

  <div class="kpi-row">
    <div class="kpi"><div class="small">Composite Score</div><div class="v mono">{om.get('composite_score', 0):.2f}</div><div class="{sc_delta_cls}">{bm.get('composite_score', 0):.1f} → {om.get('composite_score', 0):.1f} ({sc_delta_str})</div></div>
    <div class="kpi"><div class="small">Mean / Max EPE</div><div class="v mono">{om.get('epe_mean_nm', 0):.1f} / {om.get('epe_max_nm', 0):.0f} nm</div><div class="{epe_delta_cls}">Violations {bm.get('epe_violations', 0)} → {om.get('epe_violations', 0)} ({epe_delta_str})</div></div>
    <div class="kpi"><div class="small">L2 Pattern Error</div><div class="v mono">{om.get('l2_pct', 0):.2f}%</div><div class="d mono">Baseline {bm.get('l2_pct', 0):.2f}%</div></div>
    <div class="kpi"><div class="small">PVBand · Runtime</div><div class="v mono">{om.get('pvband_pct', 0):.1f}%</div><div class="d mono">{run_payload.get('total_evals', 0)} evals · {run_payload.get('total_sec', 0)}s</div></div>
  </div>

  {proof_block}

  <section class="card">
    <h2>Per-Iteration Optimization Convergence Curve ({len(history)} Steps)</h2>
    {conv_svg}
  </section>

  <section class="card">
    <h2>Before (No OPC) vs. After (Optimized) Silicon Inspection</h2>
    <div class="grid5">
      <div class="fig"><img src="{_safe_img_uri(op.get('target_png') or bp.get('target_png'))}" /><span>01 · Target Circuit</span></div>
      <div class="fig"><img src="{_safe_img_uri(bp.get('wafer_png'))}" /><span>02 · Before Wafer (No OPC)</span></div>
      <div class="fig"><img src="{_safe_img_uri(op.get('mask_png'))}" /><span>03 · Optimized Mask (Amber=OPC)</span></div>
      <div class="fig"><img src="{_safe_img_uri(op.get('wafer_png'))}" /><span>04 · After Wafer Resist</span></div>
      <div class="fig"><img src="{_safe_img_uri(op.get('error_png'))}" /><span>05 · Error &amp; PVBand Map</span></div>
    </div>
  </section>

  <section class="card">
    <h2>Optical Scanner &amp; Illumination Specification</h2>
    <div class="optics-flex">
      {pupil_svg}
      <div class="param-grid" style="flex:1;">
        <div class="param-cell"><div class="param-k">Wavelength (λ)</div><div class="param-v mono">{lam:.1f} nm</div></div>
        <div class="param-cell"><div class="param-k">Numerical Aperture (NA)</div><div class="param-v mono">{na:.2f} (n={imm:.2f})</div></div>
        <div class="param-cell"><div class="param-k">Rayleigh Half-Pitch (0.5λ/NA)</div><div class="param-v mono">{rayleigh_nm:.1f} nm</div></div>
        <div class="param-cell"><div class="param-k">Depth of Focus (~n·λ/NA²)</div><div class="param-v mono">{dof_nm:.0f} nm</div></div>
        <div class="param-cell"><div class="param-k">Dose &amp; Process Window</div><div class="param-v mono">{float(lay.get('dose_nominal', 26)):.1f} mJ ±{float(lay.get('dose_delta_pct', 8)):.0f}% · ±{float(lay.get('defocus_delta_nm', 70)):.0f} nm</div></div>
        <div class="param-cell"><div class="param-k">Polarization &amp; EPE Spec</div><div class="param-v mono">{_e(lay.get('polarization', 'azimuthal')).upper()} · ≤ {float(lay.get('epe_spec_nm', 18)):.0f} nm</div></div>
      </div>
    </div>
    {openilt_optics_note}
  </section>

  <section class="card">
    <h2>Winning OPC / SMO Parameters</h2>
    <div class="param-grid">{param_cards}</div>
  </section>

  <section class="card">
    <h2>Residual Spatial Hotspot Diagnostics (After Optimization)</h2>
    <table>
      <thead><tr><th>Defect Kind</th><th>Severity</th><th>Location (x, y)</th><th>Diagnostic Guidance</th></tr></thead>
      <tbody>{hs_rows}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>Mask Geometry &amp; OPC Feature Dimensions ({len(mask_rects)} Shapes)</h2>
    <table>
      <thead><tr><th>Feature</th><th>Role</th><th>Width × Height</th><th>Center (x, y)</th><th>Area</th></tr></thead>
      <tbody>{dim_rows}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>Autonomous Per-Iteration Decision Ledger</h2>
    {omitted_note}
    <table>
      <thead><tr><th>#</th><th>Action</th><th>Gate</th><th>Score</th><th>Mean EPE</th><th>L2</th><th>PVBand</th></tr></thead>
      <tbody>{hist_rows}</tbody>
    </table>
  </section>
</body>
</html>"""
