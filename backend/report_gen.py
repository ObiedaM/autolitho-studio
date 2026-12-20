"""Self-contained HTML/PDF-printable Engineering Lab Report generator for AutoLitho Studio."""

from __future__ import annotations

import html
import time
from typing import Any, Dict


def render_html_report(run_payload: Dict[str, Any]) -> str:
    """Produce a crisp, single-file HTML report with embedded Base64 Before/After silicon renders."""
    lay = run_payload.get("layout", {})
    bm = run_payload.get("baseline_metrics", {})
    om = run_payload.get("best_metrics", {})
    bp = run_payload.get("baseline_panels", {})
    op = run_payload.get("best_panels", {})
    recipe = run_payload.get("best_recipe", {})
    history = run_payload.get("history", [])
    proof = run_payload.get("server_proof") or {}

    def _e(val: Any) -> str:
        return html.escape(str(val))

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

    hist_rows = "".join(
        f"<tr>"
        f"<td class='mono'>{i}</td>"
        f"<td>{_e(s.get('action', ''))}</td>"
        f"<td><span class='badge {'ok' if s.get('accepted') else 'rev'}'>{'KEPT' if s.get('accepted') else 'REVERTED'}</span></td>"
        f"<td class='mono'>{s.get('metrics', {}).get('composite_score', 0):.2f}</td>"
        f"<td class='mono'>{s.get('metrics', {}).get('epe_mean_nm', 0):.1f} nm</td>"
        f"<td class='mono'>{s.get('metrics', {}).get('l2_pct', 0):.2f}%</td>"
        f"<td class='mono'>{s.get('metrics', {}).get('pvband_pct', 0):.1f}%</td>"
        f"</tr>"
        for i, s in enumerate(history)
    )

    proof_block = ""
    if proof:
        pid_val = proof.get("linux_pid") or proof.get("pid") or "?"
        lic_val = proof.get("checked_out_licenses") or proof.get("licenses") or []
        proof_block = f"""
        <section class="card">
          <h2>Server Execution Proof (Zero-Mock Telemetry)</h2>
          <p class="mono small">Host: {_e(proof.get('host'))} · Linux PID: {_e(pid_val)} · S-Litho Version: {_e(proof.get('slitho_version'))} · Checked-out Licenses: {_e(', '.join(lic_val) or 'Standard Session')}</p>
        </section>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>AutoLitho Lab Report — {_e(lay.get('name', 'Run'))}</title>
<style>
  :root {{ --bg:#09090b; --card:#121216; --b:#27272a; --t:#f4f4f5; --m:#a1a1aa; --a:#e5a00d; --ok:#22b26c; --err:#e14456; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:"Segoe UI",system-ui,sans-serif; background:var(--bg); color:var(--t); padding:28px; max-width:1120px; margin:0 auto; line-height:1.5; }}
  .mono {{ font-family:"Consolas","JetBrains Mono",monospace; font-variant-numeric:tabular-nums; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; border-bottom:2px solid var(--a); padding-bottom:14px; margin-bottom:20px; }}
  h1 {{ font-size:24px; letter-spacing:-0.02em; }}
  h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:0.06em; color:var(--a); margin-bottom:10px; }}
  .small {{ font-size:12px; color:var(--m); }}
  .card {{ background:var(--card); border:1px solid var(--b); border-radius:8px; padding:16px; margin-bottom:14px; break-inside:avoid; page-break-inside:avoid; }}
  .param-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:8px; }}
  .param-cell {{ background:rgba(255,255,255,0.02); border:1px solid var(--b); border-radius:6px; padding:7px 10px; }}
  .param-k {{ font-size:10.5px; color:var(--m); }}
  .param-v {{ font-size:12.5px; font-weight:600; margin-top:2px; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--b); border-radius:8px; padding:12px; }}
  .kpi .v {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .kpi .d {{ font-size:11.5px; color:var(--ok); margin-top:2px; }}
  .grid4 {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }}
  .fig {{ background:#09090b; border:1px solid var(--b); border-radius:6px; overflow:hidden; text-align:center; }}
  .fig img {{ width:100%; display:block; image-rendering:pixelated; }}
  .fig span {{ display:block; padding:5px; font-size:11px; color:var(--m); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--b); }}
  th {{ color:var(--m); font-size:10.5px; text-transform:uppercase; }}
  .badge {{ font-size:10px; font-weight:700; padding:2px 6px; border-radius:3px; }}
  .badge.ok {{ background:rgba(34,178,108,0.18); color:#86efac; }}
  .badge.rev {{ background:rgba(229,160,13,0.18); color:#fcd34d; }}
  .print-btn {{ background:var(--a); color:#09090b; border:none; padding:7px 14px; border-radius:6px; font-weight:700; cursor:pointer; }}
  @media print {{
    body {{ background:#ffffff; color:#111827; padding:10px; }}
    .card, .kpi, .param-cell {{ background:#f9fafb; border-color:#d1d5db; }}
    .print-btn {{ display:none; }}
  }}
</style>
</head>
<body>
  <header>
    <div>
      <div class="mono small" style="color:var(--a);">AUTOLITHO STUDIO v6.2 · COMPUTATIONAL LITHOGRAPHY REPORT</div>
      <h1>{_e(lay.get('name', 'Lithography Optimization'))}</h1>
      <div class="small mono">Engine: {_e(run_payload.get('engine_name'))} · Solver: {_e(run_payload.get('optimizer'))} · Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}</div>
    </div>
    <button class="print-btn" onclick="window.print()">Print / Save PDF</button>
  </header>

  <div class="kpi-row">
    <div class="kpi"><div class="small">Composite Score</div><div class="v mono">{om.get('composite_score', 0):.2f}</div><div class="d mono">{bm.get('composite_score', 0):.1f} → {om.get('composite_score', 0):.1f} (−{run_payload.get('improvement_pct', 0)}%)</div></div>
    <div class="kpi"><div class="small">Mean / Max EPE</div><div class="v mono">{om.get('epe_mean_nm', 0):.1f} / {om.get('epe_max_nm', 0):.0f} nm</div><div class="d mono">Violations {bm.get('epe_violations', 0)} → {om.get('epe_violations', 0)} (−{run_payload.get('epe_reduction_pct', 0)}%)</div></div>
    <div class="kpi"><div class="small">L2 Pattern Error</div><div class="v mono">{om.get('l2_pct', 0):.2f}%</div><div class="d mono">Baseline {bm.get('l2_pct', 0):.2f}%</div></div>
    <div class="kpi"><div class="small">PVBand · Runtime</div><div class="v mono">{om.get('pvband_pct', 0):.1f}%</div><div class="d mono">{run_payload.get('total_evals', 0)} evals · {run_payload.get('total_sec', 0)}s</div></div>
  </div>

  {proof_block}

  <section class="card">
    <h2>Before (No OPC) vs. After (Optimized) Silicon Inspection</h2>
    <div class="grid4">
      <div class="fig"><img src="{bp.get('wafer_png', '')}" /><span>Before · Uncorrected Wafer</span></div>
      <div class="fig"><img src="{op.get('mask_png', '')}" /><span>Optimized Photomask (Amber=OPC)</span></div>
      <div class="fig"><img src="{op.get('wafer_png', '')}" /><span>After · Optimized Wafer Resist</span></div>
      <div class="fig"><img src="{op.get('error_png', '')}" /><span>After · Error &amp; PVBand Map</span></div>
    </div>
  </section>

  <section class="card">
    <h2>Winning OPC / SMO Parameters</h2>
    <div class="param-grid">{param_cards}</div>
  </section>

  <section class="card">
    <h2>Autonomous Decision Ledger</h2>
    <table>
      <thead><tr><th>#</th><th>Action</th><th>Gate</th><th>Score</th><th>Mean EPE</th><th>L2</th><th>PVBand</th></tr></thead>
      <tbody>{hist_rows}</tbody>
    </table>
  </section>
</body>
</html>"""
