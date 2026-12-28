"""Agentic AI & Recursive Self-Improvement Controller for Computational Lithography.

Implements:
1. Persistent Playbook & Generation Archive (data/playbook.json):
   Stores promoted OPC recipe priors per layout topology AND evolved optimizer meta-parameters.
2. Closed-Loop Per-Layout Agent:
   Diagnoses real spatial failure hotspots (corner rounding, line-end pullback, inner bridging,
   CD bias, defocus PVBand), proposes structured recipe mutations (via Gemini API when
   GEMINI_API_KEY is configured, or via an explainable physics-diagnostic policy offline),
   verifies against real Synopsys S-Litho or Local Optical Engine, and enforces strict monotonic keep/revert.
3. True Recursive Self-Improvement (Gen 0 -> Gen N):
   Evaluates across a multi-layout benchmark suite, analyzes aggregate weaknesses, mutates
   the agent's own policy & priors, and promotes a new generation ONLY when benchmark-wide
   average composite score strictly improves.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import numpy as np

from ..engines.local_physics import LocalOpticalEngine, SimOutput
from ..engines.slitho_ssh import SLithoSSHEngine
from ..layouts.library import BENCHMARK_LAYOUTS, LayoutSpec, get_layout
from ..live_console import console_bus
from ..metrics import safe_pct_reduction
from ..optimizers.opc_recipe import OPCRecipe, PARAM_BOUNDS, PARAM_NAMES, apply_opc_recipe
from ..optimizers.solvers import (
    OptimizationResult,
    OptimizationStep,
    run_adaptive_opc,
    run_gradient_ilt,
    run_gwo_opc,
)

EngineType = Union[LocalOpticalEngine, SLithoSSHEngine]

DEFAULT_POLICY: Dict[str, Any] = {
    "generation": 0,
    "serif_gain": 1.0,
    "hammerhead_gain": 1.0,
    "mousebite_gain": 1.0,
    "bias_gain": 0.65,
    "sraf_gain": 1.0,
    "pv_loss_weight": 0.50,
    "ilt_lr": 0.35,
    "ilt_curv_weight": 0.02,
    "preferred_solver": "adaptive_opc",
}


class PlaybookStore:
    """Thread-safe JSON persistence for learned recipes and recursive self-improvement generations."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.save(self._empty_state())

    @staticmethod
    def _empty_state() -> Dict[str, Any]:
        return {
            "champion_generation": 0,
            "active_policy": dict(DEFAULT_POLICY),
            "recipes_by_layout": {},
            "generations": [],
            "failed_hypotheses": [],
            "total_simulations": 0,
        }

    def load(self) -> Dict[str, Any]:
        with self._lock:
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                state = self._empty_state()
                self.save(state)
                return state

    def save(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(state, indent=2)
            tmp = self.path.with_suffix(".json.tmp")
            try:
                tmp.write_text(payload, encoding="utf-8")
                tmp.replace(self.path)
            except OSError:
                self.path.write_text(payload, encoding="utf-8")

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            state = self._empty_state()
            self.save(state)
            return state

    @staticmethod
    def _optics_sig(layout: Optional[LayoutSpec]) -> str:
        if layout is None:
            return ""
        return (
            f"{round(float(layout.wavelength_nm))}nm_"
            f"na{round(float(layout.na), 2)}_"
            f"{(layout.source_type or 'conventional').lower()}_"
            f"w{int(round(float(layout.window_nm)))}"
        )

    @staticmethod
    def _is_trivial_recipe(recipe: Dict[str, Any]) -> bool:
        if not isinstance(recipe, dict) or "edge_bias_nm" not in recipe:
            return True
        return not any(
            abs(float(recipe.get(k, 0.0) or 0.0)) > 1e-3
            for k in ("edge_bias_nm", "serif_size_nm", "hammerhead_ext_nm", "mousebite_size_nm", "sraf_width_nm")
        )

    def get_layout_prior(self, layout_id: str, layout: Optional[LayoutSpec] = None) -> Optional[OPCRecipe]:
        with self._lock:
            state = self.load()
            recipes = state.get("recipes_by_layout", {})
            sig = self._optics_sig(layout)
            entry = None
            if sig:
                scoped = recipes.get(f"{layout_id}__{sig}")
                if scoped and "recipe" in scoped:
                    entry = scoped
            if entry is None:
                cand = recipes.get(layout_id)
                if cand and "recipe" in cand:
                    cand_sig = cand.get("optics_sig", "")
                    # Ignore legacy entries saved under mismatched optics (e.g., 405nm prior applied to 193i)
                    if not sig or (cand_sig and cand_sig == sig):
                        entry = cand
            if not entry or self._is_trivial_recipe(entry.get("recipe", {})):
                return None
            return OPCRecipe.from_dict(entry["recipe"])

    def record_layout_champion(
        self,
        layout_id: str,
        recipe: Dict[str, Any],
        score: float,
        epe_mean_nm: float,
        l2_pct: float,
        pvband_pct: float,
        engine_name: str,
        evals_added: int = 0,
        layout: Optional[LayoutSpec] = None,
    ) -> bool:
        with self._lock:
            state = self.load()
            state["total_simulations"] = int(state.get("total_simulations", 0)) + int(evals_added)
            if self._is_trivial_recipe(recipe):
                self.save(state)
                return False
            sig = self._optics_sig(layout)
            key = f"{layout_id}__{sig}" if sig else layout_id
            recipes = state.setdefault("recipes_by_layout", {})
            existing = recipes.get(key)
            promoted = False
            if (existing is None) or (score < float(existing.get("score", 1e9)) - 1e-3):
                rec_entry = {
                    "recipe": recipe,
                    "score": round(score, 3),
                    "epe_mean_nm": round(epe_mean_nm, 2),
                    "l2_pct": round(l2_pct, 3),
                    "pvband_pct": round(pvband_pct, 3),
                    "engine": engine_name,
                    "optics_sig": sig,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                recipes[key] = rec_entry
                if sig:
                    # Also keep base key refreshed when it matches or was stale/trivial
                    base_existing = recipes.get(layout_id)
                    if (
                        base_existing is None
                        or self._is_trivial_recipe(base_existing.get("recipe", {}))
                        or (score < float(base_existing.get("score", 1e9)) - 1e-3)
                    ):
                        recipes[layout_id] = rec_entry
                promoted = True
            self.save(state)
            return promoted


_RUNTIME_GEMINI_KEY: str = ""


def set_runtime_gemini_key(api_key: str) -> bool:
    """Store Gemini API key strictly in RAM for LLM-backed agentic reasoning (never persisted to disk)."""
    global _RUNTIME_GEMINI_KEY
    _RUNTIME_GEMINI_KEY = (api_key or "").strip()
    return bool(get_active_gemini_key())


def get_active_gemini_key() -> str:
    return _RUNTIME_GEMINI_KEY or os.environ.get("GEMINI_API_KEY", "").strip()


def _try_gemini_recipe_proposal(
    layout: LayoutSpec,
    current_recipe: OPCRecipe,
    current_metrics: Dict[str, Any],
    history_summary: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Optional Gemini API reasoning step if GEMINI_API_KEY is present in RAM or environment."""
    api_key = get_active_gemini_key()
    if not api_key:
        return None
    try:
        import httpx

        prompt = (
            "You are a computational lithography OPC agent optimizing a photomask.\n"
            f"Layout: {layout.name} ({layout.description})\n"
            f"Current OPC recipe (nm): {json.dumps(current_recipe.to_dict())}\n"
            f"Current simulation metrics: {json.dumps(current_metrics)}\n"
            f"Recent steps: {json.dumps(history_summary[-4:])}\n"
            f"Parameter bounds: {json.dumps(PARAM_BOUNDS)}\n"
            "Return ONLY valid JSON with keys: 'reasoning' (1 concise sentence) and 'recipe' "
            "(object with updated numeric values for the OPC parameters to reduce composite_score, EPE, and PVBand)."
        )
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        resp = httpx.post(
            url,
            headers={"x-goog-api-key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
            },
            timeout=15.0,
        )
        if resp.status_code != 200:
            return None
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("recipe"), dict):
            return parsed
    except Exception:
        return None
    return None


class SelfImprovingLithoAgent:
    """Orchestrates Autonomous OPC/ILT Optimization and Multi-Generation Self-Improvement."""

    def __init__(self, playbook: PlaybookStore):
        self.playbook = playbook

    def _propose_diagnostic_mutations(
        self,
        layout: LayoutSpec,
        recipe: OPCRecipe,
        sim: SimOutput,
        policy: Dict[str, Any],
        step_scale: float,
    ) -> List[tuple[str, str, OPCRecipe]]:
        """Generate explainable, policy-scaled candidate fixes scaled to layout CD (supports both 193i & 405nm)."""
        cur = recipe.to_dict()
        m = sim.metrics
        proposals: List[tuple[str, str, OPCRecipe]] = []
        main_rects = [r for r in layout.rects if r.polarity > 0]
        min_cd = min((min(r.width, r.height) for r in main_rects), default=400.0)
        sc = max(0.22, min(1.0, min_cd / 400.0))

        # Proposal 1: Primary multi-hotspot counter-action scaled by evolved policy gains & feature CD
        d1 = dict(cur)
        notes = []
        for h in m.hotspots:
            if h.kind == "BRIDGING_SHORT":
                d1["edge_bias_nm"] = float(np.clip(d1["edge_bias_nm"] - 18.0 * sc * step_scale, -85.0 * sc, 115.0 * sc))
                d1["serif_size_nm"] = max(0.0, d1["serif_size_nm"] - 35.0 * sc * step_scale)
                d1["serif_offset_nm"] = max(-30.0 * sc, d1["serif_offset_nm"] - 15.0 * sc * step_scale)
                notes.append("Bridging short -> pull back bias & serifs")
            elif h.kind == "PINCHING_OPEN":
                d1["edge_bias_nm"] = float(np.clip(d1["edge_bias_nm"] + 20.0 * sc * step_scale, -85.0 * sc, 115.0 * sc))
                d1["mousebite_size_nm"] = max(0.0, d1["mousebite_size_nm"] - 35.0 * sc * step_scale)
                notes.append("Pinching open -> boost bias & relieve mousebite")
            elif h.kind == "SRAF_PRINTING":
                d1["sraf_width_nm"] = max(0.0, d1["sraf_width_nm"] - 25.0 * sc * step_scale)
                d1["sraf_shift_nm"] = float(np.clip(d1["sraf_shift_nm"] + 25.0 * sc * step_scale, -110.0 * sc, 150.0 * sc))
                notes.append("SRAF printed -> shrink SRAF & shift outward")
            elif h.kind == "CORNER_ROUNDING" and layout.outer_corners:
                delta = 42.0 * sc * float(policy.get("serif_gain", 1.0)) * step_scale
                d1["serif_size_nm"] = min(275.0 * sc, max(115.0 * sc, d1["serif_size_nm"] + delta))
                d1["serif_offset_nm"] = min(115.0 * sc, d1["serif_offset_nm"] + 16.0 * sc * step_scale)
                notes.append(f"Corner rounding ({h.error_nm:.0f}nm) -> serif +{delta:.0f}nm")
            elif h.kind == "LINE_END_PULLBACK" and layout.line_ends:
                delta = 38.0 * sc * float(policy.get("hammerhead_gain", 1.0)) * step_scale
                d1["hammerhead_ext_nm"] = min(215.0 * sc, max(55.0 * sc, d1["hammerhead_ext_nm"] + delta))
                d1["hammerhead_flare_nm"] = min(145.0 * sc, max(25.0 * sc, d1["hammerhead_flare_nm"] + 22.0 * sc * step_scale))
                notes.append(f"Pullback ({h.error_nm:.0f}nm) -> hammerhead +{delta:.0f}nm")
            elif h.kind == "INNER_BRIDGING" and layout.inner_corners:
                delta = 45.0 * sc * float(policy.get("mousebite_gain", 1.0)) * step_scale
                d1["mousebite_size_nm"] = min(235.0 * sc, max(85.0 * sc, d1["mousebite_size_nm"] + delta))
                d1["mousebite_offset_nm"] = min(90.0 * sc, d1["mousebite_offset_nm"] + 12.0 * sc * step_scale)
                notes.append(f"Inner bridging ({h.error_nm:.0f}nm) -> mousebite +{delta:.0f}nm")
            elif h.kind == "CD_BIAS":
                delta = -float(policy.get("bias_gain", 0.65)) * m.cd_bias_nm * step_scale
                d1["edge_bias_nm"] = float(np.clip(d1["edge_bias_nm"] + delta, -85.0 * sc, 115.0 * sc))
                notes.append(f"CD bias ({m.cd_bias_nm:+.0f}nm) -> mask bias {delta:+.0f}nm")
            elif h.kind == "HIGH_PVBAND" and layout.sraf_slots:
                sw = min(140.0 * sc, max(75.0 * sc, d1["sraf_width_nm"] + 28.0 * sc * float(policy.get("sraf_gain", 1.0)) * step_scale))
                d1["sraf_width_nm"] = sw
                notes.append(f"PVBand ({m.pvband_pct:.1f}%) -> SRAF {sw:.0f}nm")

        if not notes:
            d1["serif_size_nm"] = min(260.0 * sc, d1["serif_size_nm"] + 20.0 * sc * step_scale)
            notes.append("Fine polish on corner serifs")
        proposals.append(("Primary Hotspot Repair", "; ".join(notes[:3]), OPCRecipe.from_dict(d1)))

        # Proposal 2: Aggressive CD-bias neutralization + balanced corners
        d2 = dict(cur)
        bias_fix = -0.85 * m.cd_bias_nm * step_scale
        d2["edge_bias_nm"] = float(np.clip(cur["edge_bias_nm"] + bias_fix, -85.0 * sc, 115.0 * sc))
        if layout.outer_corners:
            d2["serif_size_nm"] = min(270.0 * sc, max(130.0 * sc, cur["serif_size_nm"] + 28.0 * sc * step_scale))
            d2["serif_offset_nm"] = min(115.0 * sc, cur["serif_offset_nm"] + 18.0 * sc * step_scale)
        if layout.line_ends:
            d2["hammerhead_ext_nm"] = min(215.0 * sc, max(60.0 * sc, cur["hammerhead_ext_nm"] + 28.0 * sc * step_scale))
        proposals.append(("CD + Corner Joint Compensation", f"Neutralize CD bias ({bias_fix:+.0f}nm) with corner assist", OPCRecipe.from_dict(d2)))

        # Proposal 3: Process-window SRAF / Inner-relief exploration
        d3 = dict(cur)
        if layout.sraf_slots:
            d3["sraf_width_nm"] = (95.0 * sc) if cur["sraf_width_nm"] < (30.0 * sc) else min(140.0 * sc, cur["sraf_width_nm"] + 18.0 * sc * step_scale)
            d3["sraf_shift_nm"] = float(np.clip(cur["sraf_shift_nm"] + 28.0 * sc * step_scale, -110.0 * sc, 150.0 * sc))
            proposals.append(("SRAF Process-Window Stabilization", "Add/shift sub-resolution assist bars to tighten PVBand", OPCRecipe.from_dict(d3)))
        elif layout.inner_corners:
            d3["mousebite_size_nm"] = min(235.0 * sc, max(100.0 * sc, cur["mousebite_size_nm"] + 40.0 * sc * step_scale))
            proposals.append(("Inner-Corner Mousebite Relief", "Expand clear cutout at concave vertex", OPCRecipe.from_dict(d3)))

        # Proposal 4: Anti-overcorrection / MRC pruning check
        d4 = dict(cur)
        d4["edge_bias_nm"] = float(np.clip(cur["edge_bias_nm"] - 16.0 * sc * step_scale, -85.0 * sc, 115.0 * sc))
        d4["serif_size_nm"] = max(0.0, cur["serif_size_nm"] - 22.0 * sc * step_scale)
        proposals.append(("Over-Correction Guard", "Back off bias/serif slightly to test for overshoot", OPCRecipe.from_dict(d4)))

        return proposals

    def run_agentic_loop(
        self,
        layout: LayoutSpec,
        engine: EngineType,
        iterations: int = 6,
        use_playbook: bool = True,
        use_llm: bool = True,
        on_progress: Optional[Callable[[OptimizationStep], None]] = None,
        cancel_event: Optional[Any] = None,
        policy_override: Optional[Dict[str, Any]] = None,
    ) -> OptimizationResult:
        """Full closed-loop Agentic OPC optimization (Diagnose -> Plan -> Simulate -> Keep/Revert -> Learn)."""
        t0 = time.time()
        state = self.playbook.load()
        policy = dict(policy_override) if policy_override is not None else state.get("active_policy", dict(DEFAULT_POLICY))

        # Evaluate raw baseline + playbook prior (if any) in ONE batch!
        prior = self.playbook.get_layout_prior(layout.id, layout=layout) if use_playbook else None
        init_recipes = [OPCRecipe()] + ([prior] if prior is not None else [])
        init_rects = [apply_opc_recipe(layout, r) for r in init_recipes]

        if isinstance(engine, SLithoSSHEngine):
            init_outs = engine.evaluate_batch(layout, init_rects)
        else:
            init_outs = [engine.evaluate_rects(layout, rr) for rr in init_rects]

        baseline = init_outs[0]
        best_out = baseline
        best_recipe = OPCRecipe()
        total_evals = len(init_outs)

        history: List[OptimizationStep] = [
            OptimizationStep(
                step=0,
                action="Baseline Verification (Raw Target Mask)",
                diagnosis=(
                    "Detected: " + ", ".join(f"{h.kind} ({h.error_nm:.0f}nm)" for h in baseline.metrics.hotspots[:3])
                    if baseline.metrics.hotspots else "No severe hotspots"
                ),
                accepted=True,
                recipe=best_recipe.to_dict(),
                metrics=baseline.metrics.to_dict(),
            )
        ]
        def _notify(step_obj: OptimizationStep, sim_obj: SimOutput) -> None:
            console_bus.emit(
                "AGENT",
                f"{step_obj.action} | {'KEPT' if step_obj.accepted else 'REVERTED'} | "
                f"Score={step_obj.metrics['composite_score']:.2f} EPE={step_obj.metrics['epe_mean_nm']:.1f}nm L2={step_obj.metrics['l2_pct']:.2f}%",
                level="ok" if step_obj.accepted else "warn",
            )
            if on_progress is None:
                return
            try:
                on_progress(step_obj, sim_obj)
            except TypeError:
                on_progress(step_obj)

        _notify(history[0], baseline)

        if prior is not None and len(init_outs) > 1:
            p_out = init_outs[1]
            acc = p_out.metrics.composite_score < best_out.metrics.composite_score
            if acc:
                best_out = p_out
                best_recipe = prior
            st_p = OptimizationStep(
                step=len(history),
                action=f"Playbook Warm-Start (Gen {state.get('champion_generation', 0)} Memory)",
                diagnosis=(
                    f"KEPT learned recipe (score {baseline.metrics.composite_score:.1f} -> {p_out.metrics.composite_score:.1f})"
                    if acc else "Archived recipe did not beat baseline on current engine"
                ),
                accepted=acc,
                recipe=prior.to_dict(),
                metrics=p_out.metrics.to_dict(),
            )
            history.append(st_p)
            _notify(st_p, best_out if acc else p_out)

        step_scale = 1.0
        stale_rounds = 0
        for it in range(iterations):
            if cancel_event is not None and cancel_event.is_set():
                break
            proposals = self._propose_diagnostic_mutations(layout, best_recipe, best_out, policy, step_scale)

            # Optionally add Gemini LLM structured recipe proposal into the same simulation batch!
            if use_llm:
                llm_prop = _try_gemini_recipe_proposal(
                    layout,
                    best_recipe,
                    best_out.metrics.to_dict(),
                    [{"action": s.action, "accepted": s.accepted, "score": s.metrics["composite_score"]} for s in history],
                )
                if llm_prop is not None:
                    proposals.insert(0, (
                        "Gemini LLM Agent Proposal",
                        str(llm_prop.get("reasoning", "LLM-generated OPC mutation")),
                        OPCRecipe.from_dict(llm_prop["recipe"]),
                    ))

            rect_batch = [apply_opc_recipe(layout, rec) for _, _, rec in proposals]
            if isinstance(engine, SLithoSSHEngine):
                outs = engine.evaluate_batch(layout, rect_batch)
            else:
                outs = [engine.evaluate_rects(layout, rr) for rr in rect_batch]
            total_evals += len(outs)

            best_idx = int(np.argmin([o.metrics.composite_score for o in outs]))
            label, reason, win_rec = proposals[best_idx]
            win_out = outs[best_idx]

            accepted = win_out.metrics.composite_score < best_out.metrics.composite_score - 1e-3
            if accepted:
                delta_sc = best_out.metrics.composite_score - win_out.metrics.composite_score
                best_out = win_out
                best_recipe = win_rec
                stale_rounds = 0
                diag_txt = f"KEPT (-{delta_sc:.2f} score) | {reason}"
            else:
                step_scale *= 0.62
                stale_rounds += 1
                diag_txt = f"REVERTED ({win_out.metrics.composite_score:.2f} >= {best_out.metrics.composite_score:.2f}) | Narrowing search radius"

            st = OptimizationStep(
                step=len(history),
                action=f"Agent Round {it + 1}: {label}",
                diagnosis=diag_txt,
                accepted=accepted,
                recipe=win_rec.to_dict(),
                metrics=win_out.metrics.to_dict(),
            )
            history.append(st)
            _notify(st, best_out if accepted else win_out)

            if best_out.metrics.passed_spec and it >= 2:
                break
            if iterations > 12 and (stale_rounds >= 10 or step_scale < 0.012):
                console_bus.emit(
                    "AGENT",
                    f"Early-Stop: Converged at score {best_out.metrics.composite_score:.2f} after {stale_rounds} plateau rounds (saved {iterations - it - 1} redundant rounds).",
                    level="ok",
                )
                break

        # Promote winning recipe into long-term self-improvement playbook
        self.playbook.record_layout_champion(
            layout_id=layout.id,
            recipe=best_recipe.to_dict(),
            score=best_out.metrics.composite_score,
            epe_mean_nm=best_out.metrics.epe_mean_nm,
            l2_pct=best_out.metrics.l2_pct,
            pvband_pct=best_out.metrics.pvband_pct,
            engine_name=engine.name,
            evals_added=total_evals,
            layout=layout,
        )

        return OptimizationResult(
            layout_id=layout.id,
            optimizer="AutoLitho Agentic AI (Closed-Loop OPC)",
            engine_name=engine.name,
            baseline=baseline,
            best=best_out,
            best_recipe=best_recipe.to_dict(),
            history=history,
            total_evals=total_evals,
            total_sec=round(time.time() - t0, 3),
            improvement_pct=safe_pct_reduction(baseline.metrics.composite_score, best_out.metrics.composite_score),
            epe_reduction_pct=safe_pct_reduction(baseline.metrics.epe_mean_nm, best_out.metrics.epe_mean_nm),
            pvband_reduction_pct=safe_pct_reduction(baseline.metrics.pvband_pct, best_out.metrics.pvband_pct),
        )

    def run_recursive_self_improvement(
        self,
        engine: EngineType,
        layout_ids: Optional[List[str]] = None,
        num_generations: int = 4,
        iters_per_layout: int = 3,
        layout_resolver: Optional[Callable[[str], LayoutSpec]] = None,
    ) -> Dict[str, Any]:
        """True Recursive Self-Improvement Loop across a multi-layout benchmark suite.

        Each generation evaluates the active policy across all selected layouts, aggregates
        residual failure modes, mutates the agent's own policy parameters (diagnostic gains &
        meta-strategy), benchmarks the mutated policy, and ONLY promotes it if average
        composite score strictly improves across the benchmark suite.
        """
        t0 = time.time()
        ids = layout_ids or ["isolated_bar", "h_bar_pullback", "l_bend_elbow", "contact_array_2x2"]
        resolver = layout_resolver or get_layout
        layouts = [resolver(lid) for lid in ids]
        state = self.playbook.load()
        champion_policy = dict(state.get("active_policy", DEFAULT_POLICY))
        rng = np.random.default_rng(int(time.time()) % 100000)

        def _evaluate_policy(pol: Dict[str, Any], use_priors: bool) -> Dict[str, Any]:
            per_layout: Dict[str, Any] = {}
            scores, epes, l2s, pvbs, base_scores = [], [], [], [], []
            passed = 0
            eval_count = 0

            for lay in layouts:
                # Pass candidate policy in-memory without mutating playbook.json mid-evaluation
                res = self.run_agentic_loop(
                    lay, engine,
                    iterations=iters_per_layout,
                    use_playbook=use_priors,
                    use_llm=False,
                    policy_override=pol,
                )
                eval_count += res.total_evals

                bm = res.best.metrics
                base_scores.append(res.baseline.metrics.composite_score)
                scores.append(bm.composite_score)
                epes.append(bm.epe_mean_nm)
                l2s.append(bm.l2_pct)
                pvbs.append(bm.pvband_pct)
                if bm.passed_spec:
                    passed += 1

                per_layout[lay.id] = {
                    "layout_name": lay.name,
                    "baseline_score": res.baseline.metrics.composite_score,
                    "best_score": bm.composite_score,
                    "epe_mean_nm": bm.epe_mean_nm,
                    "l2_pct": bm.l2_pct,
                    "pvband_pct": bm.pvband_pct,
                    "improvement_pct": res.improvement_pct,
                    "top_hotspot": bm.hotspots[0].kind if bm.hotspots else "NONE",
                    "best_recipe": res.best_recipe,
                }

            return {
                "avg_baseline_score": round(float(np.mean(base_scores)), 3),
                "avg_score": round(float(np.mean(scores)), 3),
                "avg_epe_nm": round(float(np.mean(epes)), 2),
                "avg_l2_pct": round(float(np.mean(l2s)), 3),
                "avg_pvband_pct": round(float(np.mean(pvbs)), 3),
                "pass_rate_pct": round(100.0 * passed / max(len(layouts), 1), 1),
                "evals": eval_count,
                "per_layout": per_layout,
            }

        gen_log: List[Dict[str, Any]] = []
        # Generation 0: Benchmark current champion policy
        gen0_num = int(state.get("champion_generation", 0))
        eval0 = _evaluate_policy(champion_policy, use_priors=(gen0_num > 0))
        best_avg_score = eval0["avg_score"]

        gen0_entry = {
            "generation": gen0_num,
            "timestamp": time.strftime("%H:%M:%S"),
            "engine": engine.name,
            "mutation": "Baseline Champion Policy" if gen0_num > 0 else "Gen 0 Initial Unlearned Policy",
            "promoted": True,
            "policy": dict(champion_policy),
            **eval0,
        }
        gen_log.append(gen0_entry)
        with self.playbook._lock:
            fresh = self.playbook.load()
            fresh.setdefault("generations", []).append(gen0_entry)
            self.playbook.save(fresh)

        # Generations 1..N: Diagnose suite-wide weaknesses -> mutate policy -> keep/revert
        for g in range(1, num_generations + 1):
            # Aggregate remaining hotspots across the benchmark suite
            hotspot_counts: Dict[str, int] = {}
            for info in eval0["per_layout"].values():
                hs = info["top_hotspot"]
                if hs != "NONE":
                    hotspot_counts[hs] = hotspot_counts.get(hs, 0) + 1

            cand_policy = dict(champion_policy)
            cand_policy["generation"] = gen0_num + g
            mutations: List[str] = []

            if hotspot_counts.get("CORNER_ROUNDING", 0) > 0:
                delta = float(rng.uniform(0.15, 0.35))
                cand_policy["serif_gain"] = round(min(2.2, cand_policy["serif_gain"] + delta), 2)
                mutations.append(f"serif_gain->{cand_policy['serif_gain']}")
            if hotspot_counts.get("LINE_END_PULLBACK", 0) > 0:
                delta = float(rng.uniform(0.15, 0.35))
                cand_policy["hammerhead_gain"] = round(min(2.2, cand_policy["hammerhead_gain"] + delta), 2)
                mutations.append(f"hammerhead_gain->{cand_policy['hammerhead_gain']}")
            if hotspot_counts.get("INNER_BRIDGING", 0) > 0:
                delta = float(rng.uniform(0.15, 0.35))
                cand_policy["mousebite_gain"] = round(min(2.2, cand_policy["mousebite_gain"] + delta), 2)
                mutations.append(f"mousebite_gain->{cand_policy['mousebite_gain']}")
            if hotspot_counts.get("HIGH_PVBAND", 0) > 0:
                delta = float(rng.uniform(0.15, 0.30))
                cand_policy["sraf_gain"] = round(min(2.0, cand_policy["sraf_gain"] + delta), 2)
                mutations.append(f"sraf_gain->{cand_policy['sraf_gain']}")

            # Always add targeted stochastic exploration on bias_gain so policy escapes local plateaus
            cand_policy["bias_gain"] = round(float(np.clip(cand_policy["bias_gain"] + rng.uniform(-0.18, 0.22), 0.3, 1.35)), 2)
            mutations.append(f"bias_gain->{cand_policy['bias_gain']}")

            ev = _evaluate_policy(cand_policy, use_priors=True)
            promoted = ev["avg_score"] < best_avg_score - 1e-3

            if promoted:
                best_avg_score = ev["avg_score"]
                champion_policy = cand_policy
                eval0 = ev

            entry = {
                "generation": cand_policy["generation"],
                "timestamp": time.strftime("%H:%M:%S"),
                "engine": engine.name,
                "mutation": f"Policy mutation ({', '.join(mutations)}) + Playbook refinement",
                "promoted": promoted,
                "policy": dict(cand_policy),
                **ev,
            }
            gen_log.append(entry)
            with self.playbook._lock:
                fresh = self.playbook.load()
                if promoted:
                    fresh["champion_generation"] = cand_policy["generation"]
                    fresh["active_policy"] = dict(champion_policy)
                fresh.setdefault("generations", []).append(entry)
                self.playbook.save(fresh)

        final_state = self.playbook.load()
        return {
            "ok": True,
            "engine": engine.name,
            "layouts": ids,
            "total_sec": round(time.time() - t0, 2),
            "champion_generation": final_state["champion_generation"],
            "active_policy": final_state["active_policy"],
            "generations_run": gen_log,
            "all_generations": final_state.get("generations", [])[-20:],
        }


def generate_slitho_script(layout: LayoutSpec, rects: List[Dict[str, Any]], gui: bool = False) -> str:
    """Export a clean, standalone, reproducible Synopsys S-Litho Y-2026.06 Python script."""
    safe_name = str(layout.name or "Mask").replace('"""', "'''").replace("\r", " ").replace("\n", " ")
    safe_lam = float(layout.wavelength_nm)
    safe_na = float(layout.na)
    safe_imm = float(layout.immersion_index or 1.0)
    safe_dose = float(layout.dose_nominal)
    stype = (layout.source_type or "conventional").lower().strip()
    s_out = max(0.15, min(float(layout.sigma_outer or 0.85), 0.98))
    s_in = max(0.05, min(float(layout.sigma_inner or 0.50), s_out - 0.05))
    pole_ang = max(10.0, min(float(layout.pole_angle_deg or 40.0), 80.0))
    rot_extra = float(layout.source_rotation_deg or 0.0)
    pol = (layout.polarization or "unpolarized").lower().strip()
    need_imm = (safe_imm > 1.01) or (safe_na > 0.98)

    if safe_lam <= 210.0:
        template = "/opt/synopsys/slitho/Y-2026.06/examples/Immersion/Immersion_193nm_ArF.slo" if need_imm else "/opt/synopsys/slitho/Y-2026.06/examples/ArF/ArF_193nm_LineSpace.slo"
    elif safe_lam <= 280.0:
        template = "/opt/synopsys/slitho/Y-2026.06/examples/KrF/KrF_248nm_LineSpace.slo"
    else:
        template = "/opt/synopsys/slitho/Y-2026.06/examples/Firm/FIRM_Serif_Correction.slo"

    start_args = "['slitho', '--adapt-omp', '8']" if gui else "['slitho', '--no-gui', '--adapt-omp', '8']"
    lines = [
        "#!/usr/bin/env python3",
        f'"""AutoLitho Generated Synopsys S-Litho Verification Script — {safe_name}"""',
        "# Run on your Synopsys S-Litho Linux server with:",
        "#   /opt/synopsys/slitho/Y-2026.06/bin/slitho_python3 verify_mask.py",
        "",
        "import os",
        "from slitho import SLitho",
        "",
        f"TEMPLATE = '{template}'",
        "FALLBACK_TEMPLATE = '/opt/synopsys/slitho/Y-2026.06/examples/Firm/FIRM_Serif_Correction.slo'",
        "",
        "def main():",
        "    sl = SLitho()",
        f"    ch = sl.appStart({start_args})",
        "    try:",
        "        tpl = TEMPLATE if os.path.exists(TEMPLATE) else FALLBACK_TEMPLATE",
        "        sl.fileLoad(ch, tpl)",
        "        sl.setValue(ch, '/Process/Exposure/Mask/Overlap Correction', 'Brightest')",
        "        sl.setValue(ch, '/Process/Exposure/Mask/Layout/Layers/{0:0}/Enabled', 'true')",
        "        sl.setValueFloat(ch, '/Process/Exposure/Mask/Layer Properties/Layers/{0:0}/Transmission', 0.0)",
        "        sl.setValue(ch, '/Process/Exposure/Mask/Layout/Layers/{1:0}/Enabled', 'true')",
        "        sl.setValueFloat(ch, '/Process/Exposure/Mask/Layer Properties/Layers/{1:0}/Transmission', 1.0)",
        f"        # Scanner Optics: lambda={safe_lam:.1f}nm, NA={safe_na:.2f}, n_imm={safe_imm:.2f}, source={stype}",
        f"        try: sl.setValueFloat(ch, '/Process/Exposure/Illumination/Wavelength', {safe_lam:.2f})",
        "        except Exception: pass",
    ]
    if need_imm:
        n_fluid = max(1.44, safe_imm)
        lines.extend([
            "        # Enable liquid immersion BEFORE setting NA > 1.0",
            "        sl.setValue(ch, '/Process/Exposure/Liquid Immersion/Enabled', 'true')",
            f"        sl.setValueFloat(ch, '/Process/Exposure/Liquid Immersion/Refraction', {n_fluid:.4f})",
        ])
    else:
        lines.append("        try: sl.setValue(ch, '/Process/Exposure/Liquid Immersion/Enabled', 'false')")
        lines.append("        except Exception: pass")
    lines.extend([
        f"        sl.setValueFloat(ch, '/Process/Exposure/Projection/NA', {safe_na:.4f})",
        f"        sl.setValueFloat(ch, '/Process/Exposure/Dose', {safe_dose:.4f})",
        "        sl.setValueFloat(ch, '/Process/Exposure/Defocus', 0.0)",
    ])
    if stype == "conventional":
        lines.extend([
            "        sl.setValue(ch, '/Process/Exposure/Illumination/Pupil/Shape', 'Circle')",
            f"        sl.setValueFloat(ch, '/Process/Exposure/Illumination/Pupil/Coherence', {s_out:.4f})",
        ])
    elif stype == "annular":
        lines.extend([
            "        sl.setValue(ch, '/Process/Exposure/Illumination/Pupil/Shape', 'Annular')",
            f"        sl.setValueFloat(ch, '/Process/Exposure/Illumination/Pupil/Center Radius', {0.5 * (s_in + s_out):.4f})",
            f"        sl.setValueFloat(ch, '/Process/Exposure/Illumination/Pupil/Width', {max(0.05, s_out - s_in):.4f})",
        ])
    elif stype in ("dipole_x", "dipole_y", "quadrupole", "quasar"):
        n_seg = 2 if stype in ("dipole_x", "dipole_y") else 4
        rot = rot_extra + (90.0 if stype == "dipole_y" else (45.0 if stype == "quasar" else 0.0))
        lines.extend([
            "        sl.setValue(ch, '/Process/Exposure/Illumination/Pupil/Shape', 'Multi Shape')",
            "        sl.setValueInt(ch, '/Process/Exposure/Illumination/Pupil/Number Of Elements', 1)",
            "        sl.setValue(ch, '/Process/Exposure/Illumination/Pupil/Element:0/Enabled', 'true')",
            "        sl.setValue(ch, '/Process/Exposure/Illumination/Pupil/Element:0/Shape', 'Multisegment')",
            f"        sl.setValueInt(ch, '/Process/Exposure/Illumination/Pupil/Element:0/Number Of Segments', {n_seg})",
            f"        sl.setValueFloat(ch, '/Process/Exposure/Illumination/Pupil/Element:0/Inner Radius', {s_in:.4f})",
            f"        sl.setValueFloat(ch, '/Process/Exposure/Illumination/Pupil/Element:0/Outer Radius', {s_out:.4f})",
            f"        sl.setValueFloat(ch, '/Process/Exposure/Illumination/Pupil/Element:0/Angle', {pole_ang:.2f})",
            f"        sl.setValueFloat(ch, '/Process/Exposure/Illumination/Pupil/Element:0/Rotation Angle', {rot % 360.0:.2f})",
        ])
    if pol in ("te", "azimuthal", "tm"):
        lines.extend([
            "        try:",
            "            sl.setValue(ch, '/Process/Exposure/Illumination/Polarization/Enabled', 'true')",
            "            sl.setValue(ch, '/Process/Exposure/Illumination/Polarization/Type', 'Sector')",
            "        except Exception: pass",
        ])
    lines.extend([
        "        sl.setValueFloat(ch, '/Resolution/X', 40.0)",
        "        sl.setValueFloat(ch, '/Resolution/Y', 40.0)",
        "        sl.layoutClear(ch, 'Exposure/Mask')",
    ])
    for idx, r in enumerate(rects):
        layer = "0:0" if int(r.get("polarity", 1)) > 0 else "1:0"
        cx = float(r["cx"]) / 1000.0
        cy = float(r["cy"]) / 1000.0
        w = float(r["width"]) / 1000.0
        h = float(r["height"]) / 1000.0
        lines.append(
            f"        sl.layoutAddRectangle(ch, 'Exposure/Mask', '{layer}', 'f{idx}', {cx:.4f}, {cy:.4f}, {w:.4f}, {h:.4f})"
        )
    lines.extend([
        "        sl.singleRun(ch)",
        "        sl.fileSaveLayout(ch, 'autolitho_optimized_mask.gds', 'Exposure/Mask', 'GDS')",
        "        print('S-Litho verification complete. Saved autolitho_optimized_mask.gds')",
        *(["        input('Synopsys S-Litho GUI is open! Press Enter here when finished to release license...')"] if gui else []),
        "    finally:",
        "        sl.appTerminateAll()",
        "",
        "if __name__ == '__main__':",
        "    main()",
        "",
    ])
    return "\n".join(lines)
