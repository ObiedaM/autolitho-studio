"""Computational Lithography Optimizers:
1. Grey Wolf Optimizer (GWO - Seyedali Mirjalili) for black-box OPC (works directly on Synopsys S-Litho!)
2. Adaptive Hotspot-Guided OPC (ultra sample-efficient for live S-Litho runs)
3. Continuous Differentiable Gradient ILT (OpenILT-style curvilinear synthesis + optional S-Litho signoff)
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Union
import time
import numpy as np

from ..engines.local_physics import LocalOpticalEngine, SimOutput
from ..engines.slitho_ssh import SLithoSSHEngine
from ..layouts.library import LayoutSpec, RectFeature, clean_ilt_mask_mrc, rasterize_rects, rects_from_binary_mask
from ..live_console import console_bus
from ..metrics import safe_pct_reduction
from .opc_recipe import OPCRecipe, PARAM_BOUNDS, PARAM_NAMES, apply_opc_recipe

EngineType = Union[LocalOpticalEngine, SLithoSSHEngine]


def _emit_progress(cb: Optional[Callable], step: "OptimizationStep", sim: Optional[SimOutput]) -> None:
    console_bus.emit(
        "AGENT",
        f"{step.action} | {'KEPT' if step.accepted else 'REVERTED'} | "
        f"Score={step.metrics['composite_score']:.2f} EPE={step.metrics['epe_mean_nm']:.1f}nm L2={step.metrics['l2_pct']:.2f}%",
        level="ok" if step.accepted else "warn",
    )
    if cb is None:
        return
    try:
        cb(step, sim)
    except TypeError:
        cb(step)


@dataclass
class OptimizationStep:
    step: int
    action: str
    diagnosis: str
    accepted: bool
    recipe: Dict[str, Any]
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OptimizationResult:
    layout_id: str
    optimizer: str
    engine_name: str
    baseline: SimOutput
    best: SimOutput
    best_recipe: Dict[str, Any]
    history: List[OptimizationStep] = field(default_factory=list)
    total_evals: int = 0
    total_sec: float = 0.0
    improvement_pct: float = 0.0
    epe_reduction_pct: float = 0.0
    pvband_reduction_pct: float = 0.0


def _eval_many(
    engine: EngineType,
    layout: LayoutSpec,
    rect_lists: List[List[RectFeature]],
    weights: Optional[Dict[str, float]] = None,
) -> List[SimOutput]:
    if isinstance(engine, SLithoSSHEngine):
        return engine.evaluate_batch(layout, rect_lists, weights=weights, evaluate_corners=True)
    return [engine.evaluate_rects(layout, r, weights=weights) for r in rect_lists]


def _bounds_arrays():
    lo = np.array([PARAM_BOUNDS[k][0] for k in PARAM_NAMES], dtype=np.float64)
    hi = np.array([PARAM_BOUNDS[k][1] for k in PARAM_NAMES], dtype=np.float64)
    return lo, hi


def _scaled_mask_bounds(layout: LayoutSpec):
    """Scale OPC parameter search bounds proportionally to layout minimum CD (supports 193i 45nm..405nm)."""
    lo, hi = _bounds_arrays()
    main_rects = [r for r in layout.rects if r.polarity > 0]
    min_cd = min((min(r.width, r.height) for r in main_rects), default=400.0)
    sc = max(0.22, min(1.0, min_cd / 400.0))
    return lo * sc, hi * sc, sc


def run_gwo_opc(
    layout: LayoutSpec,
    engine: EngineType,
    pack_size: int = 6,
    iterations: int = 6,
    seed_recipe: Optional[OPCRecipe] = None,
    weights: Optional[Dict[str, float]] = None,
    rng_seed: int = 42,
    on_progress: Optional[Callable[[OptimizationStep], None]] = None,
    cancel_event: Optional[Any] = None,
) -> OptimizationResult:
    """Grey Wolf Optimizer (Mirjalili, 2014) driving real OPC directly on S-Litho or Local Engine.

    Evaluates each wolf pack generation in a SINGLE batched S-Litho session so license
    startup cost is amortized across the entire pack.
    """
    t0 = time.time()
    pack_size = max(3, int(pack_size))
    rng = np.random.default_rng(rng_seed)
    lo, hi, sc = _scaled_mask_bounds(layout)
    dim = len(PARAM_NAMES)

    # Mask out irrelevant parameters for layouts without inner corners or line ends
    active_mask = np.ones(dim, dtype=np.float64)
    if not layout.outer_corners:
        active_mask[PARAM_NAMES.index("serif_size_nm")] = 0.0
        active_mask[PARAM_NAMES.index("serif_offset_nm")] = 0.0
    if not layout.line_ends:
        active_mask[PARAM_NAMES.index("hammerhead_ext_nm")] = 0.0
        active_mask[PARAM_NAMES.index("hammerhead_flare_nm")] = 0.0
    if not layout.inner_corners:
        active_mask[PARAM_NAMES.index("mousebite_size_nm")] = 0.0
        active_mask[PARAM_NAMES.index("mousebite_offset_nm")] = 0.0
    if not layout.sraf_slots:
        active_mask[PARAM_NAMES.index("sraf_width_nm")] = 0.0
        active_mask[PARAM_NAMES.index("sraf_shift_nm")] = 0.0

    def _is_nontrivial_seed(rec: Optional[OPCRecipe]) -> bool:
        if rec is None:
            return False
        d = rec.to_dict()
        return any(
            abs(float(d.get(k, 0.0))) > 1e-3
            for k in ("edge_bias_nm", "serif_size_nm", "hammerhead_ext_nm", "mousebite_size_nm", "sraf_width_nm")
        )

    valid_seed = seed_recipe if _is_nontrivial_seed(seed_recipe) else None

    # Initialize pack: wolf 0 = zero baseline, always preserve CD-scaled physics starter probes,
    # and inject a valid playbook warm-start as an EXTRA wolf (so warm-start is a strict superset
    # of cold-start and can never cripple pack diversity or trap wolves at zero!).
    wolves = np.zeros((pack_size, dim), dtype=np.float64)
    starter = OPCRecipe(
        edge_bias_nm=round(18.0 * sc, 2),
        serif_size_nm=round(150.0 * sc, 2),
        serif_offset_nm=round(30.0 * sc, 2),
        hammerhead_ext_nm=round(75.0 * sc, 2),
        hammerhead_flare_nm=round(35.0 * sc, 2),
        mousebite_size_nm=round(110.0 * sc, 2),
        mousebite_offset_nm=round(15.0 * sc, 2),
        sraf_width_nm=0.0,
        sraf_shift_nm=0.0,
    )
    gentle = OPCRecipe(
        edge_bias_nm=round(10.0 * sc, 2),
        serif_size_nm=round(115.0 * sc, 2),
        serif_offset_nm=round(12.0 * sc, 2),
        hammerhead_ext_nm=round(45.0 * sc, 2),
        hammerhead_flare_nm=round(20.0 * sc, 2),
        mousebite_size_nm=round(65.0 * sc, 2),
        mousebite_offset_nm=0.0,
        sraf_width_nm=0.0,
        sraf_shift_nm=0.0,
    )
    zero_bias_probe = OPCRecipe(
        edge_bias_nm=0.0,
        serif_size_nm=round(95.0 * sc, 2),
        serif_offset_nm=round(10.0 * sc, 2),
        hammerhead_ext_nm=round(35.0 * sc, 2),
        hammerhead_flare_nm=round(15.0 * sc, 2),
        mousebite_size_nm=round(65.0 * sc, 2),
        mousebite_offset_nm=0.0,
        sraf_width_nm=0.0,
        sraf_shift_nm=0.0,
    )

    wolves[1] = np.clip(starter.to_vector(), lo, hi) * active_mask
    start_rand = 2
    if pack_size >= 3:
        wolves[2] = np.clip(gentle.to_vector(), lo, hi) * active_mask
        start_rand = 3
    if pack_size >= 4:
        if valid_seed is not None:
            wolves[3] = np.clip(valid_seed.to_vector(), lo, hi) * active_mask
        else:
            wolves[3] = np.clip(zero_bias_probe.to_vector(), lo, hi) * active_mask
        start_rand = 4
    if pack_size >= 5 and valid_seed is not None:
        # Also include local perturbation around the valid playbook prior while keeping random diversity
        noise = rng.normal(0.0, 0.14, size=dim) * (hi - lo)
        wolves[4] = np.clip((wolves[3] + noise) * active_mask, lo, hi)
        start_rand = 5

    for i in range(start_rand, pack_size):
        wolves[i] = (lo + rng.uniform(0.05, 0.75, size=dim) * (hi - lo)) * active_mask

    history: List[OptimizationStep] = []
    total_evals = 0

    # Wave 0: Evaluate initial pack (wolf 0 is exact un-corrected baseline!)
    init_recipes = [OPCRecipe.from_vector(w * active_mask) for w in wolves]
    init_rects = [apply_opc_recipe(layout, rec) for rec in init_recipes]
    init_outs = _eval_many(engine, layout, init_rects, weights=weights)
    total_evals += len(init_outs)

    baseline = init_outs[0]
    fitness = np.array([o.metrics.composite_score for o in init_outs], dtype=np.float64)
    order = np.argsort(fitness)

    alpha_pos = wolves[order[0]].copy()
    alpha_score = float(fitness[order[0]])
    alpha_out = init_outs[int(order[0])]
    alpha_recipe = init_recipes[int(order[0])]

    beta_idx = int(order[min(1, pack_size - 1)])
    delta_idx = int(order[min(2, pack_size - 1)])
    beta_pos = wolves[beta_idx].copy()
    beta_score = float(fitness[beta_idx])
    delta_pos = wolves[delta_idx].copy()
    delta_score = float(fitness[delta_idx])

    step0 = OptimizationStep(
        step=0,
        action="Baseline Evaluation (No OPC)",
        diagnosis="; ".join(h.kind for h in baseline.metrics.hotspots[:3]) or "Clean baseline",
        accepted=True,
        recipe=OPCRecipe().to_dict(),
        metrics=baseline.metrics.to_dict(),
    )
    history.append(step0)
    _emit_progress(on_progress, step0, baseline)

    if int(order[0]) != 0:
        step_init = OptimizationStep(
            step=1,
            action=f"GWO Pack Init (best wolf #{int(order[0])}, pack={pack_size})",
            diagnosis="; ".join(h.kind for h in alpha_out.metrics.hotspots[:3]) or "Improved over baseline",
            accepted=True,
            recipe=alpha_recipe.to_dict(),
            metrics=alpha_out.metrics.to_dict(),
        )
        history.append(step_init)
        _emit_progress(on_progress, step_init, alpha_out)

    # GWO Main Iterations
    stale_waves = 0
    patience = 10 if isinstance(engine, SLithoSSHEngine) else 16
    for it in range(iterations):
        if cancel_event is not None and cancel_event.is_set():
            break
        # Linearly decrease a from 2 to 0 (exploration -> exploitation)
        a = 2.0 * (1.0 - (it / max(iterations, 1)))
        new_wolves = np.zeros_like(wolves)

        for i in range(pack_size):
            r1, r2 = rng.random(dim), rng.random(dim)
            A1 = 2.0 * a * r1 - a
            C1 = 2.0 * r2
            X1 = alpha_pos - A1 * np.abs(C1 * alpha_pos - wolves[i])

            r1, r2 = rng.random(dim), rng.random(dim)
            A2 = 2.0 * a * r1 - a
            C2 = 2.0 * r2
            X2 = beta_pos - A2 * np.abs(C2 * beta_pos - wolves[i])

            r1, r2 = rng.random(dim), rng.random(dim)
            A3 = 2.0 * a * r1 - a
            C3 = 2.0 * r2
            X3 = delta_pos - A3 * np.abs(C3 * delta_pos - wolves[i])

            cand = ((X1 + X2 + X3) / 3.0) * active_mask
            new_wolves[i] = np.clip(cand, lo, hi)

        # Keep one wolf doing targeted fine mutation around alpha
        fine_noise = rng.normal(0.0, 0.06 * (a / 2.0 + 0.15), size=dim) * (hi - lo)
        new_wolves[0] = np.clip((alpha_pos + fine_noise) * active_mask, lo, hi)

        wolves = new_wolves
        cand_recipes = [OPCRecipe.from_vector(w) for w in wolves]
        cand_rects = [apply_opc_recipe(layout, rec) for rec in cand_recipes]
        cand_outs = _eval_many(engine, layout, cand_rects, weights=weights)
        total_evals += len(cand_outs)

        cand_scores = np.array([o.metrics.composite_score for o in cand_outs], dtype=np.float64)
        best_idx = int(np.argmin(cand_scores))
        wave_best_score = float(cand_scores[best_idx])
        wave_best_out = cand_outs[best_idx]
        wave_best_rec = cand_recipes[best_idx]

        # Update Alpha / Beta / Delta hierarchy strictly monotonically across waves
        improved = False
        sorted_idx = np.argsort(cand_scores)
        for idx_i in sorted_idx:
            sc_val = float(cand_scores[idx_i])
            if sc_val < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = sc_val, wolves[idx_i].copy()
                alpha_out = cand_outs[int(idx_i)]
                alpha_recipe = cand_recipes[int(idx_i)]
                improved = True
            elif sc_val < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = sc_val, wolves[idx_i].copy()
            elif sc_val < delta_score:
                delta_score, delta_pos = sc_val, wolves[idx_i].copy()

        step_rec = OptimizationStep(
            step=len(history),
            action=f"GWO Generation {it + 1}/{iterations} (a={a:.2f}, pack={pack_size})",
            diagnosis=(
                f"KEPT new alpha ({alpha_score:.2f})" if improved
                else f"REVERTED wave best ({wave_best_score:.2f} >= {alpha_score:.2f})"
            ) + (f" | Hotspots: {', '.join(h.kind for h in alpha_out.metrics.hotspots[:2])}" if alpha_out.metrics.hotspots else " | All hotspots cleared!"),
            accepted=improved,
            recipe=(alpha_recipe if improved else wave_best_rec).to_dict(),
            metrics=(alpha_out if improved else wave_best_out).metrics.to_dict(),
        )
        history.append(step_rec)
        _emit_progress(on_progress, step_rec, alpha_out if improved else wave_best_out)

        if improved:
            stale_waves = 0
        else:
            stale_waves += 1

        if alpha_out.metrics.passed_spec and it >= 2:
            break
        if iterations > patience and stale_waves >= patience:
            console_bus.emit(
                "AGENT",
                f"Early-Stop (GWO): Converged at alpha {alpha_score:.2f} after {stale_waves} plateau waves (saved {iterations - it - 1} redundant waves).",
                level="ok",
            )
            break

    return OptimizationResult(
        layout_id=layout.id,
        optimizer="Grey Wolf Optimizer (Mirjalili GWO-OPC)",
        engine_name=engine.name,
        baseline=baseline,
        best=alpha_out,
        best_recipe=alpha_recipe.to_dict(),
        history=history,
        total_evals=total_evals,
        total_sec=round(time.time() - t0, 3),
        improvement_pct=safe_pct_reduction(baseline.metrics.composite_score, alpha_out.metrics.composite_score),
        epe_reduction_pct=safe_pct_reduction(baseline.metrics.epe_mean_nm, alpha_out.metrics.epe_mean_nm),
        pvband_reduction_pct=safe_pct_reduction(baseline.metrics.pvband_pct, alpha_out.metrics.pvband_pct),
    )


def run_adaptive_opc(
    layout: LayoutSpec,
    engine: EngineType,
    iterations: int = 8,
    seed_recipe: Optional[OPCRecipe] = None,
    weights: Optional[Dict[str, float]] = None,
    on_progress: Optional[Callable[[OptimizationStep], None]] = None,
    cancel_event: Optional[Any] = None,
) -> OptimizationResult:
    """Hotspot-Guided Diagnostic OPC Optimizer — fast, transparent, physics-driven."""
    t0 = time.time()
    baseline = engine.evaluate_rects(layout, layout.rects, weights=weights)
    total_evals = 1

    best_out = baseline
    best_recipe = OPCRecipe()
    history: List[OptimizationStep] = [
        OptimizationStep(
            step=0,
            action="Baseline Evaluation (No OPC)",
            diagnosis="; ".join(f"{h.kind} ({h.error_nm:.0f}nm)" for h in baseline.metrics.hotspots[:3]) or "No hotspots",
            accepted=True,
            recipe=best_recipe.to_dict(),
            metrics=baseline.metrics.to_dict(),
        )
    ]
    _emit_progress(on_progress, history[0], baseline)

    # Try playbook seed immediately if provided
    if seed_recipe is not None:
        seed_out = engine.evaluate_rects(layout, apply_opc_recipe(layout, seed_recipe), weights=weights)
        total_evals += 1
        accepted = seed_out.metrics.composite_score < best_out.metrics.composite_score
        if accepted:
            best_out = seed_out
            best_recipe = seed_recipe
        st = OptimizationStep(
            step=len(history),
            action="Apply Self-Improvement Playbook Prior",
            diagnosis="Warm-started from learned recipe archive" if accepted else "Playbook prior did not beat baseline",
            accepted=accepted,
            recipe=seed_recipe.to_dict(),
            metrics=seed_out.metrics.to_dict(),
        )
        history.append(st)
        _emit_progress(on_progress, st, seed_out)

    step_scale = 1.0
    stale_rounds = 0
    main_rects = [r for r in layout.rects if r.polarity > 0]
    min_cd = min((min(r.width, r.height) for r in main_rects), default=400.0)
    sc = max(0.22, min(1.0, min_cd / 400.0))
    for it in range(iterations):
        if cancel_event is not None and cancel_event.is_set():
            break
        # Generate 4 targeted diagnostic candidate mutations per iteration & batch-evaluate
        cur = best_recipe.to_dict()
        cands: List[tuple[str, OPCRecipe]] = []

        # Candidate 1: Directly counteract top diagnosed hotspots (CD-scaled for 193i & 405nm)
        d1 = dict(cur)
        reasons = []
        for h in best_out.metrics.hotspots:
            if h.kind == "BRIDGING_SHORT":
                d1["edge_bias_nm"] = float(np.clip(d1["edge_bias_nm"] - 18.0 * sc * step_scale, -80.0 * sc, 110.0 * sc))
                d1["serif_size_nm"] = max(0.0, d1["serif_size_nm"] - 35.0 * sc * step_scale)
                d1["serif_offset_nm"] = max(-30.0 * sc, d1["serif_offset_nm"] - 15.0 * sc * step_scale)
                reasons.append("break bridge short")
            elif h.kind == "NEAR_BRIDGE_MARGIN":
                d1["edge_bias_nm"] = float(np.clip(d1["edge_bias_nm"] - 8.0 * sc * step_scale, -80.0 * sc, 110.0 * sc))
                d1["serif_size_nm"] = max(0.0, d1["serif_size_nm"] - 18.0 * sc * step_scale)
                reasons.append("widen wafer clearance")
            elif h.kind == "PINCHING_OPEN":
                d1["edge_bias_nm"] = float(np.clip(d1["edge_bias_nm"] + 20.0 * sc * step_scale, -80.0 * sc, 110.0 * sc))
                d1["mousebite_size_nm"] = max(0.0, d1["mousebite_size_nm"] - 35.0 * sc * step_scale)
                reasons.append("heal pinch open")
            elif h.kind == "SRAF_PRINTING":
                d1["sraf_width_nm"] = max(0.0, d1["sraf_width_nm"] - 25.0 * sc * step_scale)
                d1["sraf_shift_nm"] = d1["sraf_shift_nm"] + 25.0 * sc * step_scale
                reasons.append("suppress SRAF print")
            elif h.kind == "CORNER_ROUNDING" and layout.outer_corners:
                d1["serif_size_nm"] = min(260.0 * sc, max(120.0 * sc, d1["serif_size_nm"] + 45.0 * sc * step_scale))
                d1["serif_offset_nm"] = min(110.0 * sc, d1["serif_offset_nm"] + 15.0 * sc * step_scale)
                reasons.append("boost serifs")
            elif h.kind == "LINE_END_PULLBACK" and layout.line_ends:
                d1["hammerhead_ext_nm"] = min(210.0 * sc, max(55.0 * sc, d1["hammerhead_ext_nm"] + 40.0 * sc * step_scale))
                d1["hammerhead_flare_nm"] = min(140.0 * sc, max(25.0 * sc, d1["hammerhead_flare_nm"] + 25.0 * sc * step_scale))
                reasons.append("extend hammerheads")
            elif h.kind == "INNER_BRIDGING" and layout.inner_corners:
                d1["mousebite_size_nm"] = min(220.0 * sc, max(90.0 * sc, d1["mousebite_size_nm"] + 45.0 * sc * step_scale))
                reasons.append("deepen mousebite")
            elif h.kind == "CD_BIAS":
                # Positive cd_bias_nm = wafer over-printed -> shrink mask bias
                delta = -0.55 * best_out.metrics.cd_bias_nm * step_scale
                d1["edge_bias_nm"] = float(np.clip(d1["edge_bias_nm"] + delta, -80.0 * sc, 110.0 * sc))
                reasons.append(f"bias {delta:+.0f}nm")
            elif h.kind == "HIGH_PVBAND" and layout.sraf_slots:
                d1["sraf_width_nm"] = min(135.0 * sc, max(75.0 * sc, d1["sraf_width_nm"] + 30.0 * sc * step_scale))
                reasons.append("tune SRAFs")
        if not reasons:
            d1["serif_size_nm"] = min(250.0 * sc, d1["serif_size_nm"] + 25.0 * sc * step_scale)
            reasons.append("fine serif polish")
        cands.append(("Diagnostic Fix (" + ", ".join(reasons[:3]) + ")", OPCRecipe.from_dict(d1)))

        # Candidate 2: Bias + Serif aggressive exploration
        d2 = dict(cur)
        d2["edge_bias_nm"] = float(np.clip(cur["edge_bias_nm"] - 0.8 * best_out.metrics.cd_bias_nm * step_scale, -80.0 * sc, 110.0 * sc))
        if layout.outer_corners:
            d2["serif_size_nm"] = min(260.0 * sc, max(140.0 * sc, cur["serif_size_nm"] + 30.0 * sc * step_scale))
        if layout.line_ends:
            d2["hammerhead_ext_nm"] = min(210.0 * sc, max(65.0 * sc, cur["hammerhead_ext_nm"] + 25.0 * sc * step_scale))
        cands.append(("Bias + Corner Co-Optimization", OPCRecipe.from_dict(d2)))

        # Candidate 3: Conservative pull-back / MRC cleanup (guards against over-correction)
        d3 = dict(cur)
        d3["edge_bias_nm"] = cur["edge_bias_nm"] - 14.0 * sc * step_scale
        d3["serif_size_nm"] = max(0.0, cur["serif_size_nm"] - 25.0 * sc * step_scale)
        cands.append(("Anti-Overcorrection Step", OPCRecipe.from_dict(d3)))

        # Candidate 4: SRAF / Process Window hardening (or inner-corner relief)
        d4 = dict(cur)
        if layout.sraf_slots:
            d4["sraf_width_nm"] = (95.0 * sc) if cur["sraf_width_nm"] < (30.0 * sc) else min(140.0 * sc, cur["sraf_width_nm"] + 20.0 * sc * step_scale)
            d4["sraf_shift_nm"] = cur["sraf_shift_nm"] + (25.0 if it % 2 == 0 else -25.0) * sc * step_scale
            cands.append(("Process Window SRAF Tuning", OPCRecipe.from_dict(d4)))
        elif layout.inner_corners:
            d4["mousebite_size_nm"] = min(230.0 * sc, cur["mousebite_size_nm"] + 35.0 * sc * step_scale)
            d4["mousebite_offset_nm"] = cur["mousebite_offset_nm"] + 15.0 * sc * step_scale
            cands.append(("Inner Corner Mousebite Tuning", OPCRecipe.from_dict(d4)))

        outs = _eval_many(engine, layout, [apply_opc_recipe(layout, r) for _, r in cands], weights=weights)
        total_evals += len(outs)
        best_i = int(np.argmin([o.metrics.composite_score for o in outs]))
        win_label, win_rec = cands[best_i]
        win_out = outs[best_i]

        accepted = win_out.metrics.composite_score < best_out.metrics.composite_score - 1e-3
        if accepted:
            best_out = win_out
            best_recipe = win_rec
            stale_rounds = 0
        else:
            step_scale *= 0.6
            stale_rounds += 1

        st = OptimizationStep(
            step=len(history),
            action=f"Iter {it + 1}: {win_label}",
            diagnosis=(
                f"KEPT (score {win_out.metrics.composite_score:.2f}, EPE {win_out.metrics.epe_mean_nm:.1f}nm)"
                if accepted else
                f"REVERTED ({win_out.metrics.composite_score:.2f} >= {best_out.metrics.composite_score:.2f}), shrinking step"
            ),
            accepted=accepted,
            recipe=win_rec.to_dict(),
            metrics=win_out.metrics.to_dict(),
        )
        history.append(st)
        _emit_progress(on_progress, st, best_out if accepted else win_out)

        if best_out.metrics.passed_spec and it >= 3:
            break
        if iterations > 10 and (stale_rounds >= 8 or step_scale < 0.015):
            console_bus.emit(
                "AGENT",
                f"Early-Stop (Adaptive OPC): Converged at score {best_out.metrics.composite_score:.2f} after {stale_rounds} plateau rounds (saved {iterations - it - 1} redundant rounds).",
                level="ok",
            )
            break

    return OptimizationResult(
        layout_id=layout.id,
        optimizer="Adaptive Diagnostic OPC",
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


def run_gradient_ilt(
    layout: LayoutSpec,
    local_engine: LocalOpticalEngine,
    signoff_engine: Optional[SLithoSSHEngine] = None,
    steps: int = 50,
    lr: float = 0.35,
    pv_weight: float = 0.50,
    curv_weight: float = 0.02,
    weights: Optional[Dict[str, float]] = None,
    on_progress: Optional[Callable[[OptimizationStep], None]] = None,
    cancel_event: Optional[Any] = None,
) -> OptimizationResult:
    """OpenILT-style Continuous Differentiable Curvilinear ILT with optional Synopsys S-Litho Signoff."""
    t0 = time.time()
    target = rasterize_rects(layout.rects, layout.window_nm, local_engine.grid_size)
    baseline = local_engine.evaluate_rects(layout, layout.rects, weights=weights)

    # Initialize continuous mask logits from target (+0.8 inside chrome, -0.8 outside)
    # Keeps initial sigmoid slope ~4x stronger than ±1.2 so small 193i contacts converge rapidly without saturation
    logits = (target * 1.6 - 0.8).astype(np.float32)
    m_adam = np.zeros_like(logits)
    v_adam = np.zeros_like(logits)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_out = baseline
    best_mask = target.copy()
    history: List[OptimizationStep] = [
        OptimizationStep(
            step=0,
            action="Baseline Evaluation (Unoptimized Target Mask)",
            diagnosis="; ".join(h.kind for h in baseline.metrics.hotspots[:3]) or "Baseline",
            accepted=True,
            recipe={"mode": "gradient_ilt", "lr": lr, "pv_weight": pv_weight, "curv_weight": curv_weight},
            metrics=baseline.metrics.to_dict(),
        )
    ]
    _emit_progress(on_progress, history[0], baseline)

    eval_interval = max(1, min(steps // 8, 8))
    total_evals = 1
    stale_evals = 0
    steep_horizon = max(1, min(steps, 60))

    for s in range(1, steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            break
        # Gradually sharpen mask binarization (continuation schedule, OpenILT best practice)
        steep = 3.5 + 4.5 * min(1.0, s / steep_horizon)
        _, grad, cont_mask = local_engine.compute_ilt_gradient(
            logits, target, layout,
            pv_weight=pv_weight,
            curv_weight=curv_weight,
            mask_steepness=steep,
        )
        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        m_hat = m_adam / (1.0 - beta1 ** s)
        v_hat = v_adam / (1.0 - beta2 ** s)
        logits -= lr * m_hat / (np.sqrt(v_hat) + eps)
        logits = np.clip(logits, -4.0, 4.0)

        if s % eval_interval == 0 or s == steps:
            raw_bin = (cont_mask >= 0.5).astype(np.float32)
            bin_mask = clean_ilt_mask_mrc(raw_bin, max_hole_px=12, min_speck_px=3)
            out = local_engine.evaluate_mask_grid(layout, bin_mask, weights=weights)
            total_evals += 1
            accepted = out.metrics.composite_score < best_out.metrics.composite_score - 1e-3
            if accepted:
                best_out = out
                best_mask = bin_mask.copy()
                stale_evals = 0
            else:
                stale_evals += 1
            st = OptimizationStep(
                step=len(history),
                action=f"Gradient ILT Step {s}/{steps} (beta={steep:.1f})",
                diagnosis=f"L2={out.metrics.l2_pct:.2f}%, EPE={out.metrics.epe_mean_nm:.1f}nm, PVB={out.metrics.pvband_pct:.1f}%",
                accepted=accepted,
                recipe={"mode": "gradient_ilt", "step": s, "lr": lr, "pv_weight": pv_weight, "curv_weight": curv_weight},
                metrics=out.metrics.to_dict(),
            )
            history.append(st)
            _emit_progress(on_progress, st, best_out if accepted else out)

            if best_out.metrics.passed_spec and stale_evals >= 1 and s >= min(24, max(6, steps // 3)):
                console_bus.emit(
                    "AGENT",
                    f"Early-Stop (Gradient ILT): Spec passed & converged at step {s}/{steps} (score {best_out.metrics.composite_score:.2f}).",
                    level="ok",
                )
                break
            if steps > 40 and stale_evals >= 4 and s >= min(36, steps // 2):
                console_bus.emit(
                    "AGENT",
                    f"Early-Stop (Gradient ILT): Converged at score {best_out.metrics.composite_score:.2f} after {stale_evals} plateau checks (saved {steps - s} steps).",
                    level="ok",
                )
                break

    engine_used = local_engine.name
    # Optional rigorous Synopsys S-Litho Signoff verification of the synthesized ILT mask!
    if signoff_engine is not None:
        try:
            ilt_rects = rects_from_binary_mask(best_mask, layout.window_nm, threshold=0.5, max_rects=600)
            sl_base, sl_opt = signoff_engine.evaluate_batch(layout, [layout.rects, ilt_rects], weights=weights)
            baseline = sl_base
            accepted_sl = sl_opt.metrics.composite_score <= sl_base.metrics.composite_score
            best_out = sl_opt if accepted_sl else sl_base
            engine_used = f"{local_engine.name} -> {signoff_engine.name} Signoff"
            total_evals += 2
            st_signoff = OptimizationStep(
                step=len(history),
                action="Synopsys S-Litho Y-2026.06 Rigorous Signoff",
                diagnosis=(
                    f"Verified {len(ilt_rects)} ILT rectangles in S-Litho (EPE={sl_opt.metrics.epe_mean_nm:.1f}nm)"
                    if accepted_sl
                    else f"REVERTED to S-Litho baseline ({sl_opt.metrics.composite_score:.2f} > {sl_base.metrics.composite_score:.2f})"
                ),
                accepted=accepted_sl,
                recipe={"mode": "gradient_ilt_slitho_signoff", "ilt_rects": len(ilt_rects), "pv_weight": pv_weight},
                metrics=sl_opt.metrics.to_dict(),
            )
            history.append(st_signoff)
            _emit_progress(on_progress, st_signoff, best_out)
        except Exception as err:
            history.append(OptimizationStep(
                step=len(history),
                action="Synopsys S-Litho Signoff Skipped",
                diagnosis=f"Fallback to local result: {err}",
                accepted=False,
                recipe={"mode": "gradient_ilt"},
                metrics=best_out.metrics.to_dict(),
            ))

    return OptimizationResult(
        layout_id=layout.id,
        optimizer="Gradient ILT (OpenILT Curvilinear)",
        engine_name=engine_used,
        baseline=baseline,
        best=best_out,
        best_recipe={"mode": "gradient_ilt", "lr": lr, "pv_weight": pv_weight, "curv_weight": curv_weight, "steps": steps, "mask_rects": len(best_out.mask_rects)},
        history=history,
        total_evals=total_evals,
        total_sec=round(time.time() - t0, 3),
        improvement_pct=safe_pct_reduction(baseline.metrics.composite_score, best_out.metrics.composite_score),
        epe_reduction_pct=safe_pct_reduction(baseline.metrics.epe_mean_nm, best_out.metrics.epe_mean_nm),
        pvband_reduction_pct=safe_pct_reduction(baseline.metrics.pvband_pct, best_out.metrics.pvband_pct),
    )


SMO_SOURCE_MODES = ["conventional", "annular", "dipole_x", "dipole_y", "quadrupole", "quasar"]


def run_smo_gwo(
    layout: LayoutSpec,
    engine: EngineType,
    pack_size: int = 6,
    iterations: int = 5,
    seed_recipe: Optional[OPCRecipe] = None,
    weights: Optional[Dict[str, float]] = None,
    rng_seed: int = 77,
    on_progress: Optional[Callable[[OptimizationStep], None]] = None,
    cancel_event: Optional[Any] = None,
) -> OptimizationResult:
    """Joint Source-Mask Optimization (SMO) via Mirjalili Grey Wolf Optimizer (13D).

    Simultaneously co-optimizes:
      - Illumination Source (4D): source_type (Conventional/Annular/Dipole/Quadrupole/Quasar),
        sigma_outer [0.45..0.95], sigma_inner [0.15..0.80], pole_angle_deg [25..75]
      - Photomask OPC (9D): edge bias, corner serifs, hammerheads, mousebites, SRAFs
    Inspired by commercial ASML Brion Tachyon SMO & Siemens Calibre SMO workflows.
    """
    import copy

    t0 = time.time()
    pack_size = max(3, int(pack_size))
    rng = np.random.default_rng(rng_seed)
    mask_lo, mask_hi, sc = _scaled_mask_bounds(layout)
    # 4 source dims: [mode_idx (0..5), sigma_outer, sigma_inner, pole_angle_deg]
    src_lo = np.array([0.0, 0.45, 0.15, 25.0], dtype=np.float64)
    src_hi = np.array([float(len(SMO_SOURCE_MODES) - 1), 0.95, 0.78, 75.0], dtype=np.float64)

    lo = np.concatenate([mask_lo, src_lo])
    hi = np.concatenate([mask_hi, src_hi])
    dim = len(lo)
    m_dim = len(PARAM_NAMES)

    active_mask = np.ones(dim, dtype=np.float64)
    if not layout.outer_corners:
        active_mask[PARAM_NAMES.index("serif_size_nm")] = 0.0
        active_mask[PARAM_NAMES.index("serif_offset_nm")] = 0.0
    if not layout.line_ends:
        active_mask[PARAM_NAMES.index("hammerhead_ext_nm")] = 0.0
        active_mask[PARAM_NAMES.index("hammerhead_flare_nm")] = 0.0
    if not layout.inner_corners:
        active_mask[PARAM_NAMES.index("mousebite_size_nm")] = 0.0
        active_mask[PARAM_NAMES.index("mousebite_offset_nm")] = 0.0
    if not layout.sraf_slots:
        active_mask[PARAM_NAMES.index("sraf_width_nm")] = 0.0
        active_mask[PARAM_NAMES.index("sraf_shift_nm")] = 0.0

    def _decode_wolf(vec: np.ndarray):
        v = np.clip(vec, lo, hi)
        rec = OPCRecipe.from_vector(v[:m_dim] * active_mask[:m_dim])
        mode_i = int(np.clip(round(v[m_dim]), 0, len(SMO_SOURCE_MODES) - 1))
        so = round(float(v[m_dim + 1]), 2)
        si = round(float(min(v[m_dim + 2], so - 0.12)), 2)
        si = max(0.05, si)
        ang = round(float(v[m_dim + 3]), 1)
        src_cfg = {
            "source_type": SMO_SOURCE_MODES[mode_i],
            "sigma_outer": so,
            "sigma_inner": si,
            "pole_angle_deg": ang,
        }
        lay_copy = copy.deepcopy(layout)
        lay_copy.source_type = src_cfg["source_type"]
        lay_copy.sigma_outer = src_cfg["sigma_outer"]
        lay_copy.sigma_inner = src_cfg["sigma_inner"]
        lay_copy.pole_angle_deg = src_cfg["pole_angle_deg"]
        return rec, src_cfg, lay_copy

    def _eval_wave(wave_wolves: np.ndarray) -> List[SimOutput]:
        decoded = [_decode_wolf(w) for w in wave_wolves]
        rects_list = [apply_opc_recipe(lay_c, rec) for rec, _, lay_c in decoded]
        if isinstance(engine, SLithoSSHEngine):
            src_cfgs = [dict(src_cfg) for _, src_cfg, _ in decoded]
            return engine.evaluate_batch(
                layout,
                rects_list,
                weights=weights,
                evaluate_corners=True,
                candidates_optics=src_cfgs,
            )
        return [
            engine.evaluate_rects(lay_c, rects, weights=weights)
            for (_, _, lay_c), rects in zip(decoded, rects_list)
        ]

    # Seed wolf pack: wolf 0 = original baseline (no OPC, current source), others span Annular/Dipole/Quad/Quasar + OPC!
    cur_mode_idx = SMO_SOURCE_MODES.index(layout.source_type) if layout.source_type in SMO_SOURCE_MODES else 0
    wolves = np.zeros((pack_size, dim), dtype=np.float64)
    wolves[0, m_dim:] = [cur_mode_idx, layout.sigma_outer, layout.sigma_inner, layout.pole_angle_deg]

    valid_seed = None
    if seed_recipe is not None:
        sd = seed_recipe.to_dict()
        if any(abs(float(sd.get(k, 0.0))) > 1e-3 for k in ("edge_bias_nm", "serif_size_nm", "hammerhead_ext_nm", "mousebite_size_nm", "sraf_width_nm")):
            valid_seed = seed_recipe

    starter = OPCRecipe(
        edge_bias_nm=round(15.0 * sc, 2), serif_size_nm=round(145.0 * sc, 2), serif_offset_nm=round(30.0 * sc, 2),
        hammerhead_ext_nm=round(70.0 * sc, 2), hammerhead_flare_nm=round(35.0 * sc, 2),
        mousebite_size_nm=round(105.0 * sc, 2), mousebite_offset_nm=round(15.0 * sc, 2),
    )
    gentle = OPCRecipe(
        edge_bias_nm=round(10.0 * sc, 2), serif_size_nm=round(115.0 * sc, 2), serif_offset_nm=round(12.0 * sc, 2),
        hammerhead_ext_nm=round(45.0 * sc, 2), hammerhead_flare_nm=round(20.0 * sc, 2),
        mousebite_size_nm=round(65.0 * sc, 2), mousebite_offset_nm=0.0,
    )
    seed_modes = [1, 5, 4, 2, 3, 1]  # Annular, Quasar, Quadrupole, Dipole-X, Dipole-Y
    for i in range(1, pack_size):
        if i == 1:
            wolves[i, :m_dim] = np.clip(starter.to_vector(), mask_lo, mask_hi) * active_mask[:m_dim]
            wolves[i, m_dim:] = [1.0, 0.84, 0.52, 45.0]  # Annular starter
        elif i == 2:
            wolves[i, :m_dim] = np.clip(gentle.to_vector(), mask_lo, mask_hi) * active_mask[:m_dim]
            wolves[i, m_dim:] = [5.0, 0.88, 0.56, 40.0]  # Quasar + gentle 193i-safe OPC starter
        elif i == 3 and valid_seed is not None:
            wolves[i, :m_dim] = np.clip(valid_seed.to_vector(), mask_lo, mask_hi) * active_mask[:m_dim]
            wolves[i, m_dim:] = [cur_mode_idx, max(0.45, min(0.95, layout.sigma_outer)), max(0.15, min(0.78, layout.sigma_inner)), max(25.0, min(75.0, layout.pole_angle_deg))]
        else:
            wolves[i, :m_dim] = (mask_lo + rng.uniform(0.05, 0.72, size=m_dim) * (mask_hi - mask_lo)) * active_mask[:m_dim]
            sm = float(seed_modes[(i - 1) % len(seed_modes)])
            so = float(rng.uniform(0.72, 0.93))
            si = float(rng.uniform(0.35, max(0.38, so - 0.16)))
            wolves[i, m_dim:] = [sm, so, si, float(rng.uniform(30.0, 65.0))]

    history: List[OptimizationStep] = []
    total_evals = 0

    init_outs = _eval_wave(wolves)
    total_evals += len(init_outs)
    baseline = init_outs[0]

    fitness = np.array([o.metrics.composite_score for o in init_outs], dtype=np.float64)
    order = np.argsort(fitness)
    alpha_pos, alpha_score, best_out = wolves[order[0]].copy(), float(fitness[order[0]]), init_outs[order[0]]
    beta_pos, beta_score = wolves[order[1]].copy(), float(fitness[order[1]])
    delta_pos, delta_score = wolves[order[min(2, pack_size - 1)]].copy(), float(fitness[order[min(2, pack_size - 1)]])

    _, base_src, _ = _decode_wolf(wolves[0])
    st0 = OptimizationStep(
        step=0,
        action="SMO Baseline (Unmodified Mask + Initial Source)",
        diagnosis=f"Initial source={base_src['source_type']} σ={base_src['sigma_inner']}/{base_src['sigma_outer']} | EPE={baseline.metrics.epe_mean_nm:.1f}nm",
        accepted=True,
        recipe={**OPCRecipe().to_dict(), "smo_source": base_src},
        metrics=baseline.metrics.to_dict(),
    )
    history.append(st0)
    _emit_progress(on_progress, st0, baseline)

    best_rec0, best_src0, _ = _decode_wolf(alpha_pos)
    if alpha_score < baseline.metrics.composite_score:
        st_w0 = OptimizationStep(
            step=1,
            action=f"SMO Pack Init -> {best_src0['source_type'].upper()} (σ {best_src0['sigma_inner']}/{best_src0['sigma_outer']})",
            diagnosis=f"Co-optimized source + OPC cut score {baseline.metrics.composite_score:.1f} -> {alpha_score:.1f}",
            accepted=True,
            recipe={**best_rec0.to_dict(), "smo_source": best_src0},
            metrics=best_out.metrics.to_dict(),
        )
        history.append(st_w0)
        _emit_progress(on_progress, st_w0, best_out)

    stale_waves = 0
    smo_patience = 10 if isinstance(engine, SLithoSSHEngine) else 16
    for it in range(1, iterations + 1):
        if cancel_event is not None and cancel_event.is_set():
            break
        a = 2.0 * (1.0 - it / max(iterations + 1, 1))
        next_wolves = np.zeros_like(wolves)
        for i in range(pack_size):
            r1, r2 = rng.random(dim), rng.random(dim)
            A1, C1 = 2.0 * a * r1 - a, 2.0 * r2
            X1 = alpha_pos - A1 * np.abs(C1 * alpha_pos - wolves[i])

            r1, r2 = rng.random(dim), rng.random(dim)
            A2, C2 = 2.0 * a * r1 - a, 2.0 * r2
            X2 = beta_pos - A2 * np.abs(C2 * beta_pos - wolves[i])

            r1, r2 = rng.random(dim), rng.random(dim)
            A3, C3 = 2.0 * a * r1 - a, 2.0 * r2
            X3 = delta_pos - A3 * np.abs(C3 * delta_pos - wolves[i])

            cand = (X1 + X2 + X3) / 3.0
            if i == pack_size - 1:
                cand = alpha_pos + rng.normal(0.0, 0.08 * a, size=dim) * (hi - lo)
            next_wolves[i] = np.clip(cand, lo, hi)
            next_wolves[i, :m_dim] *= active_mask[:m_dim]

        outs = _eval_wave(next_wolves)
        total_evals += len(outs)
        improved = False
        for i, out in enumerate(outs):
            sc_val = out.metrics.composite_score
            if sc_val < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = sc_val, next_wolves[i].copy()
                best_out = out
                improved = True
            elif sc_val < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = sc_val, next_wolves[i].copy()
            elif sc_val < delta_score:
                delta_score, delta_pos = sc_val, next_wolves[i].copy()
        wolves = next_wolves

        a_rec, a_src, _ = _decode_wolf(alpha_pos)
        st = OptimizationStep(
            step=len(history),
            action=f"SMO Wave {it}/{iterations} · {a_src['source_type'].upper()} (σ {a_src['sigma_inner']}/{a_src['sigma_outer']})",
            diagnosis=(
                f"Joint Source+Mask improved α={alpha_score:.2f} | EPE={best_out.metrics.epe_mean_nm:.1f}nm | PVB={best_out.metrics.pvband_pct:.1f}%"
                if improved
                else f"Explored {pack_size} joint Source+Mask candidates; retained α={alpha_score:.2f}"
            ),
            accepted=improved,
            recipe={**a_rec.to_dict(), "smo_source": a_src},
            metrics=best_out.metrics.to_dict(),
        )
        history.append(st)
        _emit_progress(on_progress, st, best_out)
        if improved:
            stale_waves = 0
        else:
            stale_waves += 1
        if iterations > smo_patience and stale_waves >= smo_patience:
            console_bus.emit(
                "AGENT",
                f"Early-Stop (Joint SMO): Converged at alpha {alpha_score:.2f} after {stale_waves} plateau waves (saved {iterations - it} redundant waves).",
                level="ok",
            )
            break

    win_rec, win_src, _ = _decode_wolf(alpha_pos)
    return OptimizationResult(
        layout_id=layout.id,
        optimizer="Joint Source-Mask Optimization (SMO · Mirjalili GWO)",
        engine_name=f"{engine.name} [SMO: {win_src['source_type']}]",
        baseline=baseline,
        best=best_out,
        best_recipe={**win_rec.to_dict(), "smo_source": win_src},
        history=history,
        total_evals=total_evals,
        total_sec=round(time.time() - t0, 3),
        improvement_pct=safe_pct_reduction(baseline.metrics.composite_score, best_out.metrics.composite_score),
        epe_reduction_pct=safe_pct_reduction(baseline.metrics.epe_mean_nm, best_out.metrics.epe_mean_nm),
        pvband_reduction_pct=safe_pct_reduction(baseline.metrics.pvband_pct, best_out.metrics.pvband_pct),
    )
