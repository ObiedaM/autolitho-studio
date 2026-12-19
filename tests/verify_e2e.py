"""End-to-end verification suite for AutoLitho Studio (Local Optical + Live Campus S-Litho)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.engines.local_physics import LocalOpticalEngine
from backend.engines.slitho_ssh import SLithoSSHEngine
from backend.layouts.library import get_layout
from backend.optimizers.solvers import run_gwo_opc, run_gradient_ilt
from backend.agent.self_improving_agent import PlaybookStore, SelfImprovingLithoAgent
from backend.gds_writer import write_gds


def main() -> None:
    local = LocalOpticalEngine(grid_size=128)
    slitho = SLithoSSHEngine(ssh_host="ee-synopsys", grid_size=128, omp_threads=8, resolution_xy_nm=40.0)
    pb = PlaybookStore("data/playbook.json")
    pb.reset()
    agent = SelfImprovingLithoAgent(pb)

    print("=== 1. CAMPUS SERVER PROBE ===", flush=True)
    status = slitho.probe_server()
    print(status, flush=True)
    assert status["connected"] and status["slitho_ready"], "Campus S-Litho not reachable!"

    print("\n=== 2. LOCAL GRADIENT ILT + LIVE SYNOPSYS S-LITHO SIGNOFF (L-Bend Elbow) ===", flush=True)
    l_bend = get_layout("l_bend_elbow")
    ilt_res = run_gradient_ilt(l_bend, local, signoff_engine=slitho, steps=35)
    print(f"Engine: {ilt_res.engine_name}", flush=True)
    bm, om = ilt_res.baseline.metrics, ilt_res.best.metrics
    print(f"Baseline (S-Litho): score={bm.composite_score:.2f}, EPE={bm.epe_mean_nm:.1f}nm (viol={bm.epe_violations}), L2={bm.l2_pct:.2f}%, PVB={bm.pvband_pct:.1f}%", flush=True)
    print(f"ILT Opt  (S-Litho): score={om.composite_score:.2f}, EPE={om.epe_mean_nm:.1f}nm (viol={om.epe_violations}), L2={om.l2_pct:.2f}%, PVB={om.pvband_pct:.1f}%", flush=True)
    print(f"Delta: score -{ilt_res.improvement_pct}%, EPE -{ilt_res.epe_reduction_pct}%, time={ilt_res.total_sec}s", flush=True)

    print("\n=== 3. LIVE SYNOPSYS S-LITHO AGENTIC OPC LOOP (H-Gate Pullback & Bridging) ===", flush=True)
    h_bar = get_layout("h_bar_pullback")
    ag_res = agent.run_agentic_loop(h_bar, slitho, iterations=3, use_playbook=False, use_llm=False)
    bm, om = ag_res.baseline.metrics, ag_res.best.metrics
    print(f"Baseline (S-Litho): score={bm.composite_score:.2f}, EPE={bm.epe_mean_nm:.1f}nm (viol={bm.epe_violations}), L2={bm.l2_pct:.2f}%, PVB={bm.pvband_pct:.1f}%", flush=True)
    print(f"Agentic  (S-Litho): score={om.composite_score:.2f}, EPE={om.epe_mean_nm:.1f}nm (viol={om.epe_violations}), L2={om.l2_pct:.2f}%, PVB={om.pvband_pct:.1f}%", flush=True)
    print(f"Winning Recipe: {ag_res.best_recipe}", flush=True)
    print(f"Delta: score -{ag_res.improvement_pct}%, EPE -{ag_res.epe_reduction_pct}%, evals={ag_res.total_evals}, time={ag_res.total_sec}s", flush=True)

    print("\n=== 4. LIVE SYNOPSYS S-LITHO GREY WOLF OPTIMIZER (Isolated Chrome Bar) ===", flush=True)
    iso = get_layout("isolated_bar")
    gwo_res = run_gwo_opc(iso, slitho, pack_size=5, iterations=3)
    bm, om = gwo_res.baseline.metrics, gwo_res.best.metrics
    print(f"Baseline (S-Litho): score={bm.composite_score:.2f}, EPE={bm.epe_mean_nm:.1f}nm (viol={bm.epe_violations}), L2={bm.l2_pct:.2f}%, PVB={bm.pvband_pct:.1f}%", flush=True)
    print(f"GWO Opt  (S-Litho): score={om.composite_score:.2f}, EPE={om.epe_mean_nm:.1f}nm (viol={om.epe_violations}), L2={om.l2_pct:.2f}%, PVB={om.pvband_pct:.1f}%", flush=True)
    print(f"Winning Recipe: {gwo_res.best_recipe}", flush=True)
    print(f"Delta: score -{gwo_res.improvement_pct}%, EPE -{gwo_res.epe_reduction_pct}%, evals={gwo_res.total_evals}, time={gwo_res.total_sec}s", flush=True)

    print("\n=== 5. RECURSIVE SELF-IMPROVEMENT EVOLUTION (Local 4-Layout Suite, Gen 0 -> Gen 3) ===", flush=True)
    si_res = agent.run_recursive_self_improvement(local, num_generations=3, iters_per_layout=3)
    for g in si_res["generations_run"]:
        tag = "PROMOTED" if g["promoted"] else "REVERTED"
        print(f"  Gen {g['generation']} ({tag}): base_avg={g['avg_baseline_score']} -> opt_avg={g['avg_score']}, EPE={g['avg_epe_nm']}nm, L2={g['avg_l2_pct']}%, pass={g['pass_rate_pct']}%", flush=True)

    gds_file = write_gds("data/exports/verified_h_bar_slitho.gds", ag_res.best.mask_rects, target_rects=h_bar.rects)
    print(f"\nGDS Export OK: {gds_file} ({gds_file.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
