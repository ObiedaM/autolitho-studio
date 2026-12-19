"""End-to-end verification suite for AutoLitho Studio v3 (OpenILT Local/Remote, Streaming, Compact, Terminal)."""

import json
import httpx

BASE = "http://127.0.0.1:8088"


def main() -> None:
    c = httpx.Client(base_url=BASE, timeout=180.0)

    print("1. GET /api/health & /api/openilt/status", flush=True)
    h = c.get("/api/health").json()
    assert h["version"] == "3.0.0", h
    st = c.get("/api/server/status").json()
    oilt_st = c.get("/api/openilt/status").json()
    print(f"   Campus SSH: connected={st.get('connected')}, fp={st.get('host_fingerprint','')[:32]}...", flush=True)
    print(f"   OpenILT: local_ready={oilt_st['local_ready']}, remote_ready={oilt_st['remote_ready']}", flush=True)
    assert oilt_st["local_ready"], "Local Windows OpenILT not ready!"

    print("2. POST /api/optimize/stream (Live Step-by-Step Streaming Agent)", flush=True)
    step_frames = 0
    done_ok = False
    with c.stream("POST", "/api/optimize/stream", json={
        "layout_id": "h_bar_pullback",
        "engine_mode": "local",
        "solver": "agentic_opc",
        "iterations": 4,
        "use_playbook": False,
    }) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if not line.strip():
                continue
            msg = json.loads(line)
            if msg["type"] == "step":
                step_frames += 1
                assert msg["panels"] is not None, "Expected live panels on streamed step!"
            elif msg["type"] == "done":
                done_ok = True
                res = msg["result"]
                print(f"   Streamed {step_frames} live panel frames! Score {res['baseline_metrics']['composite_score']} -> {res['best_metrics']['composite_score']} (-{res['improvement_pct']}%)", flush=True)
    assert step_frames >= 4 and done_ok

    print("3. POST /api/compact/run (LOCAL Windows GitHub OpenOPC/OpenILT + Live Campus S-Litho Compare)", flush=True)
    cmp_res = c.post("/api/compact/run", json={
        "layout_id": "isolated_bar",
        "run_slitho": bool(st.get("connected")),
        "run_openilt": True,
        "run_local": False,
        "slitho_iterations": 2,
        "openilt_iterations": 6,
        "openilt_prefer_remote": False,  # Test LOCAL Windows OpenILT right on laptop!
    }).json()
    assert cmp_res["ok"]
    for run in cmp_res["runs"]:
        assert run["ok"], f"Compact engine failed: {run}"
        bm, om = run["baseline_metrics"], run["best_metrics"]
        print(f"   [{run['id']}] {run['label']} ({run['total_sec']}s): EPE {bm['epe_mean_nm']} -> {om['epe_mean_nm']} nm | L2 {bm['l2_pct']}% -> {om['l2_pct']}%", flush=True)

    print("4. GET /api/console/recent (Verify Live Terminal captured real commands)", flush=True)
    lines = c.get("/api/console/recent").json()["lines"]
    channels = sorted({ln["channel"] for ln in lines})
    print(f"   Captured {len(lines)} live terminal lines across channels: {channels}", flush=True)
    assert "OPENILT" in channels and "AGENT" in channels

    if st.get("connected"):
        print("5. POST /api/server/gui-handoff (MobaXterm X11 S-Litho GUI command)", flush=True)
        gh = c.post("/api/server/gui-handoff", json={"layout_id": "isolated_bar"}).json()
        print(f"   MobaXterm X11 cmd: {gh['mobaxterm_command']}", flush=True)
        assert gh["ok"]

    print("\nALL V3 TESTS PASSED CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
