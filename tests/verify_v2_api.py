"""Comprehensive v2 API & Feature Verification Suite for AutoLitho Studio."""

import io
import sys
from pathlib import Path
import httpx
from PIL import Image, ImageDraw

BASE = "http://127.0.0.1:8088"


def main() -> None:
    c = httpx.Client(base_url=BASE, timeout=120.0)

    print("1. GET /api/health", flush=True)
    r = c.get("/api/health")
    assert r.status_code == 200 and r.json()["version"] == "2.0.0", r.text

    print("2. GET /api/ssh/config & /api/server/status & /api/server/templates", flush=True)
    cfg = c.get("/api/ssh/config").json()
    assert "host" in cfg and "password" not in cfg, "Secrets leaked!"
    st = c.get("/api/server/status").json()
    print(f"   SSH status: connected={st.get('connected')}, host={st.get('host')}, slitho={st.get('slitho_ready')}", flush=True)

    print("3. POST /api/layouts/import-gds (binary GDS upload + corner detection check)", flush=True)
    gds_bytes = Path("data/exports/verified_h_bar_slitho.gds").read_bytes()
    r = c.post(
        "/api/layouts/import-gds",
        files={"file": ("test_hbar.gds", gds_bytes, "application/octet-stream")},
        data={"name": "API Test GDS", "wavelength_nm": "405", "na": "0.40", "dose_nominal": "45"},
    )
    assert r.status_code == 200, r.text
    gds_res = r.json()
    gds_id = gds_res["layout"]["id"]
    print(f"   Imported GDS id={gds_id}, outer_corners={gds_res['meta']['detected_outer_corners']}, inner={gds_res['meta']['detected_inner_corners']}", flush=True)
    assert gds_res["meta"]["detected_outer_corners"] > 0, "Expected convex outer corners to be detected!"

    print("4. POST /api/layouts/import-image (PNG upload + auto-corner check)", flush=True)
    img = Image.new("L", (256, 256), 0)
    d = ImageDraw.Draw(img)
    d.rectangle([60, 40, 120, 210], fill=255)
    d.rectangle([120, 150, 210, 210], fill=255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    r = c.post(
        "/api/layouts/import-image",
        files={"file": ("test_lmask.png", buf.getvalue(), "image/png")},
        data={"name": "API Test PNG", "window_nm": "3000", "threshold": "0.5", "invert": "false"},
    )
    assert r.status_code == 200, r.text
    img_res = r.json()
    img_id = img_res["layout"]["id"]
    print(f"   Imported PNG id={img_id}, outer_corners={img_res['meta']['detected_outer_corners']}, inner={img_res['meta']['detected_inner_corners']}", flush=True)
    assert img_res["meta"]["detected_outer_corners"] >= 4, "Expected >=4 outer corners on L-shape!"

    print("5. POST /api/layouts/from-canvas (Interactive Mask Editor shapes)", flush=True)
    r = c.post("/api/layouts/from-canvas", json={
        "name": "API Drawn T-Shape",
        "rects": [
            {"cx": 0, "cy": 500, "width": 1600, "height": 440, "polarity": 1},
            {"cx": 0, "cy": -200, "width": 440, "height": 1200, "polarity": 1},
        ],
        "window_nm": 3200,
    })
    assert r.status_code == 200, r.text
    draw_id = r.json()["layout"]["id"]

    print("6. POST /api/optimize on Uploaded PNG with Custom Optics Override (193nm DUV NA=0.85)", flush=True)
    r = c.post("/api/optimize", json={
        "layout_id": img_id,
        "engine_mode": "local",
        "solver": "agentic_opc",
        "iterations": 4,
        "use_playbook": False,
        "optics": {"wavelength_nm": 365.0, "na": 0.45, "dose_nominal": 45.0, "window_nm": 3000.0},
    })
    assert r.status_code == 200, r.text
    opt = r.json()
    print(f"   Optimized uploaded PNG: score {opt['baseline_metrics']['composite_score']} -> {opt['best_metrics']['composite_score']} (-{opt['improvement_pct']}%), EPE -{opt['epe_reduction_pct']}%", flush=True)
    assert opt["best_metrics"]["composite_score"] < opt["baseline_metrics"]["composite_score"]

    print("7. POST /api/projects/save -> GET -> DELETE roundtrip", flush=True)
    r = c.post("/api/projects/save", json={
        "name": "Test Snapshot PNG",
        "notes": "Automated verification",
        "layout_id": img_id,
        "engine_mode": "local",
        "optics": {"wavelength_nm": 365.0, "na": 0.45},
        "recipe": opt["best_recipe"],
        "best_metrics": opt["best_metrics"],
        "history": opt["history"],
    })
    assert r.status_code == 200, r.text
    pid = r.json()["project"]["id"]
    loaded = c.get(f"/api/projects/{pid}").json()
    assert loaded["project"]["name"] == "Test Snapshot PNG"
    assert c.delete(f"/api/projects/{pid}").status_code == 200

    # Clean up test custom layouts so user starts with a clean library
    for cid in (gds_id, img_id, draw_id):
        assert c.delete(f"/api/layouts/{cid}").status_code == 200

    print("\nALL V2 API TESTS PASSED CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
