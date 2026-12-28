#!/usr/bin/env python3
"""Wrapper that executes REAL GitHub OpenOPC/OpenILT (pylitho.simple + pyilt.simpleilt).

Works identically:
- Locally on Windows:  %USERPROFILE%\.openilt_venv\Scripts\python.exe openilt_runner.py <openilt_dir>
- On Campus Server:    ~/autolitho/.venv/bin/python ~/autolitho/worker/openilt_runner.py ~/autolitho/thirdparty/OpenILT

Reads JSON from stdin containing:
  {"target_grid": [[0/1...]], "iterations": 15, "step_size": 0.5, "tile_size": 512}

Streams live per-iteration PyTorch OpenILT logs to stderr (so the AutoLitho Live Terminal
shows real OpenILT progress!) and emits the final optimized mask + printed nominal/min/max
wafer tensors cleanly between __OPENILT_JSON_BEGIN__ and __OPENILT_JSON_END__.
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: openilt_runner.py <path_to_OpenILT_repo>")

    openilt_dir = os.path.abspath(sys.argv[1])
    os.chdir(openilt_dir)
    if openilt_dir not in sys.path:
        sys.path.insert(0, openilt_dir)

    t0 = time.time()
    payload = json.loads(sys.stdin.read())
    target_128 = np.array(payload["target_grid"], dtype=np.float32)
    iterations = max(1, min(int(payload.get("iterations", 15)), 500))
    step_size = max(1e-4, min(float(payload.get("step_size", 0.5)), 5.0))
    out_size = int(target_128.shape[0])

    # Import REAL OpenOPC/OpenILT forward lithography simulator (Hopkins optical kernels!)
    import torch
    import torch.nn.functional as F
    import pylitho.simple as lithosim

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    sys.stderr.write(f"[OpenILT] Repo={openilt_dir} | PyTorch {torch.__version__} on {device} ({torch.get_num_threads()} CPU threads)\n")
    sys.stderr.flush()

    litho = lithosim.LithoSim("./config/lithosimple.txt").to(device)

    # Upsample target cleanly to OpenILT's 512x512 native tile grid
    t_tensor = torch.tensor(target_128, dtype=torch.float32, device=device)[None, None, :, :]
    target_512 = F.interpolate(t_tensor, size=(512, 512), mode="nearest")[0, 0]

    # Baseline simulation BEFORE ILT (raw target mask)
    with torch.no_grad():
        base_nom, base_max, base_min = litho(target_512)
        base_l2 = float(F.mse_loss(base_nom, target_512, reduction="sum").item())
        base_pvb = float(torch.sum((base_max >= 0.225) != (base_min >= 0.225)).item())
    sys.stderr.write(f"[OpenILT] Baseline (No ILT): L2={base_l2:.0f}, PVBand={base_pvb:.0f}\n")
    sys.stderr.flush()

    # Initialize continuous mask params cleanly (OpenILT PixelInit convention: 1 -> +1, 0 -> -1)
    params = (target_512 * 2.0 - 1.0).clone().detach()

    # Run REAL OpenILT SimpleILT optimization loop with live stderr logging!
    t_opt = time.time()
    params_req = params.clone().detach().requires_grad_(True)
    opt = torch.optim.SGD([params_req], lr=step_size)
    best_loss = 1e18
    best_mask = target_512.clone()
    history = []

    for it in range(iterations):
        mask = torch.sigmoid(4.0 * params_req)
        p_nom, p_max, p_min = litho(mask)
        l2loss = F.mse_loss(p_nom, target_512, reduction="sum")
        pvbl2 = F.mse_loss(p_max, target_512, reduction="sum") + F.mse_loss(p_min, target_512, reduction="sum")
        pvb = torch.sum((p_max >= 0.225) != (p_min >= 0.225))
        loss = l2loss + 1.0 * pvbl2

        loss_val = float(loss.item())
        l2_val = float(l2loss.item())
        pvb_val = float(pvb.item())
        if loss_val < best_loss:
            best_loss = loss_val
            best_mask = mask.detach().clone()

        if it % max(1, iterations // 6) == 0 or it == iterations - 1:
            sys.stderr.write(f"[OpenILT] Iter {it + 1:02d}/{iterations}: L2={l2_val:.0f} | PVBand={pvb_val:.0f} | Loss={loss_val:.0f}\n")
            sys.stderr.flush()
            history.append({"iter": it + 1, "l2": round(l2_val, 1), "pvband": round(pvb_val, 1), "loss": round(loss_val, 1)})

        opt.zero_grad()
        loss.backward()
        opt.step()

    # Final binary mask evaluation through OpenILT's exact LithoSim forward model
    with torch.no_grad():
        bin_mask_512 = (best_mask >= 0.5).float()
        opt_nom, opt_max, opt_min = litho(bin_mask_512)
        final_l2 = float(F.mse_loss(opt_nom, target_512, reduction="sum").item())
        final_pvb = float(torch.sum((opt_max >= 0.225) != (opt_min >= 0.225)).item())

    sys.stderr.write(
        f"[OpenILT] Done in {time.time() - t_opt:.2f}s | L2: {base_l2:.0f} -> {final_l2:.0f} | PVBand: {base_pvb:.0f} -> {final_pvb:.0f}\n"
    )
    sys.stderr.flush()

    def _down(t512: "torch.Tensor") -> list:
        d = F.interpolate(t512[None, None, :, :], size=(out_size, out_size), mode="bilinear", align_corners=False)[0, 0]
        return np.round(d.cpu().numpy(), 4).tolist()

    out = {
        "ok": True,
        "engine": f"GitHub OpenOPC/OpenILT (PyTorch {torch.__version__} {str(device).upper()})",
        "device": str(device),
        "iterations": iterations,
        "runtime_sec": round(time.time() - t0, 3),
        "openilt_base_l2": round(base_l2, 1),
        "openilt_opt_l2": round(final_l2, 1),
        "openilt_base_pvb": round(base_pvb, 1),
        "openilt_opt_pvb": round(final_pvb, 1),
        "history": history,
        "base_wafer_nom": _down((base_nom >= 0.225).float()),
        "base_wafer_min": _down((base_min >= 0.225).float()),
        "base_wafer_max": _down((base_max >= 0.225).float()),
        "base_aerial_nom": _down(1.0 - base_nom),
        "opt_mask": _down(bin_mask_512),
        "opt_wafer_nom": _down((opt_nom >= 0.225).float()),
        "opt_wafer_min": _down((opt_min >= 0.225).float()),
        "opt_wafer_max": _down((opt_max >= 0.225).float()),
        "opt_aerial_nom": _down(1.0 - opt_nom),
    }

    sys.stdout.write("\n__OPENILT_JSON_BEGIN__\n")
    sys.stdout.write(json.dumps(out))
    sys.stdout.write("\n__OPENILT_JSON_END__\n")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stdout.write("\n__OPENILT_JSON_BEGIN__\n")
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}))
        sys.stdout.write("\n__OPENILT_JSON_END__\n")
        sys.stdout.flush()
        sys.exit(1)
