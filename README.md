<p align="center">
  <img src="docs/images/banner_logo.png" alt="AutoLitho Studio v6.5.0 — Open-Source Computational Lithography EDA Workbench" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ObiedaM/autolitho-studio/releases/latest"><img src="https://img.shields.io/badge/release-v6.5.0-e5a00d?style=flat-square" alt="Release v6.5.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22b26c?style=flat-square" alt="MIT License" /></a>
  <a href="tests/verification_certificate.json"><img src="https://img.shields.io/badge/math_proofs-5%2F5_PASS-22b26c?style=flat-square" alt="5/5 Math Proofs PASS" /></a>
  <a href="#verified-proof--benchmarks"><img src="https://img.shields.io/badge/solver_matrix-90%2F90_Runs_%C2%B7_0_Shorts%2FOpens-38bdf8?style=flat-square" alt="90/90 Runs · 0 Shorts/Opens" /></a>
  <a href="https://github.com/ObiedaM/autolitho-studio/releases/latest/download/AutoLithoStudio_Setup_v6.5.0.exe"><img src="https://img.shields.io/badge/download-Windows_.exe_%26_Portable-e5a00d?style=flat-square" alt="Windows .exe & Portable" /></a>
</p>

<p align="center">
  <a href="#why-autolitho-studio">Why AutoLitho</a> ·
  <a href="#workbench-at-a-glance">Workbench</a> ·
  <a href="#core-capabilities">Capabilities</a> ·
  <a href="#verified-proof--benchmarks">Proof &amp; Benchmarks</a> ·
  <a href="#architecture--cluster-license-safety">Architecture</a> ·
  <a href="#quick-start-v650">Quick Start</a> ·
  <a href="#honest-scope--references">Scope &amp; References</a>
</p>

---

## Why AutoLitho Studio?

- **End Manual X11 Bottlenecks:** Replaces laggy, one-mask-at-a-time MobaXterm/X11 lithography loops with a fast standalone desktop workbench (`AutoLithoStudio.exe`, zero Electron bloat) that runs **100% offline** in `~50 ms/eval` and switches seamlessly to live **Synopsys S-Litho `Y-2026.06`** over embedded Paramiko SSH.
- **Zero-Short Industrial Guardrails Built In:** Every built-in OPC/SMO solver is protected by a **4-Rule Industrial MRC Guard** (closed-form bias caps, gap-safe serif clipping, SRAF clearance, open-mouth mousebites) and **ICCAD-2013 LRC Homotopy** (`0` bridging shorts and `0` pinching opens across `90/90` controlled matrix runs).
- **Mathematically Audited & Cluster-Safe:** Ships with a reproducible **5-suite proof harness** (`72/72` Parseval energy conservation, `10`-digit FFT-adjoint gradient `cos = 1.0`, `18/18` lossless GDSII round-trips) and a hardened detached `nohup` overnight daemon with strict floating-license hygiene.

---

## Workbench at a Glance

<p align="center">
  <img src="docs/images/hero_workbench.png" alt="AutoLitho Studio v6.5.0 Live Workbench — ICCAD2013 M1_test8 Curvilinear Gradient ILT (193i NA 1.35 Quasar)" width="100%" />
</p>

---

## Core Capabilities

| Subsystem | What It Does | Proven Spec (`v6.5.0`) |
| --- | --- | --- |
| **Local Abbe–Hopkins Engine** | Partially coherent `128×128` CPU FFT imaging (`13.5 nm` EUV–`436 nm`, `193i` `n=1.44` / `NA 1.35`, 6 OAI pupils, 3-corner PVBand) + 2D edge-gradient `Auto-Match`. | `~50 ms/eval` · `3.6 nm` avg EPE match vs. `193i` S-Litho · `18/18` Auto-Match parity |
| **5 Built-In Solvers** | **Agentic OPC**, **13D Joint SMO (Mirjalili GWO)**, **9D GWO**, **Adaptive Hotspot OPC**, and **FFT-Adjoint Curvilinear ILT** + live `130 ms` manual OPC sliders. | **`90/90`** runs strictly improved (`−58.7%` SMO avg; `−50.5%` ILT avg) · **`0`** shorts/opens |
| **Upstream `OpenILT` Signoff** | Runs unmodified PyTorch [`OpenOPC/OpenILT`](https://github.com/OpenOPC/OpenILT) (`32T` CPU) wrapped in `run_openilt_with_signoff()` monotonic cross-oracle verification. | Catches cross-model transfer degradation (`68.28 > 67.62` on `M1_test4`) and safely reverts |
| **4-Rule Industrial MRC** | 8-touching BFS net grouping, closed-form axis+diagonal bias cap, inter-net serif clipping & parent attachment, SRAF width cap, bias-tracked open-mouth mousebites. | **`90/90`** adversarial stress checks · `0` spacing, min-width, or chrome-hole violations |
| **ICCAD-2013 LRC Homotopy** | Zero-floor boundary SDF EPE (`0.00 nm` exact) + 8-connected nominal & process-window bridging, pinching, Betti-1 ring-hole closure, and stray-SRAF penalties. | Exact `0.00` floor · catches `100%` of injected shorts, line breaks, closed holes & stray SRAF prints |
| **Overnight `nohup` Daemon** | Queue `10–500` `.gds`/`.glp`/`.png` clips (or `+10 ICCAD`) locally or detached on Linux; close laptop and wake up to `.GDS` ZIP, CSV, RAPL telemetry & Dark/Paper PDF. | Pure-stdlib union boundary + LRC/MRC + fault-tolerant queue + 25-wave early-stop + `max_hours` cutoff |
| **GDSII I/O & CD Metrology** | Pure-Python hierarchical GDSII (`BOUNDARY`, `BOX`, `PATH`, `SREF`, `AREF`) + `4×` supersampled non-Manhattan import, RGBA PNGs, Layer `0/2` export, drag CD/NILS gauge (`0.07%` analytical NILS err) & topbar GitHub update check. | **`18/18`** lossless GDSII round-trips (`≤ 1.00 nm` / 1 DBU) · **`58/58`** unit, polygon & S-Litho contract tests |

---

## Verified Proof & Benchmarks

<p align="center">
  <img src="docs/images/proof_showcase.png" alt="Verified Visual Proof — M1_test4 MRC Guard, M1_test8 Agentic OPC, M1_test9 Adjoint Gradient ILT" width="100%" />
</p>

### Live Commercial Synopsys S-Litho `Y-2026.06` Highlights

| Benchmark Clip (Remote Cluster) | Optics / Solver | Verified S-Litho Result |
| --- | --- | --- |
| **`ICCAD 2013 M1_test6`** | `193i NA 1.35` Auto-Match `Quasar` → **Joint 13D SMO** | Score `94.4 → 77.3` (Auto-Match `−18.1%`, PVB `−33.9%`) → **`60.4`** · EPE **`14.3 → 6.9 nm`** (`−52.0%`) · Viols **`180 → 17`** (`−90.6%`) |
| **`ICCAD 2013 M1_test4`** | `193i NA 1.35 Quasar` → **Joint 13D SMO** (`15` shots) | Score **`97.9 → 60.0`** (`−38.7%`) · EPE **`15.6 → 7.7 nm`** (`−50.5%`) · Viols **`94 → 15`** (`−84.0%`) · PVB `44.7% → 27.4%` |
| **`193i Contact / Via Array`** | `193i NA 1.35` → **Mirjalili GWO (9D)** | Score **`160.0 → 80.4`** (`−49.8%`) · L2 **`79.7% → 23.4%`** |
| **`T-Junction Interconnect`** | `405 nm` → **Joint 13D SMO** (`Quasar σ 0.29/0.73`) | Lowest absolute S-Litho score **`61.6`** · Mean EPE **`41.4 nm`** · `58` viols · `11.0%` PVB (`13` shots) |
| **`H-Gate` & Calibration** | Local Abbe–Hopkins vs. Live S-Litho (`193i` & `405 nm`) | `193i` mean `|ΔEPE|` = **`3.6 nm`** (`M1_test4` `2.2 nm`, `M1_test6` `4.9 nm`, `~22×` faster) · `405 nm` mean **`4.2 nm`** (`H-Gate` `0.1 nm`, `80%` Wafer IoU) |

### Automated 5-Suite Mathematical Proof Scorecard

Regenerate [`tests/verification_certificate.json`](tests/verification_certificate.json) (`ALL_SUITES_PASSED`) locally at any time with `python tests/verify_all_proofs.py` — backed by `58/58` additional GDSII/polygon, analytical NILS, FastAPI, packaging & Synopsys S-Litho C-API contract tests in `tests/`. Full equations are documented in [`docs/ALGORITHMS_AND_PHYSICS.md`](docs/ALGORITHMS_AND_PHYSICS.md).

| Proof Suite | Status | Verified Certificate Metrics (`v6.5.0`) |
| --- | :---: | --- |
| **1 · Optical Physics & Adjoint** | **PASS** | `72/72` Parseval energy checks (`max_err = 5.96e-8`); `193i` polarization `TE = Azi (0.9058) > Unpol (0.8781) > TM (0.8505)`; Rayleigh cutoff `0.000` vs `1.131`; defocus symmetry `2.38e-7`; FFT-adjoint FD **`cos = 1.0000000000`** (`rel_err ≤ 7.97e-8`). |
| **2 · Zero-Floor SDF & LRC** | **PASS** | Exact print `0.00`; ±1 px EPE `12.50 / 12.61 nm`; `M1_test4` 2-short injection `183.67` (`bridges=2`); break `pinch=1`; stray SRAF `1`; daemon exact `0.00` vs bridged `1401.57`. |
| **3 · 4-Rule Industrial MRC** | **PASS** | **`90/90`** adversarial stress checks (`18` masks × `5` maxed recipes, `46` active interventions): **`0`** spacing, min-width, SRAF, or mousebite chrome-hole violations; closed-form bias exact to `1.14e-13 nm`. |
| **4 · `18×5` Solver Matrix + OpenILT** | **PASS** | **`90/90`** runs strictly improved across all 8 built-ins + 10 ICCAD-2013 clips, **`0`** introduced bridges/pinches; `OpenILT` `M1_test4` mismatch safely reverted (`68.28 > 67.62`, `0` shorts). |
| **5 · GDSII, Parity & QA** | **PASS** | **`18/18`** lossless GDSII round-trips (`≤ 1.00 nm` / 1 DBU, Layers `0` & `2`); **`18/18`** app-vs-daemon Auto-Match parity; `0` double-minus bugs; bilinear CD/NILS spread **`0.0000`**. |

---

## Architecture & Cluster License Safety

<p align="center">
  <img src="docs/images/architecture.png" alt="AutoLitho Studio v6.5.0 System Architecture — Local Workstation, Embedded Paramiko SSH, Linux Synopsys Cluster" width="100%" />
</p>

- **Zero Leaked Floating Licenses:** Headless cluster jobs enforce cross-user `flock`, hard-cap `--adapt-omp ≤ 8`, handle `SIGTERM`/`SIGHUP`, execute `sl.appTerminateAll()` inside `finally` blocks, and include a 1-click **Release Stray Licenses** watchdog.
- **RAM-Only Secrets & Localhost Isolation:** SSH passwords and optional Gemini keys stay strictly in RAM (never written to disk), CORS and WebSocket PTY origins are restricted to `127.0.0.1`/`localhost`, and all remote SSH arguments are `shlex.quote`-hardened.
- **Isolated User Storage & DPI-Safe Windowing:** App binaries install into `%LOCALAPPDATA%\Programs\AutoLithoStudio` while user masks, projects, and overnight batches live safely in `%LOCALAPPDATA%\AutoLithoStudio` across upgrades, with Win32 DPI-aware maximize persistence.
- **Lean & Auditable:** Pure Python (FastAPI + NumPy + PyWebView) and zero-build vanilla HTML/CSS/JS — no Electron runtime bloat.

---

## Quick Start (`v6.5.0`)

### 1. Windows 1-Click Installer *(Recommended — No Python Required)*
Download and run **[`AutoLithoStudio_Setup_v6.5.0.exe`](https://github.com/ObiedaM/autolitho-studio/releases/latest/download/AutoLithoStudio_Setup_v6.5.0.exe)** *(per-user install, no Admin/UAC prompt needed, Desktop & Start Menu shortcuts + clean Windows Uninstaller)*.

### 2. Windows Portable ZIP *(Zero Installation)*
Download **[`AutoLithoStudio_v6.5.0_Windows_Portable.zip`](https://github.com/ObiedaM/autolitho-studio/releases/latest/download/AutoLithoStudio_v6.5.0_Windows_Portable.zip)**, extract anywhere, and double-click **`AutoLithoStudio.exe`**.

### 3. Developer Python Install *(Windows / macOS / Linux)*
```bash
git clone https://github.com/ObiedaM/autolitho-studio.git
cd autolitho-studio
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python desktop_app.py   # Native desktop window (or `python run.py` -> http://127.0.0.1:8088)
python tests/verify_all_proofs.py   # Optional: run full 5-suite verification certificate
```

> **Optional Synopsys S-Litho SSH Setup:** Open **`Advanced → Server`**, enter your Linux cluster host, username, and RAM-only password (or SSH key), and click **`Connect & Auto-Setup Server`** to deploy `~/autolitho/worker/slitho_worker.py` automatically.

---

## Honest Scope & References

> **Physical & Architectural Scope:** The offline `LocalOpticalEngine` uses a 2D Kirchhoff thin-mask, a passive scalar high-NA polarization proxy (`TE == Azimuthal`), and paraxial Fresnel defocus for fast clip-level optimization; rigorous 3D Richards–Wolf vector optics, M3D mask shadowing, EUV stochastics, and Dill ABC / PEB resist chemistry are deferred to live **Synopsys S-Litho** signoff. All 10 core subsystems (5 built-in solvers, Abbe–Hopkins engine, 4-Rule MRC, LRC homotopy, GDSII I/O, detached daemon, proof harness) are written from scratch; only the optional 6th solver invokes unmodified upstream [`OpenOPC/OpenILT`](https://github.com/OpenOPC/OpenILT).

1. **Hopkins, H. H. (1953).** *On the diffraction theory of optical images.* Proc. R. Soc. Lond. A 217(1130), 408–432 · [DOI: 10.1098/rspa.1953.0071](https://doi.org/10.1098/rspa.1953.0071)
2. **Mack, C. A. (2007).** *Fundamental Principles of Optical Lithography.* John Wiley & Sons · [DOI: 10.1002/9780470723876](https://doi.org/10.1002/9780470723876)
3. **Poonawala, A. & Milanfar, P. (2007).** *Mask design for optical microlithography—an inverse imaging problem.* IEEE TIP 16(3), 774–788 · [DOI: 10.1109/TIP.2006.891332](https://doi.org/10.1109/TIP.2006.891332)
4. **Banerjee, S., Li, Z., & Nassif, S. R. (2013).** *ICCAD-2013 CAD contest in mask optimization and benchmark suite.* IEEE/ACM ICCAD, 271–274 · [DOI: 10.1109/ICCAD.2013.6691131](https://doi.org/10.1109/ICCAD.2013.6691131)
5. **Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014).** *Grey Wolf Optimizer.* Adv. Eng. Softw. 69, 46–61 · [DOI: 10.1016/j.advengsoft.2013.12.007](https://doi.org/10.1016/j.advengsoft.2013.12.007)
6. **Zheng, S., Yu, B., & Wong, M. D. F. (2023).** *OpenILT* (IEEE ASICON, [DOI: 10.1109/ASICON58565.2023.10396314](https://doi.org/10.1109/ASICON58565.2023.10396314)) & *LithoBench* (NeurIPS 2023, [DOI: 10.52202/075280-1315](https://doi.org/10.52202/075280-1315))

**Built by [Obieda Hassouneh (@ObiedaM)](https://github.com/ObiedaM)** · Released under the **[MIT License](LICENSE)** · Full mathematical proofs in **[`docs/ALGORITHMS_AND_PHYSICS.md`](docs/ALGORITHMS_AND_PHYSICS.md)**.
