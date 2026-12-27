# AutoLitho Studio

**Open-Source Computational Lithography EDA Workbench — Automated OPC, Joint Source-Mask Optimization (SMO), Real CD Cutline Metrology, Synopsys S-Litho SSH Orchestration & Overnight Linux Batch Engine**

[![Release](https://img.shields.io/badge/release-v6.4.0-e5a00d?style=flat-square)](https://github.com/ObiedaM/autolitho-studio/releases/latest)
[![Download Windows Installer](https://img.shields.io/badge/download-Windows%20Installer%20(.exe)-e5a00d?style=flat-square)](https://github.com/ObiedaM/autolitho-studio/releases/latest/download/AutoLithoStudio_Setup_v6.4.0.exe)
[![License](https://img.shields.io/badge/license-MIT-22b26c?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-38bdf8?style=flat-square)
![Platform](https://img.shields.io/badge/platform-Windows%20Desktop%20%7C%20Linux%20SSH-27272a?style=flat-square)
![EDA](https://img.shields.io/badge/EDA-Synopsys%20S--Litho%20%7C%20OpenILT%20%7C%20ICCAD%202013-18181b?style=flat-square)

> **Built by [Obieda Hassouneh (@ObiedaM)](https://github.com/ObiedaM)** to replace slow, manual X11 GUI lithography iterations with a modern, standalone desktop workstation usable both **offline on any laptop** and **live against multi-core Linux Synopsys S-Litho servers**.

![AutoLitho Studio v6.2 Workbench — Joint SMO, Amber OPC & Live CD Cutline Metrology](docs/images/workbench_smo.png)

---

## 1. The Problem & Why We Built AutoLitho Studio

When manufacturing microchips, UV light (`405 nm`, `248 nm`, `193 nm` immersion) shines through a microscopic stencil (**Photomask**) onto silicon photoresist (**Wafer**). Because circuit features are near or below the diffraction limit, sharp 90° corners round off, line ends shrink (**pullback**), and adjacent wires merge (**bridging**).

To prevent chip failure, computational lithography engineers pre-distort the **photomask** (Optical Proximity Correction **OPC** / Inverse Lithography **ILT**) and shape the scanner's **illumination pupil** (**Source-Mask Optimization, SMO**) until the simulated wafer print matches the original chip design.

**What university labs struggle with today:**
- Running commercial tools like **Synopsys Sentaurus Lithography (S-Litho)** manually over MobaXterm X11 forwarding is slow, laggy, and one-mask-at-a-time.
- Comparing metaheuristic optimizers (e.g., **Mirjalili Grey Wolf Optimizer**), open-source PyTorch solvers (**`OpenOPC/OpenILT`**), and commercial **Synopsys S-Litho** requires custom glue code and fragile SSH workflows.
- Students cannot easily queue 50–500 chip clips overnight on a shared campus Linux server without risking leaked floating licenses.

**How AutoLitho Studio solves it:**
Inspired by industry EDA platforms (**Synopsys S-Litho**, **GenISys LAB**, **ASML Brion Tachyon SMO**, **Siemens Calibre**), AutoLitho packages the entire closed-loop workflow into a **single standalone Windows application** (`AutoLithoStudio.exe` — zero Python or MobaXterm required for end users) with embedded Paramiko SSH, real Abbe-Hopkins offline physics, live Synopsys S-Litho orchestration, detached Linux overnight execution, and strict floating-license hygiene.

---

## 2. System Architecture

```mermaid
flowchart TB
    subgraph Client["Standalone Desktop App (Windows .exe / Browser)"]
        UI["4-Stage EDA Interface (Simple Default | Advanced Mode)<br/>Work · Overnight · Bench · Server"]
        API["FastAPI Backend + WebSocket PTY + NDJSON Streaming"]
        LOC["Local Abbe-Hopkins Wave-Optics Engine<br/>(Conventional / Annular / Dipole / Quadrupole / Quasar · ~20ms)"]
        OPT["Optimizers: Agentic OPC · Mirjalili GWO · Joint 13D SMO<br/>Adaptive OPC · Adjoint Gradient ILT"]
        BATCH["Overnight Batch Manager + Checkpointing + Morning Reports"]
        DATA["Isolated User Data (%LOCALAPPDATA%/AutoLithoStudio)<br/>My Masks · Projects · Batches · Exports · Window State"]
        UI <--> API
        API <--> LOC
        API <--> OPT
        API <--> BATCH
        API <--> DATA
    end

    subgraph Server["Campus 64-Core Linux Server (Embedded Paramiko SSH)"]
        SL["slitho_worker.py -> Synopsys S-Litho Y-2026.06<br/>(--no-gui --adapt-omp <=8 · flock · sl.appTerminateAll)"]
        OILT["openilt_runner.py -> GitHub OpenOPC/OpenILT<br/>(PyTorch CPU 32-Thread Hopkins Kernels)"]
        DAEMON["batch_daemon.py (nohup Detached Overnight Runner)<br/>Close laptop -> Runs all night -> Checkpoints .GDS & CSV"]
        X11["Optional Physical S-Litho Qt GUI Handoff (X11 .slo)"]
    end

    API -- "Paramiko SSH / SFTP / Live PTY" --> SL
    API -- "Paramiko SSH" --> OILT
    BATCH -- "nohup Detached Launch" --> DAEMON
    API -- "ssh -Y (Optional)" --> X11
```

---

## 3. Core Features & Visual Showcase

### 3.1 Clean Simple Mode + 4-Stage EDA Workbench
- **Simple Mode (Default on Launch):** Fits cleanly on a single `1366×768` screen with zero sidebar clutter—**My Masks** separated cleanly from **Built-In Samples** so demo files never clash with your own `.gds` / `.png` layouts.
- **Advanced Mode (1 Click):** Reveals 4 logical EDA stages (**`Work`**, **`Overnight`**, **`Bench`**, **`Server`**) with contextual sub-tabs.
- **Remembered Centered Window:** Automatically fits your monitor work area (never crooked or off-screen) and remembers exact window placement between sessions.

### 3.2 Per-Mask Smart Exposure (`Auto-Match`) & Live Illumination Pupil
Every chip layout prefers a specific scanner wavelength, NA, and off-axis illumination source. Clicking **`Auto-Match`** analyzes minimum feature CD, inter-feature gap, and X/Y orientation via the Rayleigh criterion ($R \approx 0.5\lambda/\text{NA}$) to select the optimal scanner (**405 nm i-Line**, **248 nm KrF**, **193 nm ArF Dry**, or **193i Water Immersion `n=1.44, NA=1.35`**) and illumination pupil (**Conventional**, **Annular**, **Dipole-X**, **Dipole-Y**, **Quadrupole**, **Quasar**) with a live pupil preview.

![Per-Mask Auto-Match Exposure rescuing ICCAD 2013 M1_test1 from 92.6% blob to 5.0% L2 error](docs/images/smart_exposure.png)

### 3.3 Joint Source-Mask Optimization (`SMO · Mirjalili GWO`) & Live Manual OPC Sliders
- **13D Joint SMO:** Co-optimizes 4 illumination source parameters (`source_type`, $\sigma_{out}$, $\sigma_{in}$, pole angle) AND 9 photomask OPC knobs (`edge_bias`, `serif_size/offset`, `hammerhead_ext/flare`, `mousebite_size/offset`, `sraf_width/shift`) simultaneously via **Mirjalili's Grey Wolf Optimizer**.
- **Live Real-Time Manual Sliders:** Click **`Amber = OPC ✎`** on Panel 02 to drag any of the 9 color-coded sliders (**Amber** = added Serifs, Hammerheads & SRAFs; **Red** = clear Mousebite cutouts; **Gray** = Edge Bias) and watch both photomask and printed wafer respond in `130 ms`.

![Live Real-Time Manual OPC Sliders controlling Amber Serifs, SRAFs and Red Mousebites](docs/images/manual_opc_sliders.png)

### 3.4 Real Semiconductor CD Cutline Metrology & Exact Part Dimensions
- **Drag across any bar or gate** on any silicon panel to slice the simulated light intensity and resist grids—returning **Target CD**, **Mask CD**, **Wafer CD**, **`ΔCD` (nm)**, **Focus/Dose CD Swing**, **NILS (Normalized Image Log-Slope)**, and a live **1D Aerial Intensity cross-section curve**.
- Click **`Dimensions`** for an instant tabular readout of every target piece and added OPC feature (`Width × Height`, center `(x, y)`, role, and area in `µm²`).

### 3.5 Overnight Autonomous Batch Queue (Local OR Detached Linux Server!)
- Drop **10–500 `.gds`, `.glp`, `.png`, or `.bmp` masks** at once (or click **`+10 ICCAD`** for all 10 bundled **ICCAD 2013 Metal-1** benchmarks), toggle **`Auto-Match Exposure per mask`**, set a **Max Time Budget (hours)**, and run locally OR **Detached on Campus Linux Server (`nohup`)** so you can close your laptop and wake up to:
  - **Detailed Morning HTML Report** (Executive KPIs, SVG Before/After EPE Bar Chart, quantitative table, and per-mask 4-panel visual inspection cards with winning OPC/SMO recipes),
  - **Morning CSV** (Excel / SPIE paper ready), and
  - **All Optimized `.GDS` Masks (`.ZIP`)**.

![Overnight Autonomous Batch Queue with 4-Stage EDA Sidebar](docs/images/overnight_batch.png)

### 3.6 Physics Calibration Benchmark & Unforgeable Campus Server Proof
- **Side-by-Side Compare & Calibration (`Bench`):** Compare **Synopsys S-Litho** vs. **GitHub `OpenOPC/OpenILT`** on the same layout, or benchmark **Local Abbe-Hopkins vs. Synopsys S-Litho** (`~4.2 nm` mean EPE agreement at **`77×` local speedup**!).
- **Glass-Box Wire Proof, Full Interactive Campus Shell & Physical X11 GUI (`Server`):** Inspect outbound SSH JSON, live remote Linux PID, `SL_App_Get_Version`, checked-out `SL_ELITE` / `SL_ELITE_DP` license keys, saved `.slo` path, and raw floating-point wafer contours—or launch the **real physical Synopsys S-Litho Qt GUI** over X11 in 1 click.

![Local Optical vs Synopsys S-Litho Calibration Benchmark](docs/images/benchmark_calibration.png)

---

## 4. Verified Engineering Results

| Benchmark Experiment | Physics Engine | Measured Result | Runtime |
| --- | --- | --- | --- |
| **193i Metal-1 Logic Clip · Detached Daemon** | Live Synopsys S-Litho `Y-2026.06` (`193i NA 1.35 Dipole-X`) | SymEPE `182.2 → 88.3 nm` (`−51.6%`) · Hydrated L2 `28.6% → 21.7%` (zero wire pinching / symmetric guard) | `29.4 s` |
| **T-Junction · Joint SMO (13D)** | Live Synopsys S-Litho `Y-2026.06` | Score `167.4 → 61.6` (`−63.2%`) · Mean EPE `127.4 → 41.4 nm` (`−67.5%`) · Violations `268 → 58` (`Quasar σ 0.29/0.73`) | `143.7 s` |
| **ICCAD 2013 `M1_test5` · 193i Quasar** | Live Synopsys S-Litho `Y-2026.06` (`n=1.44, NA 1.35`) | Score `38.9` · Mean EPE `28.4 nm` · L2 `8.44%` · PVBand `5.2%` (vs. OpenILT `41.5 nm` EPE / `19.6%` L2) | `56.3 s` |
| **H-Gate · Agentic OPC** | Live Campus Synopsys S-Litho `Y-2026.06` | Score `122.9 → 72.3` (`−41.2%`) · Mean EPE `92.1 → 44.5 nm` (`−51.7%`) · L2 `30.1% → 14.9%` | `18.6 s` |
| **Isolated Bar · Mirjalili GWO** | Live Campus Synopsys S-Litho `Y-2026.06` | Score `79.7 → 51.1` (`−35.9%`) · L2 `12.8% → 6.3%` (`192.6 nm` serifs vs. Synopsys `183.5 nm` ref) | `22.8 s` |
| **Dense 3-Line · Joint SMO (13D)** | Local Abbe-Hopkins (Mirjalili GWO) | Score `147.9 → 65.2` (`−55.9%`) · Mean EPE `90.5 → 37.6 nm` (discovered `Quasar` `σ 0.41/0.95`) | `1.8 s` |
| **ICCAD 2013 `M1_test1` Auto-Match** | `405nm/0.40` → `193i NA 1.35 Dipole-Y` | Score `297.9 → 37.5` · L2 **`92.6%` (melted blob) → `5.0%` (resolved wires)** | `0.03 s` |
| **H-Gate Direct Compare** | Campus S-Litho + Server 32T `OpenILT` | S-Litho EPE `92.1 → 44.1 nm` (`19.9 s`) vs. Server OpenILT EPE `54.2 → 44.8 nm` (`3.4 s`) | `23.3 s` |
| **Engine Calibration (`H-Gate`)** | Local Abbe-Hopkins vs. Synopsys S-Litho | Mean EPE `92.0 nm` vs. `92.1 nm` (`Δ 0.1 nm`) across 4 layouts (`Δ 4.2 nm` avg, `77×` faster) | `< 0.1 s` |

---

## 5. Download & Install (For Everyone)

### Option A — Windows 1-Click Installer *(Recommended — Zero Python Needed)*
1. Download **[`AutoLithoStudio_Setup_v6.4.0.exe`](https://github.com/ObiedaM/autolitho-studio/releases/latest/download/AutoLithoStudio_Setup_v6.4.0.exe)** *(or browse all assets on the [Releases page](https://github.com/ObiedaM/autolitho-studio/releases/latest))*.
2. Double-click to run the Setup Wizard:
   - Installs cleanly per-user into `%LOCALAPPDATA%\Programs\AutoLithoStudio` *(no Admin/UAC prompt required)*,
   - Keeps all your own masks, projects, settings, and overnight results isolated in `%LOCALAPPDATA%\AutoLithoStudio` so app upgrades never touch your files,
   - Adds a **Desktop Shortcut**, **Start Menu entry**, and clean **Windows Apps Uninstaller**.

### Option B — Windows Portable ZIP *(No Installation)*
1. Download **[`AutoLithoStudio_v6.4.0_Windows_Portable.zip`](https://github.com/ObiedaM/autolitho-studio/releases/latest/download/AutoLithoStudio_v6.4.0_Windows_Portable.zip)**.
2. Extract anywhere and double-click **`AutoLithoStudio.exe`**.

### Option C — Run From Source *(Windows / macOS / Linux)*
```bash
git clone https://github.com/ObiedaM/autolitho-studio.git
cd autolitho-studio
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Launch native desktop window (Windows/macOS/Linux):
python desktop_app.py

# Or launch web server in your browser at http://127.0.0.1:8088:
python run.py
```

### Connecting to Your University Synopsys S-Litho Server (Optional)
AutoLitho works **100% offline** out of the box using its built-in Abbe-Hopkins optical engine. If your university has a Linux Synopsys S-Litho server:
1. Click **`Advanced` → `Server`** in the app.
2. Enter your server IP/hostname, Linux username, and password *(kept strictly in RAM, never written to disk)* or SSH private key path.
3. Click **`Connect & Auto-Setup Server`** — AutoLitho deploys `~/autolitho/worker/slitho_worker.py` into your own home directory automatically and verifies hardware & licenses.

---

## 6. Security, License Safety & Architecture Principles

- **RAM-Only Secrets:** SSH passwords and optional Gemini API keys are never persisted to disk and clear immediately on exit (or via 1-click **Clear RAM Password**).
- **Zero Leaked Floating Licenses:** Headless Synopsys runs hard-cap threads (`--adapt-omp <= 8`), serialize via Linux `flock`, always execute `sl.appTerminateAll()` inside `finally`, and include a 1-click **Release Stray Licenses** watchdog.
- **Isolated User Storage:** Application binaries and user data live in separate directories so updates never overwrite or clash with user `.gds` files, projects, or overnight runs.
- **Compact & Auditable:** Total source code is **`~3 MB`** (pure Python + vanilla HTML/CSS/JS—no heavy Node/Electron bloat).

---

## 7. Repository Structure

```text
autolitho-studio/
├── desktop_app.py                 # Native PyWebView desktop shell (centered + remembers window bounds)
├── run.py                         # Headless / browser server entrypoint (http://127.0.0.1:8088)
├── requirements.txt               # Python dependencies
├── backend/
│   ├── app.py                     # FastAPI REST, NDJSON streaming & WebSocket SSH PTY server
│   ├── batch_runner.py            # Overnight batch queue, disk checkpointing & Morning HTML/ZIP reports
│   ├── gds_io.py / gds_writer.py  # Pure-Python binary GDSII, ICCAD .glp & bitmap mask I/O
│   ├── metrics.py                 # EPE, L2, PVBand, MRC & physical hotspot diagnostics
│   ├── ssh_manager.py             # Multi-user Paramiko SSH, SFTP & 1-click worker bootstrap
│   ├── engines/                   # local_physics.py (Abbe-Hopkins OAI), slitho_ssh.py, openilt_bridge.py
│   ├── optimizers/                # opc_recipe.py (9 physical knobs) & solvers.py (GWO, Joint 13D SMO, Gradient ILT)
│   ├── agent/                     # Deterministic Physics Diagnostic Agent + optional Gemini 2.5 Flash + Playbook
│   ├── layouts/library.py         # Benchmark geometry & Per-Mask Rayleigh Smart Exposure recommender
│   └── benchmarks/ICCAD2013/      # Bundled ICCAD 2013 Metal-1 contest clips (M1_test1..10.glp)
├── server_worker/
│   ├── slitho_worker.py           # Headless Synopsys S-Litho batch & exposure worker
│   ├── openilt_runner.py          # GitHub OpenOPC/OpenILT PyTorch runner bridge
│   └── batch_daemon.py            # Detached Linux (nohup) overnight daemon
├── frontend/                      # Cleanroom Obsidian & Safelight Amber UI (zero build step)
├── docs/                          # ARCHITECTURE.md, GUIDE.md, ALGORITHMS_AND_PHYSICS.md & screenshots
├── scripts/                       # build_exe.py, build_installer.py, make_icon.py
├── tests/                         # End-to-end verification scripts
└── LICENSE                        # MIT License
```

---

## 8. Credits & Academic References

- **Author & Lead Developer:** **Obieda Hassouneh** ([@ObiedaM](https://github.com/ObiedaM))
- **Academic & Open-Source Foundations:**
  - **OpenOPC / OpenILT** ([OpenOPC/OpenILT](https://github.com/OpenOPC/OpenILT)) — PyTorch inverse lithography kernels & ICCAD 2013 Metal-1 contest benchmarks
  - **LithoBench** ([shelljane/lithobench](https://github.com/shelljane/lithobench)) — Computational lithography benchmark suite
  - **Seyedali Mirjalili et al.** (*Advances in Engineering Software*, 2014) — Grey Wolf Optimizer (GWO) formulation adapted for OPC & 13D Joint SMO
  - **Synopsys Sentaurus Lithography (S-Litho)** — Industrial optical & resist simulation ground truth via official `slitho_python3` API
