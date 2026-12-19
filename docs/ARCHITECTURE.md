# AutoLitho Studio — System Architecture

**Author:** Obieda Hassouneh (@ObiedaM)  
**Target Server Environment:** Multi-Core Linux Synopsys Cluster (optional via Paramiko SSH; runs 100% offline locally)  
**Supported EDA Toolchains:** Local Abbe-Hopkins Wave Optics, Synopsys Sentaurus Lithography (`slitho`), GitHub `OpenOPC/OpenILT`

---

## 1. Problem Statement

Conventional Optical Proximity Correction (OPC) and Inverse Lithography Technology (ILT) rely heavily on manual GUI iterations over X11—tuning edge biases, corner serifs, hammerheads, mousebites, and sub-resolution assist features (SRAFs) by hand while manually checking contours and Focus-Exposure process windows.

**AutoLitho Studio** replaces that manual loop with an **autonomous, closed-loop agentic AI & optimization platform** that:
1. Runs locally on any student/researcher laptop (even off-campus) via a fast Abbe-Hopkins optical engine.
2. Automatically injects headless batch jobs over SSH into any user-configured Linux Synopsys server to run **real Synopsys Sentaurus Lithography** with zero GUI overhead and strict floating-license cleanup.
3. Implements **Recursive Self-Improvement** across standardized IC layout benchmarks, evolving both per-layout OPC recipe priors and optimizer diagnostic policies across generations (`Gen 0 → Gen N`).

---

## 2. Dual-Engine Execution Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Local Workstation (Windows/Linux/Mac — Works Off-Campus & On-Campus)    │
│                                                                         │
│  [AutoLitho Studio Web UI]  ◄──HTTP──►  [FastAPI Orchestrator]          │
│   • 4-Panel Silicon Inspector            • Spatial Hotspot Classifier   │
│   • Convergence & Gen Curves             • Agentic OPC + Mirjalili GWO  │
│   • Manual OPC Lab & Exports             • OpenILT Adjoint-Gradient ILT │
│   • GDSII & S-Litho Script DL            • Persistent Playbook Memory   │
│                                                                         │
│  [Local Abbe-Hopkins Optical Engine]     [SSH Job Injector]             │
│   • 128×128 FFT partial coherence         • Passwordless ED25519 SSH    │
│   • Offline 3-corner PVBand (~15ms)       • Batched JSON-over-SSH RPC   │
└──────────────────────────────────────────────────┬──────────────────────┘
                                                   │ (Campus Wi-Fi)
                                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Remote Linux Synopsys Server (Multi-Core Xeon · Optional SSH)           │
│  ~/autolitho/worker/slitho_worker.py (via slitho_python3 3.11.4)        │
│   • Single headless S-Litho handle per batch (--no-gui --adapt-omp 8)   │
│   • Advisory flock (~/autolitho/slitho.lock) prevents license collision │
│   • Injects additive chrome (Layer 0:0) + clear mousebites (Layer 1:0)  │
│   • Runs Nominal + Min/Max Focus-Exposure corners (~0.6s/candidate)     │
│   • Returns real 2D Aerial Intensity grids + physical Resist Contours   │
│   • Guaranteed sl.appTerminateAll() in finally block                    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Alignment with Lab Research Directions

| Research Topic | How AutoLitho Implements It |
| :--- | :--- |
| **Synopsys S-Litho Automation** | Native `slitho_python3` C-API headless batch worker (`SL_Layout_Add_Rectangle`, `SL_Export_Get_Data_2D`, `SL_Contour_Collector_Get_Data`) running ~0.6s per 3-corner candidate. |
| **Metaheuristic Black-Box Optimization (Mirjalili)** | Built-in **Grey Wolf Optimizer (GWO-OPC)** driving black-box Synopsys S-Litho directly where analytical gradients do not exist, evaluating each wolf pack in one batched session. |
| **OpenILT / Curvilinear ILT** | Cloned `OpenOPC/OpenILT` on server (`~/autolitho/thirdparty/OpenILT`, including `gcd_45nm.gds` and `ICCAD2013`) plus built-in CPU FFT-adjoint **Gradient ILT** with automatic **S-Litho Rigorous Signoff**. |
| **MaskOpt / LithoBench Benchmarking** | Standardized 6-layout benchmark suite (Isolated Bar, H-Gate, 90° Elbow, Dense 3-Line Grating, T-Junction, 2×2 Via/Contact Array) scored with `L2`, `EPE (nm)`, `PVBand (nm² / %)`, and `MRC Shot Count`. |
| **Agentic AI & Recursive Self-Improvement** | Closed-loop hotspot diagnosis (`CORNER_ROUNDING`, `LINE_END_PULLBACK`, `INNER_BRIDGING`, `CD_BIAS`, `HIGH_PVBAND`) → recipe mutation (optional Gemini LLM + physics policy) → monotonic Keep/Revert → multi-generation policy evolution saved in `data/playbook.json`. |

---

## 4. Next Research Extensions (SPIE 2027 Roadmap)

1. **INN-ILT / Neural Warm-Start Integration:** Train an Invertible Neural Network (INN-ILT) or LithoBench `CFNO`/`DOINN` surrogate on GPU, export lightweight ONNX/PyTorch weights, and use neural mask predictions as Wolf #1 / initial seed for S-Litho refinement.
2. **MaskOpt 45nm / ICCAD2013 GDS Ingestion:** Extend the layout loader to ingest arbitrary `.gds` clips from `gcd_45nm.gds`, `ICCAD2013`, and `MaskOpt` directly into `SL_File_Load_Layout`.
3. **Proteus LX Full-Chip Verification Hook:** Wrap `/opt/synopsys/proteus_lx/V-2023.12-1/bin/proteus <job>.pjx` as a third signoff engine alongside S-Litho and OpenILT.
