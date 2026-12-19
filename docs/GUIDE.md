# AutoLitho Studio — Plain-English Guide & Process Glossary

New to computational lithography or onboarding onto an EDA workflow? This guide explains **everything in plain English** in 5 minutes.

---

## 1. What Is This? (The 20-Second Explanation)

**AutoLitho Studio** is a standalone Windows desktop application (`AutoLithoStudio.exe`) that **automates computational lithography (OPC, SMO, and ILT)**—running either **offline on any laptop** or **over SSH against a Linux Synopsys S-Litho server**.

Instead of a student manually opening Synopsys S-Litho over laggy MobaXterm X11, guessing mask tweaks, clicking "Run", eyeballing blurry contours, and repeating 40 times, AutoLitho:
1. Takes a target circuit shape (from a `.gds` file, `.png` image, built-in benchmark, or drawn right on screen),
2. Runs physics simulations (either **offline on your laptop** OR **live on the 64-core campus Synopsys S-Litho server via SSH**),
3. Grades every mask objectively in nanometers (`EPE`, `L2`, `PVBand`, `MRC Shots`), and
4. Uses **AI Agents + Metaheuristics + Recursive Self-Improvement** to reshape the photomask automatically until the silicon wafer prints accurately.

---

## 2. What Problem Does It Solve?

### The Physics Problem (Why You Can't Just Print the Original Shape)
When chip factories project laser light through a tiny photomask onto a silicon wafer, **light diffracts and blurs**:
- **Corner Rounding:** Sharp 90° corners come out blobby and rounded.
- **Line-End Pullback:** The tips of wires shrink backward and become too short to reach their contact vias.
- **Inner-Corner Bridging:** Inside 90° elbows fill in with extra unwanted resist, risking short circuits.
- **Process Window Drift (PVBand):** Real laser scanners jitter slightly in focus and brightness (dose). A fragile mask works at perfect focus, then shorts/breaks as soon as focus shifts by 200 nm.

**The Solution in Industry (OPC & ILT):** You intentionally **pre-distort the photomask**—adding tiny corner squares (**serifs**), end caps (**hammerheads**), inner cutouts (**mousebites**), or thin non-printing helper lines (**SRAFs / scattering bars**)—so that *after* light blurs it, the wafer prints the sharp target shape.

### The Human & Lab Problem
- Manually doing this in Synopsys S-Litho GUI over campus X11 is slow, tedious, and locks up floating licenses.
- Researchers can't access internal campus/company Synopsys servers from home or offline.
- Synopsys S-Litho is a **black-box physics engine**—you can't easily hook PyTorch gradients directly into it.

---

## 3. File Formats Demystified (What Is `.gds`, `.png`, `.slo`?)

| File Type | Plain-English Meaning | Where It Comes From / Where It Goes |
| :--- | :--- | :--- |
| **`.gds` (GDSII)** | **The Chip CAD Blueprint.** A binary vector file storing exact polygon shapes in nanometers on numbered Layers (Layer `0:0` = chrome mask, Layer `1:0` = target, Layer `2:0` = clear cutouts). | Exported from Synopsys Custom Compiler, KLayout, OpenILT (`ICCAD2013`, `gcd_45nm.gds`), or AutoLitho's **Export .GDS** button. Real fabs manufacture photomasks from `.gds` files. |
| **`.png` / `.bmp`** | **A Pixel Mask / AI Dataset Tile.** A regular black-and-white 2D image (used in AI research benchmarks like **LithoBench** and **MaskOpt**). | Drop into AutoLitho's **Data** tab, enter the physical window size (e.g. `3200 nm`), and AutoLitho converts pixels into rectangles and automatically finds every corner for OPC. |
| **`.slo`** | **The Synopsys S-Litho Optics & Chemical Recipe.** Saves the laser wavelength, lens NA, resist chemistry, film stack, and simulation setup inside S-Litho. | Lives on your remote Linux Synopsys server. AutoLitho automatically discovers all available `.slo` templates so users can pick one from a dropdown. |
| **`.autolitho.json`** | **Your Reproducible Project Snapshot.** Stores your layout, optics settings, optimized OPC recipe, notes, and AI decision trace. | Save/reopen anytime in the **Projects** tab, or share with teammates. |

---

## 4. What Are the Different Engines & Processes?

### The Two Simulation Engines
1. **Local Optical Engine (Offline — "Laptop Flight Simulator"):**
   Runs real 128×128 partially-coherent Abbe-Hopkins Fourier wave-optics math directly on your laptop CPU in **~15 milliseconds**. Needs zero internet, zero VPN, and zero Synopsys licenses. Perfect for developing, testing, and getting a strong starting mask at home.
2. **Campus Synopsys S-Litho via SSH (Online — "Real Cleanroom Physics Lab"):**
   Connects silently via pure-Python Paramiko SSH to your university Synopsys Linux server (`<campus-server-ip>`, 64 Xeon cores), launches headless `slitho Y-2026.06` (`--no-gui --adapt-omp 8`), evaluates an entire batch of masks across 3 focus/dose corners (`~0.6s/candidate`), extracts real 2D aerial intensity grids and physical developed resist contours, and immediately shuts down S-Litho so floating licenses are never held open.

### The Four Optimization Processes Inside AutoLitho
1. **Agentic AI (Closed-Loop Diagnostic OPC):**
   Inspects the simulated wafer print, detects exact failure types (`CORNER_ROUNDING`, `LINE_END_PULLBACK`, `INNER_BRIDGING`, `CD_BIAS`, `HIGH_PVBAND`), adjusts the matching OPC features (`Serifs`, `Hammerheads`, `Mousebites`, `Edge Bias`, `SRAFs`), re-simulates, and strictly **KEEPS** or **REVERTS** each attempt. Optionally calls Gemini API when `GEMINI_API_KEY` is set.
2. **Grey Wolf Optimizer (Mirjalili GWO-OPC):**
   Implements Seyedali Mirjalili's famous nature-inspired metaheuristic (*Alpha / Beta / Delta* wolf pack). Because it is a **black-box optimizer**, it requires zero PyTorch gradients and drives **real Synopsys S-Litho directly**—evaluating an entire wolf pack inside one batched S-Litho session!
3. **Gradient ILT (OpenILT Curvilinear + S-Litho Signoff):**
   Instead of rectangular serifs, treats every pixel of the mask as a continuous variable and uses analytical FFT-adjoint optical gradients to carve smooth curvilinear ILT masks in `<1s`, converts them to rectangles, and optionally sends the final mask straight into **Campus Synopsys S-Litho** for rigorous signoff verification!
4. **Recursive Self-Improvement (`Gen 0 → Gen N`):**
   Runs across a multi-layout benchmark suite, looks at which error modes still remain across *all* layouts, mutates the agent's own diagnostic policy gains (`serif_gain`, `hammerhead_gain`, `mousebite_gain`, `bias_gain`, `sraf_gain`), and promotes a new **Champion Generation** into `playbook.json` **only if benchmark-wide average score strictly drops** (automatically reverting regressions!).

---

## 5. Step-by-Step How-To

1. **Launch:** Double-click `AutoLithoStudio.exe` (installed via `AutoLithoStudio_Setup_v6.2.exe` or portable ZIP) or `start_autolitho.bat`.
2. **Connect Your Own Campus Account (`Server` tab):**
   - Enter your server Host/IP (`<campus-server-ip>`), Port `22`, your own university Student/Faculty ID, and password *(kept strictly in RAM, never saved to disk)*.
   - Click **Connect & Auto-Setup Server**. AutoLitho creates `~/autolitho/worker/` on your Linux account, uploads `slitho_worker.py`, verifies S-Litho, and lists available `.slo` templates in ~2 seconds.
3. **Load or Create a Mask (`Data` tab):**
   - Upload any `.gds` file, upload any `.png`/`.bmp` mask tile, OR draw custom chrome (`+1`) and cutout (`−1`) shapes directly on the interactive 40 nm snap grid.
4. **Optimize (`Studio` tab):**
   - Switch between **Local Optical** (at home) and **Campus S-Litho** (on campus).
   - Pick a solver (`Agentic AI`, `Mirjalili GWO`, `Adaptive OPC`, or `Gradient ILT`) and click **Run Optimization**.
   - Toggle **Optimized** vs. **Baseline (No OPC)** to visually compare the printed wafer and Error/PVBand heatmap.
5. **Export or Save (`Studio` & `Projects` tabs):**
   - Click **Export .GDS** to download the real manufacturing mask, **S-Litho Script** for a standalone reproducible Python script, or **Save Project** to archive the full run.

---

## 6. Frequently Asked Technical Questions

* **Q: "Are the Synopsys S-Litho results authentic?"**
  * **A:** Yes. In Remote S-Litho mode, AutoLitho invokes `slitho_python3` headless on your configured Linux server, injects the exact mask rectangles, runs Nominal + ±Focus/±Dose corners, and pulls back S-Litho's real 2D aerial intensity and physical developed resist contours. On Synopsys's `FIRM_Serif_Correction.slo` bar (`183.5 nm` reference serifs), our Grey Wolf Optimizer independently converged to **`192.6 nm` serifs** in 22.8 seconds.
* **Q: "Why include a Local Offline engine?"**
  * **A:** So anyone can test masks, run fast gradient ILT / Joint SMO warm-starts, and develop anywhere without needing VPN/campus Wi-Fi or tying up commercial licenses—then sign off on real S-Litho when connected.
* **Q: "Does it hog our Synopsys floating licenses?"**
  * **A:** No. The server worker enforces `--adapt-omp 8` (staying within our university license tier), queues jobs cleanly via an advisory file lock (`slitho.lock`), batches multiple candidates inside one short session, and guarantees `sl.appTerminateAll()` in a `finally` block.
* **Q: "How does this connect to INN-ILT, MaskOpt, and SPIE 2027?"**
  * **A:** We already cloned `OpenOPC/OpenILT` (`gcd_45nm.gds`, `ICCAD2013`) onto the server, built `.gds` and `.png` tile importers compatible with MaskOpt/LithoBench, and architected the optimizer cleanly so a trained **INN-ILT** neural model can plug right in as the initial mask guess (Wolf #1) before S-Litho refinement.
