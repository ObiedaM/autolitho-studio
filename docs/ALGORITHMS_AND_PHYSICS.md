# AutoLitho Studio v6.3 — Algorithms, Optical Physics Proofs & Reference Dossier

**Prepared for Computational Lithography Research & Publication Workflows**  
**Repository:** https://github.com/ObiedaM/autolitho-studio · **License:** MIT

> [!IMPORTANT]
> **Full Provenance Transparency ("Did we write it from scratch or download it from GitHub?")**  
> **Five of the six** optimization algorithms in **Automate Photomask**, plus the **Abbe-Hopkins optical engine**, **9-knob parametric OPC geometry generator**, **Auto-Match Rayleigh recommender**, **binary GDSII I/O**, **CD cutline metrology**, and **Synopsys S-Litho SSH orchestrator** were **implemented from scratch in Python/NumPy** directly from published academic equations.  
> Only **one** method — **`GitHub OpenOPC/OpenILT (PyTorch)`** — clones and invokes an external GitHub solver (`OpenOPC/OpenILT`) as an open-source reference baseline for side-by-side benchmarking.

---

## 1. Provenance & Implementation of Every Algorithm in "Automate Photomask"

| UI Method Name                                              | Origin: Scratch vs. GitHub                   | Academic Foundation & Citation                                                                                                                             | Exact Code Location in Repo                                                                                                                            | What It Optimizes & How It Works                                                                                                                                                                                                                                                                                  |
| :---------------------------------------------------------- | :------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Auto OPC (Agentic AI)**                                | **Written from scratch**                     | Closed-loop diagnostic model-based OPC + optional LLM reasoning (Gemini 2.5 Flash) + episodic memory (`playbook.json`)                                     | [self_improving_agent.py](../backend/agent/self_improving_agent.py) (`run_agentic_loop`)                                                               | Simulates baseline wafer → classifies spatial defects (`CORNER_ROUNDING`, `LINE_END_PULLBACK`, `INNER_BRIDGING`, `CD_BIAS`, `HIGH_PVBAND`) → proposes targeted mutations on the 9 OPC knobs → batch-simulates candidates → strictly **KEEPS** if composite score drops, **REVERTS** otherwise.                    |
| **2. Joint Source-Mask Optimization (SMO · Mirjalili GWO)** | **Written from scratch** from published math | **Mirjalili et al. (2014)** GWO + **Rosenbluth et al. (2001)** / **Socha et al. (2005)** SMO formulation                                                   | [solvers.py](../backend/optimizers/solvers.py) (`run_smo_gwo`)                                                                                         | **13-dimensional** black-box Grey Wolf swarm co-optimizing **4 scanner illumination parameters** (`source_type`, $\sigma_{\text{out}}$, $\sigma_{\text{in}}$, pole angle) **AND 9 photomask OPC knobs** simultaneously. Drives both Local Optical and live Synopsys S-Litho directly with zero gradients needed.  |
| **3. Grey Wolf Optimizer (Mirjalili GWO · Mask Only)**      | **Written from scratch** from published math | **Seyedali Mirjalili, S. M. Mirjalili & A. Lewis (2014)**, *Adv. Eng. Softw.* 69:46–61 ([DOI](https://doi.org/10.1016/j.advengsoft.2013.12.007))           | [solvers.py](../backend/optimizers/solvers.py) (`run_gwo_opc`)                                                                                         | **9-dimensional** swarm over the photomask OPC parameters with fixed scanner optics. Evaluates an entire wolf pack inside a single batched headless Synopsys S-Litho session, updating Alpha ($\alpha$), Beta ($\beta$), and Delta ($\delta$) leaders each generation.                                            |
| **4. Adaptive Hotspot OPC**                                 | **Written from scratch**                     | Deterministic multi-candidate coordinate & hotspot-sensitivity descent (classic model-based OPC)                                                           | [solvers.py](../backend/optimizers/solvers.py) (`run_adaptive_opc`)                                                                                    | Fast deterministic search: proposes 4 physics-directed candidates per wave (hotspot repair, serif/hammerhead balance, CD/mousebite trade-off, SRAF process-window guard) with decaying step size and monotonic acceptance.                                                                                        |
| **5. Gradient ILT (Built-In Curvilinear)**                  | **Written from scratch** from published math | **Poonawala & Milanfar (2007)**, *IEEE Trans. Image Processing* 16(3):774–788 ([DOI](https://doi.org/10.1109/TIP.2006.891332))                             | [solvers.py](../backend/optimizers/solvers.py) (`run_gradient_ilt`) + [local_physics.py](../backend/engines/local_physics.py) (`compute_ilt_gradient`) | Treats every mask pixel as a continuous variable $m(x,y) = \sigma(\beta z(x,y))$, computes exact analytical FFT-adjoint gradients of nominal + defocus L2 + curvature loss, updates with Adam, binarizes via continuation schedule ($\beta: 3.5 \to 8.0$), and optionally runs rigorous Synopsys S-Litho signoff. |
| **6. GitHub OpenOPC/OpenILT (PyTorch)**                     | **Cloned from GitHub** & bridged via wrapper | **CUHK-EDA `OpenOPC/OpenILT`** ([GitHub](https://github.com/OpenOPC/OpenILT)) + **ICCAD 2013 Contest** ([DOI](https://doi.org/10.1109/ICCAD.2013.6691167)) | [openilt_bridge.py](../backend/engines/openilt_bridge.py) + [openilt_runner.py](../server_worker/openilt_runner.py)                                    | Invokes the unmodified PyTorch `OpenOPC/OpenILT` repository (`pylitho.simple` 24-kernel Hopkins TCC simulator + PyTorch autograd ILT) either locally or on 32 server CPU threads so researchers can benchmark AutoLitho & S-Litho directly against published literature.                                          |

### Exact Mirjalili Grey Wolf Optimizer (GWO) Equations Implemented in `solvers.py`
Every wolf $i$ holds a normalized parameter vector $\vec{X}_i \in \mathbb{R}^D$ ($D=9$ for Mask-Only GWO, $D=13$ for Joint SMO). At iteration $t \in [0, T]$:

$$a(t) = 2\left(1 - \frac{t}{T}\right), \qquad \vec{A}_k = 2a\vec{r}_{1,k} - a, \qquad \vec{C}_k = 2\vec{r}_{2,k} \quad (\vec{r}_{1,k}, \vec{r}_{2,k} \sim \mathcal{U}[0,1]^D)$$

$$\vec{D}_\alpha = |\vec{C}_1 \odot \vec{X}_\alpha - \vec{X}_i|, \quad \vec{D}_\beta = |\vec{C}_2 \odot \vec{X}_\beta - \vec{X}_i|, \quad \vec{D}_\delta = |\vec{C}_3 \odot \vec{X}_\delta - \vec{X}_i|$$

$$\vec{X}_i(t+1) = \frac{(\vec{X}_\alpha - \vec{A}_1 \odot \vec{D}_\alpha) + (\vec{X}_\beta - \vec{A}_2 \odot \vec{D}_\beta) + (\vec{X}_\delta - \vec{A}_3 \odot \vec{D}_\delta)}{3}$$

Because $|\vec{A}| > 1$ early in the run ($a \approx 2$), wolves **explore globally** (escaping local minima across different illumination pupils and serif sizes); as $a \to 0$, $|\vec{A}| < 1$ forces **exploitation**, converging tightly onto the best physical mask + source combination.

---

## 2. Mathematical Proof of the Abbe-Hopkins Optical Simulator

Implemented from scratch in [backend/engines/local_physics.py](../backend/engines/local_physics.py) using **Abbe's partially coherent imaging formulation** (mathematically equivalent to the **Hopkins Transmission Cross-Coefficient (TCC)** integral, Hopkins 1953, [DOI](https://doi.org/10.1098/rspa.1953.0071); Mack 2007, [DOI](https://doi.org/10.1002/9780470723876)):

### Step 1 — Discrete Off-Axis Illumination (OAI) Source Integration (Abbe Method)
A spatially incoherent extended light source in normalized pupil coordinates $(s_x, s_y) \in [-1, 1]^2$ is sampled on a discrete grid of mutually incoherent source points $\{(s_{x,k}, s_{y,k}, w_k)\}_{k=1}^K$ masked by the active pupil geometry (**Conventional** $r \le \sigma_{\text{out}}$, **Annular** $\sigma_{\text{in}} \le r \le \sigma_{\text{out}}$, **Dipole-X/Y**, **Quadrupole**, or **Quasar** angular arcs).

### Step 2 — Shifted Projection Pupil & Immersion Defocus Phase
For each source point $k$, the optical transfer function in spatial frequency coordinates $(f_x, f_y)$ with diffraction cutoff $f_c = \text{NA} / \lambda$ is:

$$H_k(f_x, f_y; \Delta z) = P\!\left(f_x + s_{x,k} f_c,\; f_y + s_{y,k} f_c\right) \cdot \exp\!\left(i \pi \frac{\lambda}{n_{\text{imm}}} \Delta z \left[(f_x + s_{x,k} f_c)^2 + (f_y + s_{y,k} f_c)^2\right]\right)$$

where $P(\cdot) = 1$ inside the circular lens aperture $\sqrt{u^2 + v^2} \le f_c$ and $0$ outside, $n_{\text{imm}}$ is the immersion medium index ($1.00$ dry air, $1.44$ ultra-pure water for `193i`), and $\Delta z$ is wafer defocus.

### Step 3 — Partially Coherent Aerial Image Intensity (Abbe–Hopkins Equivalence)
For mask transmission $T(x, y) = 1 - M(x, y)$ (binary chrome absorbing mask):

$$I(x, y; \Delta z) = \sum_{k=1}^{K} w_k \left|\mathcal{F}^{-1}\!\left\{\mathcal{F}\{T(x, y)\} \cdot H_k(f_x, f_y; \Delta z)\right\}\right|^2$$

Expanding the squared magnitude yields $\iint \text{TCC}(\mathbf{f}_1, \mathbf{f}_2)\,\hat{T}(\mathbf{f}_1)\hat{T}^*(\mathbf{f}_2)e^{i2\pi(\mathbf{f}_1-\mathbf{f}_2)\cdot\mathbf{r}}\,d\mathbf{f}_1\,d\mathbf{f}_2$ with $\text{TCC}(\mathbf{f}_1,\mathbf{f}_2) = \sum_k w_k H_k(\mathbf{f}_1) H_k^*(\mathbf{f}_2)$ — proving exact mathematical equivalence to Hopkins' 4D TCC integral at $\mathcal{O}(K N^2 \log N)$ complexity (~`20 ms` on CPU!).

### Step 4 — Photoresist Development & 3-Corner Process Window (PVBand)
Positive-tone resist prints wherever scaled exposure intensity stays below threshold $I_{\text{th}}$ (modeled via differentiable sigmoid $W = \sigma\!\left(\gamma\,(I_{\text{th}} - \alpha_{\text{dose}} I)\right)$). Evaluating three process corners—**Nominal** $(0, D_0)$, **Outer/Low-Dose** $(-\Delta z, D_0(1-\delta_D))$, and **Inner/High-Dose** $(+\Delta z, D_0(1+\delta_D))$—yields the Process Variation Band:

$$\text{PVBand} = \text{Area}\!\left(W_{\max} \oplus W_{\min}\right)$$

### Empirical Calibration Proof Against Commercial Synopsys S-Litho `Y-2026.06`
Measured live on `remote Linux Synopsys server` across identical unmodified benchmark masks (`405 nm, NA 0.40`):

| Layout | Local Abbe-Hopkins EPE | Live Synopsys S-Litho EPE | Absolute Δ EPE | Live Pixel Wafer IoU | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Isolated Chrome Bar** | `53.0 nm` | `58.3 nm` (`56.2 nm` ref) | `3.2 – 5.3 nm` | **`85.65%`** | `~40×` |
| **H-Gate / Line-End** | `92.0 nm` | `93.0 nm` (`92.1 nm` ref) | **`0.1 – 1.0 nm`** | **`79.97%`** | `~58×` |
| **90° Metal Elbow** | `65.4 nm` | `60.4 nm` | `5.0 nm` | Live on campus | `~60×` |
| **T-Junction Hotspot** | `82.6 nm` | `74.2 nm` | `8.4 nm` | Live on campus | `~48×` |

> [!NOTE]
> **Why does Local Optical differ slightly from Synopsys S-Litho?** Local Optical models a fast 2D thin binary mask + lumped threshold resist (`~20 ms`), whereas Synopsys S-Litho simulates multi-layer wafer film stacks, 6% Attenuated Phase-Shift Masks (`180°` phase interference rings), Dill ABC chemical exposure kinetics, and post-exposure bake (PEB) acid diffusion (`~2 s`). That is why AutoLitho uses Local Optical for rapid exploration and Synopsys S-Litho for rigorous physical signoff.

---

## 3. Why `Auto-Match Exposure` Chooses a Specific Wavelength, NA & Source

Implemented in [backend/layouts/library.py](../backend/layouts/library.py) (`recommend_exposure_for_layout`):

1. **Extract Minimum Critical Dimension ($d_{\min}$):** Scans every rectangle in the loaded layout to find both the smallest bar width/height AND the tightest inter-feature gap between neighboring rectangles.
2. **Apply the Rayleigh Resolution Limit:**
   $$R_{\text{Rayleigh}} = k_1 \frac{\lambda}{\text{NA}} \quad (\text{using } k_1 = 0.50 \text{ practical single-exposure OAI limit})$$
   Auto-Match selects the **most economical scanner tier** whose $R_{\text{Rayleigh}} \le 0.85\,d_{\min}$:
   - $d_{\min} \ge 450\text{ nm}$ → **`405 nm` h-Line / `NA 0.40–0.45`** ($R \approx 450–506\text{ nm}$)
   - $210 \le d_{\min} < 450\text{ nm}$ → **`248 nm` KrF / `NA 0.75`** ($R \approx 165\text{ nm}$)
   - $145 \le d_{\min} < 210\text{ nm}$ → **`193 nm` ArF Dry / `NA 0.93`** ($R \approx 104\text{ nm}$)
   - $d_{\min} < 145\text{ nm}$ → **`193i` Water Immersion (`n=1.44, NA=1.35`)** ($R \approx 71.5\text{ nm}$) *(and in v6.3 you can also manually test **`13.5 nm` EUV / `NA 0.33–0.55`**, $R \approx 12.3–20.5\text{ nm}$!)*
3. **Align Illumination Poles Perpendicular to Dominant Wires (Two-Beam Imaging Proof):**
   - Computes total horizontal edge length $L_H$ vs. vertical edge length $L_V$:
   - If $L_H > 1.35\,L_V$ (mostly horizontal wires, like `ICCAD 2013 M1_test1`): picks **`Dipole-Y`** (poles at $\pm 90^\circ$ along $f_y$, maximizing contrast across horizontal wire gaps).
   - If $L_V > 1.35\,L_H$ (mostly vertical wires): picks **`Dipole-X`** (poles at $0^\circ / 180^\circ$ along $f_x$).
   - If balanced 2D Manhattan geometry ($L_H \approx L_V$, like `M1_test5`, `T-Junction`, or `2×2 Vias`): picks **`Quasar`** (45° 4-arc) or **`Quadrupole`** so both X and Y edges print sharply.
4. **Verified Proof:** On `ICCAD 2013 M1_test1` ($d_{\min} = 125\text{ nm}$, horizontal-dominant), switching from `405 nm / NA 0.40` ($R = 506\text{ nm} \gg 125\text{ nm}$, completely unresolved!) to `Auto-Match`'s `193i NA 1.35 Dipole-Y` ($R = 71.5\text{ nm} < 125\text{ nm}$) immediately cut L2 error from **`92.6%` (melted blob)** down to **`5.0%` (resolved wires)**.

---

## 4. How & Why Amber & Red OPC Shapes Move (`opc_recipe.py`)

Implemented in [backend/optimizers/opc_recipe.py](../backend/optimizers/opc_recipe.py) (`apply_opc_recipe`):

1. **Anchor Detection (When Any Mask Loads):** When you load a benchmark, `.gds`, or `.png`, AutoLitho automatically locates 4 geometric anchor lists on the target polygons:
   - **Outer 90° convex corners** → placement anchors for **Amber Corner Serifs**
   - **Line ends (short tips of wires)** → placement anchors for **Amber Hammerheads**
   - **Inner 90° concave elbows** (like the inner crooks of an `H`, `T`, or `L`) → placement anchors for **Red Mousebite Cutouts**
   - **Parallel outer flanks** → placement slots for **Amber SRAFs (Scattering Bars)**
2. **Exact Color Meaning on Panel 02 (`Photomask`):**
   - **Gray** = Original base target chrome (globally grown/shrunk by `Edge Bias`).
   - **Amber (`+1`, GDS Layer `0:0`)** = **Added OPC chrome** (Serifs, Hammerheads, SRAFs) that pushes extra opaque mask area outward to fight corner rounding and line-end pullback.
   - **Red (`−1`, GDS Layer `1:0`)** = **Clear mousebite notches cut OUT of chrome** at inner concave corners so extra UV light leaks in and prevents bridging/short-circuits.
3. **Who Moves Them — And Why Did They Appear When Sliders Said `0`?**
   - Every OPC mask is controlled by **9 physical numbers** (`edge_bias_nm`, `serif_size_nm`, `serif_offset_nm`, `hammerhead_ext_nm`, `hammerhead_flare_nm`, `mousebite_size_nm`, `mousebite_offset_nm`, `sraf_width_nm`, `sraf_shift_nm`).
   - When all 9 numbers equal **`0`**, ZERO amber or red shapes are drawn (unmodified mask).
   - **When you click `Automate Photomask`**, the chosen optimizer (Agentic AI, Mirjalili GWO, Joint SMO, or Adaptive OPC) **automatically searches for non-zero values for those 9 numbers**, passes them into `apply_opc_recipe()`, simulates the resulting wafer print, and updates the mask each iteration.
   - **In `v6.3.0`**, the 9 sliders now dock **directly underneath the 4 silicon panels** (zero scrolling!), automatically sync to whatever numbers the optimizer chose, and display **`Recipe: Set by <Optimizer>`** vs **`Recipe: Manual Slider Edit`** vs **`Recipe: Unmodified (0 nm)`** so you always see exactly what moved them!

---

## 5. Plain-English Reference: The 4 Panels, `800 nm` Bar & Synopsys `.slo` Templates

### What Do the 4 Silicon Panels Mean?
| Panel | Title | What You Are Looking At | What "Good" Looks Like |
| :---: | :--- | :--- | :--- |
| **01** | **Target (`Desired Circuit`)** | The exact blue circuit blueprint you want printed on silicon. | Reference input (never changes during optimization). |
| **02** | **Photomask (`Glass Stencil`)** | The manufactured quartz+chrome photomask after OPC pre-distortion (**Gray** = base, **Amber** = added serifs/hammerheads/SRAFs, **Red** = carved mousebite notches). | Clean, symmetric Manhattan shapes with low shot count. |
| **03** | **Wafer Resist (`Actual Print`)** | **Bright Green** = actual developed silicon resist after UV diffraction; **Gray glow** = UV aerial image intensity; **White outline** = target circuit. | Green fill sits **tightly inside every white outline** with zero green bleeding across gaps (shorts) and zero empty gaps inside wires (opens). |
| **04** | **Error Map (`Defects`)** | Spatial diff between Target and Printed Wafer: **Dark Green** = printed accurately, **Red** = missing resist / pullback, **Amber** = extra resist / bridging, **Blue halo** = Focus/Dose **PVBand** drift. | Almost entirely dark green inside the white border with paper-thin red/amber/blue fringes. |

### What Does `800 nm` Mean on Panels 01 & 02?
- It is a **calibrated microscope scale bar** (identical to the `1 µm` or `500 nm` bar on a Scanning Electron Microscope photo).
- Its horizontal bar width is drawn to equal **exactly 1/4 of the total simulation window**: for the default `3200 nm × 3200 nm` window, `3200 / 4 = 800 nm`. If you change the window to `1600 nm`, the bar automatically updates to `400 nm`. It lets you judge feature lengths at a glance without dragging the ruler.

### What Are the `.slo` Files in the Exposure Tool (Synopsys S-Litho)?
- A **`.slo`** file is **Synopsys Sentaurus Lithography's binary process setup container**. Real photolithography cannot be simulated from wavelength & NA alone—Synopsys S-Litho needs the complete physical wafer stack:
  - **Photoresist chemistry** (Dill $A, B, C$ absorption/bleaching parameters, acid diffusion length during Post-Exposure Bake, Mack/Notch development dissolution rate),
  - **Bottom Anti-Reflective Coating (BARC) & substrate optical stack** ($n, k$ refractive indices & layer thicknesses in nm),
  - **Mask absorber model** (Binary opaque chrome vs. **6% Attenuated Phase-Shift Mask** with $180^\circ$ phase shift),
  - **Calibrated stepper dose & focus reference**.
- **Why did we implement the `.slo` dropdown + auto-matching?**
  - When AutoLitho connects to a Synopsys S-Litho server, it automatically scans the server for all installed `.slo` templates (e.g., `FIRM_Serif_Correction.slo` for `405 nm` Novolac i-Line, `start_UV113_PDB.slo` for `248 nm` KrF UV113 resist, `GDS_Kirchh_template_45nm_node.slo` for `193i` 45 nm ArF Immersion 6% AttPSM).
  - By default (`Auto-Match (.slo by Wavelength)`), `slitho_worker.py` automatically loads the physically matching resist stack for your chosen wavelength—**AND** for publishing research papers with your lab's own calibrated resist model, you can select your lab's custom `.slo` file right from that dropdown!

---

## 6. Academic References & Direct Links

1. **Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014).** *Grey Wolf Optimizer.* Advances in Engineering Software, 69, 46–61. https://doi.org/10.1016/j.advengsoft.2013.12.007
2. **Hopkins, H. H. (1953).** *On the Diffraction Theory of Optical Images.* Proceedings of the Royal Society of London A, 217(1130), 408–432. https://doi.org/10.1098/rspa.1953.0071
3. **Mack, C. A. (2007).** *Fundamental Principles of Optical Lithography: The Science of Microfabrication.* John Wiley & Sons. https://doi.org/10.1002/9780470723876
4. **Poonawala, A., & Milanfar, P. (2007).** *Mask Design for Optical Microlithography—An Inverse Imaging Problem.* IEEE Transactions on Image Processing, 16(3), 774–788. https://doi.org/10.1109/TIP.2006.891332
5. **Rosenbluth, A. E., Bukofsky, S., Hibbs, M., Lai, K., Molless, A., Singh, R. N., & Wong, A. K. (2001).** *Optimum Mask and Source Patterns to Print a Given Shape.* Proc. SPIE 4346 (Optical Microlithography XIV). https://doi.org/10.1117/12.435680
6. **Banerjee, S., Li, Z., & Nassif, S. R. (2013).** *ICCAD-2013 CAD Contest in Mask Optimization and Benchmark Suite.* IEEE/ACM International Conference on Computer-Aided Design (ICCAD). https://doi.org/10.1109/ICCAD.2013.6691167
7. **OpenOPC / OpenILT (CUHK-EDA).** *Open-Source PyTorch Inverse Lithography Technology Platform.* https://github.com/OpenOPC/OpenILT
8. **Zheng, S., Yang, H., Zhu, B., Yu, B., & Wong, M. D. F. (2023).** *LithoBench: Benchmarking AI Computational Lithography for Semiconductor Manufacturing.* NeurIPS 2023 Datasets & Benchmarks. https://github.com/shelljane/lithobench
9. **Synopsys Inc.** *Sentaurus Lithography (S-Litho) Rigorous Optical & Resist Simulation Platform.* https://www.synopsys.com/silicon/mask-synthesis/sentaurus-lithography.html
