# AutoLitho Studio v6.4.0 — Algorithms, Optical Physics Proofs & Quality Dossier

**Prepared for Computational Lithography Research, Verification & Publication Workflows**  
**Repository:** https://github.com/ObiedaM/autolitho-studio · **License:** MIT · **Verification Certificate:** [tests/verification_certificate.json](../tests/verification_certificate.json) (`5/5` Suites PASS in `128.06 s`)

> [!IMPORTANT]
> **Full Source Provenance Transparency ("Written From Scratch vs. Cloned Upstream")**  
> All **ten core engineering & algorithmic subsystems** — including **five of the six** optimization algorithms in **Automate Photomask**, the **Abbe–Hopkins optical engine** (with passive high-NA polarization filter), the **9-knob parametric OPC synthesizer + 4-Rule Industrial MRC Guard**, the **ICCAD-2013 LRC Catastrophic Topology Homotopy Verifier**, the **unified 2D edge-gradient Auto-Match recommender**, **lossless binary GDSII I/O & bilinear CD/NILS metrology**, the **Synopsys S-Litho SSH worker + hardened detached Linux overnight daemon**, and the **5-suite automated proof harness** — were **implemented from scratch in Python/NumPy** directly from peer-reviewed equations.  
> Only **one** solver — **`GitHub OpenOPC/OpenILT (PyTorch)`** — clones and invokes an external GitHub repository (`CUHK-EDA OpenOPC/OpenILT`) as an unmodified reference baseline, wrapped with AutoLitho's strict monotonic cross-oracle signoff guard. Commercial **Synopsys S-Litho `Y-2026.06`** is driven through its official `slitho_python3` C-API on a remote Linux Synopsys cluster.

---

## 1. Provenance & Architecture Audit (v6.4.0)

| Module / UI Method | Origin | Academic / Standard Source | Code Location | Role in v6.4.0 Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **Abbe–Hopkins Optical & Resist Engine** | **From Scratch** | Hopkins (1953) [1]; Mack (2007) [2]; Flagello (2000, 2004) [3, 4] | [local_physics.py](../backend/engines/local_physics.py) | `128×128` CPU FFT partial coherence (`9×9` OAI pupil), passive DC-preserving high-NA polarization filter, `193i` water immersion (`n=1.44`), 3-corner PVBand (`~50 ms`). |
| **9-Knob OPC + 4-Rule Industrial MRC Guard** | **From Scratch** | Manhattan OPC [2]; SPIE / ICCAD-2013 MRC [8] | [opc_recipe.py](../backend/optimizers/opc_recipe.py) | 8-touching BFS net grouping, exact closed-form axis+diagonal bias cap, inter-net serif/hammerhead clipping + parent attachment, SRAF printability cap & open-mouth mousebites. |
| **LRC Homotopy & Zero-Floor SDF Metrology** | **From Scratch** | Banerjee et al., ICCAD 2013 [8]; Calibre LRC | [metrics.py](../backend/metrics.py) | Exact boundary-to-boundary signed distance EPE (`0.00 nm` floor), 8-connected bridging/pinching/SRAF topology check + PW corner check, spatial hotspot classifier. |
| **1. Auto OPC (Agentic AI)** | **From Scratch** | Spatial hotspot OPC + episodic memory (`playbook.json`) | [self_improving_agent.py](../backend/agent/self_improving_agent.py) | Diagnoses spatial defects (`BRIDGING_SHORT`, `PINCHING_OPEN`, `CORNER_ROUNDING`, `LINE_END_PULLBACK`, `INNER_BRIDGING`, `CD_BIAS`, `HIGH_PVBAND`), proposes targeted mutations (with optional RAM-only LLM hook), enforces monotonic Keep/Revert. |
| **2. Joint 13D SMO (Mirjalili GWO)** | **From Scratch** | Mirjalili et al. (2014) [9]; Rosenbluth et al. (2001) [5]; Socha et al. (2005) [6] | [solvers.py](../backend/optimizers/solvers.py) (`run_smo_gwo`) | Co-optimizes **4 scanner illumination parameters** (`source_type`, $\sigma_{\text{out}}$, $\sigma_{\text{in}}$, pole angle) **+ 9 MRC-guarded OPC knobs** simultaneously with CD-scaled bounds directly on Local or live Synopsys S-Litho. |
| **3. Grey Wolf Optimizer (9D Mask-Only)** | **From Scratch** | Mirjalili, Mirjalili & Lewis (2014) [9] | [solvers.py](../backend/optimizers/solvers.py) (`run_gwo_opc`) | 9D black-box swarm over OPC parameters with fixed optics, monotonic $\alpha/\beta/\delta$ tracking, plateau early-stopping, and batched single-session S-Litho pack evaluation. |
| **4. Adaptive Hotspot OPC** | **From Scratch** | Deterministic hotspot-guided model OPC | [solvers.py](../backend/optimizers/solvers.py) (`run_adaptive_opc`) | Fast deterministic multi-candidate search per wave with decaying step sizes, monotonic acceptance, and early-stopping. |
| **5. Gradient ILT (Built-In Curvilinear)** | **From Scratch** | Poonawala & Milanfar (2007) [7] | [solvers.py](../backend/optimizers/solvers.py) + [local_physics.py](../backend/engines/local_physics.py) | Continuous latent mask $m = \sigma(\beta\ell)$, exact analytical NumPy FFT-adjoint gradient (`10`-digit finite-difference verified), Adam + continuation annealing ($\beta: 3.5 \to 8.0$) + monotonic S-Litho signoff. |
| **Unified 2D Auto-Match Exposure** | **From Scratch** | Rayleigh criterion & two-beam OAI [2] | [library.py](../backend/layouts/library.py), [batch_daemon.py](../server_worker/batch_daemon.py) | Rasterized silicon edge-gradient tensor $V/H = \sum|\partial_x T| / \sum|\partial_y T|$ (immune to `.glp`/`.gds` strip slicing); `18/18` app-vs-daemon parity. |
| **Binary GDSII I/O & Cutline Metrology** | **From Scratch** | GDSII Stream Format; Mack NILS [2] | [gds_io.py](../backend/gds_io.py), [gds_writer.py](../backend/gds_writer.py), [app.py](../backend/app.py) | Lossless Layer `0` chrome + Layer `2` negative cutout round-trips (`<= 1.00 nm` / 1 DBU, `400` direct rects) & length-invariant bilinear CD/NILS cutlines (`0.0000` spread). |
| **S-Litho Worker & Detached Overnight Daemon** | **From Scratch** | Synopsys `slitho_python3` API [12] | [slitho_worker.py](../server_worker/slitho_worker.py), [batch_daemon.py](../server_worker/batch_daemon.py) | **Shipped in v6.4.0:** Paramiko SSH RPC, cross-user `flock`, `--adapt-omp <= 8`, pure-stdlib interval-XOR union boundary + parity holes + LRC + MRC + early-stop + `max_hours` cutoff + RAPL energy + Dual Dark/Paper PDF. |
| **5-Suite Automated Proof Harness** | **From Scratch** | Refs. [1–11] physical & industrial standards | [verify_all_proofs.py](../tests/verify_all_proofs.py) | Machine-verifiable certificate ([verification_certificate.json](../tests/verification_certificate.json)) verifying physics, LRC, MRC, `18×5` solver matrix, OpenILT signoff, and GDSII/NILS QA. |
| **6. GitHub OpenOPC/OpenILT (PyTorch)** | **Cloned Upstream** | Zheng, Yu & Wong (2023) [11] (`OpenOPC/OpenILT`) | [openilt_bridge.py](../backend/engines/openilt_bridge.py) + [openilt_runner.py](../server_worker/openilt_runner.py) | Invokes unmodified PyTorch `pylitho.simple` (24-kernel `lithosimple.txt` TCC) + v6.4.0 `run_openilt_with_signoff()` strict monotonic cross-oracle signoff guard. |
| **ICCAD 2013 & `gcd_45nm` Benchmarks** | **Public Suite** | Banerjee, Li & Nassif (2013) [8] | `backend/benchmarks/ICCAD2013/` | All 10 standard Metal-1 `.glp` clips (`M1_test1..10`) + real 45 nm standard-cell GDSII clip (`gcd_45nm`, `108` rects). |
| **Synopsys S-Litho `Y-2026.06`** | **Commercial Oracle** | Synopsys Sentaurus Lithography [12] | Remote Linux cluster (`slitho_python3`) | Rigorous multi-layer optical stack + 6% AttPSM + Dill ABC / PEB resist physical signoff oracle. |

---

## 2. Mathematical Proof of the Abbe–Hopkins Optical Simulator (v6.4.0)

Implemented from scratch in [backend/engines/local_physics.py](../backend/engines/local_physics.py) using **Abbe's extended-source partially coherent imaging formulation** [1, 2]:

### 2.1 Shifted Objective Pupil, Immersion Defocus & Passive High-NA Polarization Filter
A spatially incoherent extended illumination pupil in normalized coordinates $(s_x, s_y) \in [-0.95, 0.95]^2$ is discretized on a $9 \times 9$ uniform grid masked to the active OAI geometry (`conventional`, `annular`, `dipole_x`, `dipole_y`, `quadrupole`, `quasar` with rotation $\theta_{\text{rot}}$ and pole half-angle $\phi/2$), producing $K$ mutually incoherent source points with uniform weights $w_k = 1/K$ (with guaranteed analytical fallback centers if empty). With diffraction cutoff $f_c = \text{NA}/\lambda$, immersion index $n_{\text{imm}}$ (`1.00` dry air; `1.44` water for `193i`), effective wavelength $\lambda_{\text{eff}} = \lambda / n_{\text{imm}}$, and shifted frequency radius $\rho_k^2 = (f_x + s_{x,k} f_c)^2 + (f_y + s_{y,k} f_c)^2$:

$$H_k(f_x, f_y; \Delta z) = \mathbb{I}\!\left[\rho_k^2 \le f_c^2\right] \cdot \exp\!\left(+i\pi \frac{\lambda}{n_{\text{imm}}} \Delta z\,\rho_k^2\right) \cdot P_{\text{pol}}(f_x, f_y) \tag{1}$$

- **Exact Defocus Symmetry:** The `+iπ` sign matches `local_physics.py:181` verbatim. By conjugate symmetry of real thin binary masks $T \in \mathbb{R}$ and centrosymmetric OAI pupils, $I(+\Delta z) \equiv I(-\Delta z)$ identically (verified in Suite 1D to `max_err = 2.38e-7`).
- **Passive DC-Preserving High-NA Polarization Filter (`NA > 0.7`, Flagello et al. [3, 4], Mack [2]):** With $s^2 = \min\!\left(1,\; \lambda_{\text{eff}}^2(f_x^2 + f_y^2)\right)$:
  - `te` / `azimuthal`: $P_{\text{pol}}(f_x, f_y) \equiv 1.0$ (in this scalar-proxy model, `TE == Azimuthal` identically).
  - `unpolarized`: $P_{\text{pol}}(f_x, f_y) = \text{clip}(1 - 0.14\,s^2,\; 0.78,\; 1.0) \in [0.86, 1.0]$.
  - `tm`: $P_{\text{pol}}(f_x, f_y) = \text{clip}(1 - 0.38\,s^2,\; 0.55,\; 1.0) \in [0.62, 1.0]$.
  - Crucially, $P_{\text{pol}}(0, 0) = 1.0$ and $|H_k| \le 1.0$ everywhere, guaranteeing **exact clear-field energy conservation** ($I_{\text{clear}} \equiv 1.0$, `72/72` node × pupil × polarization combinations with `max_err = 5.96e-8`), strict **Parseval passivity** ($\overline{I} \le \overline{|T|^2}$ across all 18 layouts, aerial bounds `[0.00489, 1.20854]`), and physical high-NA contrast ordering **`TE (0.90577) == Azimuthal (0.90577) > Unpolarized (0.87807) > TM (0.85048)`**.

### 2.2 Partially Coherent Aerial Image Intensity (Abbe–Hopkins Equivalence)
For opaque chrome mask $M(x,y) \in \{0, 1\}$ and bright-field transmission $T(x,y) = 1 - M(x,y)$:

$$I(x, y; \Delta z) = \sum_{k=1}^{K} w_k \left|\mathcal{F}^{-1}\!\left\{\mathcal{F}\{1 - M(x, y)\} \cdot H_k(f_x, f_y; \Delta z)\right\}\right|^2 \tag{2}$$

Expanding the squared magnitude recovers Hopkins' 4D bilinear integral with $\text{TCC}(\mathbf{f}_1, \mathbf{f}_2) = \sum_k w_k H_k(\mathbf{f}_1) H_k^*(\mathbf{f}_2)$ at $\mathcal{O}(K N^2 \log N)$ CPU cost (`~50 ms`).

### 2.3 Photoresist Threshold & 3-Corner Process Window (PVBand)
Positive-tone resist prints wherever $\alpha_D I \le I_{\text{th}}$ with $\alpha_D = \text{clip}(D_0 / 45.0,\; 0.35,\; 2.5)$ and $I_{\text{th}} = 0.30$ (differentiable sigmoid $z = [1 + \exp(\gamma(\alpha_D I - I_{\text{th}}))]^{-1}$, $\gamma = 28.0$ in ILT). Evaluating **Nominal** $(0, D_0)$, **Min/Inner** $(+\Delta z, D_0(1+\delta_D))$, and **Max/Outer** $(0, D_0(1-\delta_D))$ in `local_physics.py` (or $(-\Delta z, D_0(1-\delta_D))$ in `slitho_worker.py`) produces the exact 3-corner envelope in `metrics.py`:

$$\text{PVBand} = \text{Area}\!\left(\max(W_{\text{nom}}, W_{\min}, W_{\max}) - \min(W_{\text{nom}}, W_{\min}, W_{\max})\right)$$

> [!NOTE]
> **Honest Physical Caveats:** Eq. (1) uses a 2D Kirchhoff thin-mask, a phenomenological scalar polarization attenuation proxy (where `TE == Azimuthal`), and a paraxial Fresnel quadratic defocus phase. At `193i NA 1.35` ($\sin\theta = \text{NA}/n_{\text{imm}} \approx 0.94$), exact non-paraxial spherical propagation $\sqrt{(n_{\text{imm}}/\lambda)^2 - \rho^2}$, full 3D Richards–Wolf / Jones vector optics, 3D mask topography shadowing (M3D), EUV photon stochastics, and Dill ABC / PEB resist chemistry are deferred to live Synopsys S-Litho signoff.

### 2.4 Automated 5-Suite Proof Certificate & S-Litho Calibration Proof
Run `python tests/verify_all_proofs.py` to regenerate [tests/verification_certificate.json](../tests/verification_certificate.json) (`ALL_SUITES_PASSED` in `128.06 s`):

| Proof Suite | Status | Verified Quantitative Certificate Measurements (v6.4.0) |
| :--- | :---: | :--- |
| **Suite 1 · Optical Physics & Adjoint** | **PASS** | `72/72` Parseval energy conservation (`max_err = 5.96e-8`); `18/18` layout passivity; 193i polarization `TE = Azimuthal = 0.90577 > Unpol = 0.87807 > TM = 0.85048`; coherent Rayleigh cutoff `0.0000` (100 nm pitch) vs `1.1312` (200 nm pitch at $\lambda/\text{NA}=143.0\text{ nm}$); defocus symmetry `2.38e-7`; FFT-adjoint FD `cos = 1.0000000000`, `rel_err <= 7.97e-8`. |
| **Suite 2 · SDF Metrics & LRC Topology** | **PASS** | Perfect wafer `0.00`; ±1 px (`12.5 nm/px`) EPE `12.50 / 12.61 nm`; `M1_test4` 2-short injection score `183.67` (`bridges=2`); line break `pinch=1`; stray SRAF `1`; overnight daemon exact `0.00` vs bridged `1401.57`. |
| **Suite 3 · Industrial MRC Safety** | **PASS** | **`90/90` adversarial stress checks** (`18` masks × `5` maxed recipes, `46` active interventions): **`0` spacing violations, `0` min-width slivers, `0` SRAF violations, `0` mousebite chrome holes** across 96 extreme combos; closed-form bias solver exact to `1.14e-13 nm` (2,000 pairs). |
| **Suite 4 · 18×5 Solver Matrix & OpenILT** | **PASS** | **`90/90` runs strictly improved**, **`0` introduced bridges/pinches**; `M1_test4` `5/5` zero-short lock; OpenILT `M1_test4` L2 `2074.8 -> 928.4` safely **REVERTED** under `193i Quasar` (`68.28 > 67.62`). |
| **Suite 5 · GDSII, Parity & QA** | **PASS** | **`18/18` lossless GDSII round-trips** (`max_err = 1.00 nm` / ≤ 1 DBU, Layer `0` & `2` cutouts preserved); **`18/18` Auto-Match parity** (app vs daemon); `0` double-minus report bugs; bilinear CD cutline NILS spread **`0.0000`**. |

**Calibration Proof Against Commercial Synopsys S-Litho `Y-2026.06`:**
- **v6.4.0 Matched Zero-Floor SDF `193i NA 1.35 Quasar`:** `ICCAD M1_test4` Local EPE `13.4 nm` vs Live S-Litho `15.6 nm` (**`|ΔEPE| = 2.2 nm`**, L2 `29.3% vs 30.7%`); `ICCAD M1_test6` Local EPE `9.3 nm` vs Live S-Litho `14.3 nm` (**`|ΔEPE| = 4.9 nm`**, L2 `18.6% vs 26.6%`) — mean **`3.6 nm`** EPE agreement at `~22×` speedup (`~50 ms vs 1.1 s`).
- **Classic `405 nm / NA 0.40` (Matched v6.3 SDF EPE & SDF-Independent L2% / Live Pixel Wafer IoU):** `Isolated Bar` (`53.1 vs 56.2 nm`, `Δ 3.1 nm`, L2 `9.5% vs 12.8%`, **Wafer IoU `85.65%`**, `28×`), `H-Gate` (`92.0 vs 92.1 nm`, **`Δ 0.1 nm`**, L2 `30.6% vs 30.1%`, **Wafer IoU `79.97%`**, `35×`), `90° Elbow` (`65.4 vs 60.4 nm`, `Δ 5.0 nm`, L2 `18.9% vs 19.1%`, `29×`), `T-Junction` (`82.6 vs 74.2 nm`, `Δ 8.4 nm`, L2 `24.9% vs 22.8%`, `30×`) — mean **`4.2 nm`** EPE agreement (`ΔL2 = 0.2%–3.3%`, `75.0 ms vs 2.28 s`, `~30×` faster).

---

## 3. Industrial 4-Rule MRC Photomask Guard & LRC Homotopy Specification

### 3.1 Zero-Floor Boundary SDF EPE & Composite Cost with ICCAD-2013 LRC Penalties
In [backend/metrics.py](../backend/metrics.py), boundary-to-boundary Euclidean signed distance ($B_W = W \land \neg\text{erode}_{3\times 3}(W)$, $d = \text{EDT}(\neg B_W)\cdot \Delta x$, signed $+d$ inside $W \setminus B_W$, $0$ on $B_W$, $-d$ outside $W$) guarantees **`0.00 nm`** EPE on exact prints. An 8-connected component homotopy verifier (`_check_wafer_topology`) detects catastrophic electrical defects on nominal and process-window corners ($W_{\max}$ bridging, $W_{\min}$ pinching):

$$J = 1.0\,\text{L2}_\% + 35.0\,\frac{\text{EPE}_{\text{mean}}}{\max(\text{spec},1)} + 4.2\,\frac{\text{EPE}_{\max}}{\max(\text{spec},1)} + 0.75\,\text{PVB}_\% + 0.06\max(0, N_{\text{shots}}-12) + 80(N_{\text{br}} + N_{\text{pi}}) + 45\,N_{\text{sraf}} + 18\,N_{\text{pw}} \tag{3}$$

where $N_{\text{br}}$ counts bridging shorts (wafer component overlapping $\ge 2$ distinct target nets), $N_{\text{pi}}$ counts pinching/open circuits (target net printing $< 15\%$ area or splitting across $\ge 2$ significant wafer pieces), $N_{\text{sraf}}$ counts stray printed SRAF islands ($\ge 4\text{ px}$ outside a 2-px dilated target halo), and $N_{\text{pw}} = \max(0, B(W_{\max}) - B_{\text{nom}}) + \max(0, P(W_{\min}) - P_{\text{nom}})$ penalizes fragile process-window corners.

### 3.2 The 4-Rule Industrial MRC Guard ([opc_recipe.py](../backend/optimizers/opc_recipe.py) & [batch_daemon.py](../server_worker/batch_daemon.py))
Keyed to Rayleigh half-pitch $R = 0.5\lambda/\text{NA}$ and 8-touching BFS net grouping (`gap <= 1.0 nm`), required inter-net chrome clearance is $d_{\text{req}}(i,j) = \min\!\left(0.80\,g_{ij},\; \max(28\text{ nm},\; 0.65\,R)\right)$:

1. **Rule 1 — Exact Closed-Form Axis + Diagonal Bias Cap (`_max_safe_bias_for_pair`):** Clamps positive edge bias $b > 0$ via (for $d_0 = \sqrt{g_x^2 + g_y^2} > d_{\text{req}}$, else $0$):
   $$b_{\max}(g_x, g_y; d_{\text{req}}) = \begin{cases} 0, & d_0 \le d_{\text{req}}, \\[4pt] \frac{1}{2}(g_{\max} - d_{\text{req}}), & d_0 > d_{\text{req}} \;\land\; g_{\max} - g_{\min} \ge d_{\text{req}}, \\[4pt] \frac{1}{4}\!\left(g_x + g_y - \sqrt{2 d_{\text{req}}^2 - (g_x - g_y)^2}\right), & \text{otherwise.} \end{cases} \tag{4}$$
   Verified exact to `1.14e-13 nm` across 2,000 random rectangle pairs.
2. **Rule 2 — Inter-Net Serif/Hammerhead Clipping & Rule 2b Parent Attachment:** Clips candidate serifs/hammerheads along the smallest intrusion axis (`_clip_box_away_from_obstacle`) against all opposing main nets AND opposing already-placed assists (zero serif-to-serif kiss), rejects sides $< 12\text{ nm}$, and enforces physical attachment (`gap <= 0.5 nm`) to the owner net (zero detached floating chrome islands).
3. **Rule 3 — SRAF Printability & Clearance Guard:** Caps SRAF width $\le \max(24\text{ nm},\; 0.58\,R)$ and enforces $\ge \max(28\text{ nm},\; 0.55\,R)$ clearance from all main and assist chrome.
4. **Rule 4 — EUV-Safe Min-Width Floor & Bias-Tracked Open-Mouth Mousebites:** Enforces `max(min(24 nm, w_0), w_0 + 2b)` on main features (preserving sub-24 nm EUV target CDs while maintaining a `24 nm` DUV/193i floor; `12 nm` on assists, snapping tiny slivers `< 12 nm` serifs/mousebites/SRAFs and `< 8 nm` hammerheads to `0 nm`) and clamps concave mousebite inward offset $\text{eff\_moff} = \min(\text{off},\; 0.30\,\text{mb})$ anchored to the biased inner corner vertex $(i_x + s_x b, i_y + s_y b)$ — guaranteeing $\ge 20\%\,\text{mb}$ open mouth and `0` enclosed chrome holes.

**Verified Case Study (`ICCAD 2013 M1_test4`, `193i NA 1.35 Quasar`):** Three distinct electrical nets separated by `62.5 nm` gaps ($R = 71.48\text{ nm}$, $d_{\text{req}} = 46.46\text{ nm}$). On saved GWO run `iccad_m1_test4_1798385589` (`bias=0.66, serif=45.8, off=5.56`), unguarded `45.8 × 45.8 nm` gap-facing serifs intrude to `39.0 nm` clearance; the 4-rule MRC guard cleanly trims `serif3, serif4, serif7, serif8` to **`38.36 × 45.8 nm` at `x = ±116.3 nm`**, restoring exact `46.46 nm` clearance (`0` MRC violations, `0` shorts, cutting score `67.62 -> 52.73`, EPE `13.4 -> 9.5 nm`, `16 -> 0` violations). On an aggressive unguarded serif test (`serif=60, off=25`), unguarded OPC bridges both gaps into `2` catastrophic shorts (`J = 236.33`), whereas the MRC guard blocks both shorts (`0` shorts, `J = 63.52`).

---

## 4. Exact Optimization Algorithms & Unified 2D Auto-Match Exposure

### 4.1 Mirjalili Grey Wolf Optimizer (9D) & Joint 13D SMO ([solvers.py](../backend/optimizers/solvers.py))
Every wolf $\mathbf{X}_i \in \mathbb{R}^D$ ($D=9$ for `run_gwo_opc` with $a(t)=2(1-t/T)$; $D=13$ for `run_smo_gwo` with $a(t)=2(1-t/(T+1))$ co-optimizing 4 pupil params + 9 OPC knobs) uses CD-scaled mask bounds $s_c = \text{clip}(d_{\min}/400,\; 0.22,\; 1.0)$, Wolf #0 pinned to baseline, and plateau early-stopping:

$$a(t) = 2\!\left(1 - \frac{t}{T}\right), \qquad \mathbf{A}_k = 2a\mathbf{r}_{1,k} - a, \qquad \mathbf{C}_k = 2\mathbf{r}_{2,k}, \qquad \mathbf{r}_{1,k}, \mathbf{r}_{2,k} \sim \mathcal{U}[0,1]^D \tag{5}$$

$$\mathbf{D}_\alpha = |\mathbf{C}_1 \odot \mathbf{X}_\alpha - \mathbf{X}_i|, \qquad \mathbf{D}_\beta = |\mathbf{C}_2 \odot \mathbf{X}_\beta - \mathbf{X}_i|, \qquad \mathbf{D}_\delta = |\mathbf{C}_3 \odot \mathbf{X}_\delta - \mathbf{X}_i| \tag{6}$$

$$\mathbf{X}_i(t+1) = \frac{(\mathbf{X}_\alpha - \mathbf{A}_1 \odot \mathbf{D}_\alpha) + (\mathbf{X}_\beta - \mathbf{A}_2 \odot \mathbf{D}_\beta) + (\mathbf{X}_\delta - \mathbf{A}_3 \odot \mathbf{D}_\delta)}{3} \tag{7}$$

### 4.2 Analytical FFT-Adjoint Gradient ILT ([local_physics.py](../backend/engines/local_physics.py), [solvers.py](../backend/optimizers/solvers.py))
Optimizes continuous logits $\ell \in [-4, 4]^{128\times 128}$ via continuation sigmoid $m = \sigma(\beta\ell)$ with $\beta(s) = 3.5 + 4.5\min(1, s/\min(S, 60))$ over $N = 128^2$ pixels using exact Dirichlet curvature regularization and 5-point discrete Laplacian $\Delta_{5\text{pt}} m$:

$$\mathcal{L}(\ell) = \frac{1}{N}\|z_{\text{nom}} - T^*\|_2^2 + \lambda_{\text{pv}}\frac{1}{N}\|z_{\max} - z_{\min}\|_2^2 + \lambda_{\text{curv}}\frac{1}{N}\sum\!\left[(\Delta_x m)^2 + (\Delta_y m)^2\right] \tag{8}$$

$$\frac{\partial \mathcal{L}}{\partial m} = -2 \sum_{c\in\{\text{nom},\min,\max\}} \sum_{k=1}^K w_k\,\operatorname{Re}\!\left[\mathcal{F}^{-1}\!\left\{\mathcal{F}\!\left\{\frac{\partial \mathcal{L}}{\partial I_c} E_{c,k}\right\} H_{c,k}^*\right\}\right] - \frac{2\lambda_{\text{curv}}}{N}\Delta_{5\text{pt}} m \tag{9}$$

with $\partial \mathcal{L}/\partial \ell = (\partial \mathcal{L}/\partial m)\cdot \beta m(1-m)$ driving Adam ($\beta_1=0.9, \beta_2=0.999, \eta=0.35$). Verified against central finite differences ($\varepsilon=10^{-5}$) to **`cos = 1.0000000000`** and **`rel_err = 5.16e-8 .. 7.97e-8`** across all three `(pv_w, curv_w)` loss regimes, followed by a strict monotonic Synopsys S-Litho signoff guard when connected.

### 4.3 Unified 2D Edge-Gradient Auto-Match Exposure ([library.py](../backend/layouts/library.py) & [batch_daemon.py](../server_worker/batch_daemon.py))
To eliminate `.glp`/`.gds` horizontal-strip slicing artifacts that previously misclassified 2D Metal-1 clips as 1D gratings, both the desktop app (`128×128`) and pure-stdlib Linux daemon (`64×64`) compute the unified silicon wall gradient ratio directly on the rasterized binary target $T$:

$$R_{\text{Rayleigh}} = k_1\frac{\lambda}{\text{NA}}\;\;(k_1=0.50), \qquad \text{DoF} = k_2\frac{n_{\text{imm}}\lambda}{\text{NA}^2}, \qquad \frac{V}{H} = \frac{\sum|\partial_x T|}{\sum|\partial_y T|} \tag{10}$$

- **Rayleigh Node Tiering** on $d_{\text{eff}} = \min(d_{\min}, g_{\min})$: `< 200 nm` (or `n >= 6 & d_min < 260`) → **`193i NA 1.35 (n=1.44)`** ($R = 71.5\text{ nm}$); `< 340 nm` → **`193 nm Dry NA 0.85`**; `< 420 nm` → **`248 nm KrF NA 0.70`**; else **`405 nm h-Line NA 0.45`** (manual sweeps from `13.5 nm` High-NA EUV to `436 nm` g-Line also supported).
- **Orientation Mapping (`18/18` App-vs-Daemon Parity):** Square arrays ($\ge 2$) → `Quasar`; single feature → `Annular`; $V/H > 2.8$ → `Dipole-X`; $V/H < 1/2.8$ → `Dipole-Y` (e.g. true 1D `M1_test10`); balanced 2D Manhattan (all nine 2D ICCAD clips `M1_test1..9`) → `Quasar` ($\lambda \le 193\text{ nm}$) or `Quadrupole` ($\lambda > 193\text{ nm}$).

---

## 5. Verified Benchmark Summary (Live S-Litho `Y-2026.06`, 18×5 Matrix & OpenILT Signoff)

### 5.1 Live Commercial Synopsys S-Litho `Y-2026.06` Highlights (Remote Linux Cluster)
- **`ICCAD 2013 M1_test6` (v6.4.0 193i Zero-Floor Matched Baselines):**
  - Auto-Match A/B (`Dipole-Y` → `Auto-Match Quasar`): Score **`94.4 -> 77.3 (-18.1%)`**, EPE `16.4 -> 14.3 nm`, Viols `226 -> 180`, PVBand **`37.9% -> 25.0% (-33.9%)`**.
  - Live **Joint 13D SMO** (`Quasar` → `Quadrupole σ 0.34/0.46`, 260 evals): Score **`77.3 -> 60.4 (-21.9%; -36.0% combined vs. old Dipole-Y)`**, EPE **`14.3 -> 6.9 nm (-52.0%)`**, Violations **`180 -> 17 (-90.6%)`**, L2 `26.6% -> 14.5%` (beating matched-baseline 9D GWO `77.3 -> 73.2`, `151` viols).
- **`ICCAD 2013 M1_test4` (v6.4.0 193i Matched Baselines):**
  - Live **Joint 13D SMO** (`Quasar` → `Quasar σ 0.30/0.61`, 24 evals, 15 shots): Score **`97.9 -> 60.0 (-38.7%)`**, EPE **`15.6 -> 7.7 nm (-50.5%)`**, Violations **`94 -> 15 (-84.0%)`**, PVBand **`44.7% -> 27.4% (-38.7%)`** — beating matched-baseline Adaptive OPC (`97.9 -> 84.1 [-14.1%]`, `45` viols) by `24.1` points.
- **`193i Contact / Via Array` & Classic `405 nm` Runs:** `193i Vias` Live GWO `160.0 -> 80.4 (-49.8%)`, L2 `79.7% -> 23.4%`; `T-Junction` Joint SMO reaches lowest absolute S-Litho score **`61.6`**, EPE **`41.4 nm`**, `58` viols, `11.0%` PVB in `13` shots (vs GWO `67.5` and ILT `70.5`; differing initial optics disclosed transparently in the Dossier); `Dense 3-Line` GWO `253.3 -> 131.0 (-48.3%)`; `H-Gate` SMO `126.8 -> 75.5 (-40.5%)` & Adaptive `122.9 -> 73.8 (-40.0%)`; `M1_test3` SMO `51.0 -> 48.2 (-5.5%)`; near-spec `M1_test5` Agentic cleanly retained base `38.9`.

### 5.2 Controlled 18-Layout × 5-Solver Matrix (`90/90` Runs) & Visual Showcases
From Suite 4 of [tests/verification_certificate.json](../tests/verification_certificate.json) across **all 8 built-ins** (2 modern `193i` + 6 classic `405 nm`) + **all 10 `ICCAD 2013` clips (`M1_test1..10`)**:
- **`90/90` strictly improved**, **`0` introduced bridging shorts**, **`0` introduced pinching opens**.
- **All-18 Averages:** **Joint 13D SMO `-58.7%` (11/18 wins; ICCAD-10 avg `-59.8%`, `1.79 nm` EPE)** · **Gradient ILT `-50.5%` (5/18 wins; ICCAD-10 avg `-52.0%`)** · **Mirjalili GWO 9D `-38.9%` (1/18)** · **Adaptive OPC `-30.7%` (1/18)** · **Agentic OPC `-26.3%`**.
- **Verified Local Visual Showcases:**
  - `ICCAD M1_test8` Agentic OPC: `48.8 -> 20.7 (-57.5%)`, EPE `11.8 -> 1.9 nm`, **`22 -> 0` violations in `0.41 s`**.
  - `ICCAD M1_test7` Gradient ILT: `69.3 -> 22.9 (-67.0%)`, EPE `13.1 -> 0.6 nm`, **`27 -> 0` violations**, emergent floating SRAFs (`PVB 21.7% -> 17.4%`).
  - `gcd_45nm` (108-rect standard-cell GDSII expressivity proof): Global 9-knob Parametric OPC saturates (`97.2 -> 97.2`, `0.0%`, `574` viols), while Curvilinear Gradient ILT slashes score **`97.2 -> 9.4 (-90.3%)`**, EPE **`61.5 -> 0.2 nm`**, **`574 -> 0` violations**, L2 `7.7% -> 0.3%` in `3.0 s`.
- **Upstream `OpenOPC/OpenILT` Cross-Oracle Signoff Proof:** On `M1_test4`, PyTorch OpenILT cuts native `lithosimple.txt` L2 `2074.8 -> 928.4 (-55.3%)`, yet scores `68.28 > 67.62` when transferred onto `193i NA 1.35 Quasar`; `run_openilt_with_signoff()` catches the mismatch and monotonically reverts to baseline `67.62` (`0` shorts).

---

## 6. Hardened Detached Overnight Daemon, Cluster Safety & UI Reference

- **Shipped Hardened Overnight Daemon ([batch_daemon.py](../server_worker/batch_daemon.py)):** Pure-stdlib interval-XOR seam-free union boundary + parity-nested hole subtraction + bidirectional EPE & LRC penalty (`0.45·EPE_fwd + 0.55·EPE_rev + 0.12·EPE_max + AreaPen + 180(N_bridge + N_open)`, exact `0.00` vs `1401.57` bridged on `M1_test4`), per-mask Auto-Match (`18/18` parity), 4-rule MRC guard, 25-wave plateau early stopping, inner-loop `max_hours` hard cutoff, `0.8 s` inter-wave yield pause, Dual Dark/Paper PDF reports, and Intel RAPL energy telemetry.
- **Shared-Cluster Floating-License Hygiene ([slitho_worker.py](../server_worker/slitho_worker.py)):** Cross-user `/tmp/autolitho_slitho_global.lock` (`O_CREAT|O_RDONLY`, mode `0666`, RHEL 8 `fs.protected_regular=1` safe), hard `--adapt-omp <= 8`, guaranteed `sl.appTerminateAll()` inside `finally` blocks, automated wavelength-matched `.slo` process decks (405 nm FIRM, 248 nm UV113, 193i 45 nm 6% AttPSM, or custom lab `.slo`), and RAM-only credentials.
- **The 4 Silicon Panels & Scale Bar:** Panel `01` **Target** (blue blueprint), Panel `02` **Photomask** (Gray = base, Amber = added `+1` serifs/hammerheads/SRAFs on `0:0`, Red = carved `-1` mousebites on S-Litho `1:0` / GDS `2:0`), Panel `03` **Wafer Resist** (emerald resist over UV aerial glow + target outline), Panel `04` **Error Map** (forest green = match, red = pullback, amber = bridging, sky blue = 3-corner PVBand). Scale bar equals exactly `1/4` of simulation window (`400 nm` at `1600 nm` window; `800 nm` at `3200 nm` window).

---

## 7. Crossref-Verified Academic References & Primary Sources

1. **Hopkins, H. H. (1953).** *On the diffraction theory of optical images.* Proc. Royal Society of London A, 217(1130), 408–432. https://doi.org/10.1098/rspa.1953.0071
2. **Mack, C. A. (2007).** *Fundamental Principles of Optical Lithography: The Science of Microfabrication.* John Wiley & Sons (ISBN: 978-0-470-01893-4). https://doi.org/10.1002/9780470723876
3. **Flagello, D. G., Mulkens, J., & Wagner, C. (2000).** *Optical lithography into the millennium: sensitivity to aberrations, vibration, and polarization.* Proc. SPIE 4000, pp. 172–183. https://doi.org/10.1117/12.388983
4. **Flagello, D. G., Arnold, B., Hansen, S., Dusa, M., Socha, R. J., Mulkens, J., & Garreis, R. (2004).** *Optical lithography in the sub-50-nm regime.* Proc. SPIE 5377, pp. 21–33. https://doi.org/10.1117/12.535432
5. **Rosenbluth, A. E., Bukofsky, S. J., Hibbs, M. S., Lai, K., Molless, A. F., Singh, R. N., & Wong, A. K. K. (2001).** *Optimum mask and source patterns to print a given shape.* Proc. SPIE 4346, pp. 486–502. https://doi.org/10.1117/12.435748
6. **Socha, R., Shi, X., & LeHoty, D. (2005).** *Simultaneous source mask optimization (SMO).* Proc. SPIE 5853, pp. 180–193. https://doi.org/10.1117/12.617431
7. **Poonawala, A., & Milanfar, P. (2007).** *Mask design for optical microlithography—an inverse imaging problem.* IEEE Trans. Image Processing, 16(3), 774–788. https://doi.org/10.1109/TIP.2006.891332
8. **Banerjee, S., Li, Z., & Nassif, S. R. (2013).** *ICCAD-2013 CAD contest in mask optimization and benchmark suite.* Proc. IEEE/ACM ICCAD, pp. 271–274. https://doi.org/10.1109/ICCAD.2013.6691131
9. **Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014).** *Grey Wolf Optimizer.* Advances in Engineering Software, 69, 46–61. https://doi.org/10.1016/j.advengsoft.2013.12.007
10. **Zheng, S., Yang, H., Zhu, B., Yu, B., & Wong, M. D. F. (2023).** *LithoBench: Benchmarking AI computational lithography for semiconductor manufacturing.* NeurIPS, vol. 36, pp. 30243–30254. https://doi.org/10.52202/075280-1315 · https://github.com/shelljane/lithobench
11. **Zheng, S., Yu, B., & Wong, M. D. F. (2023).** *OpenILT: An open source inverse lithography technique framework (Invited Paper).* IEEE ASICON, pp. 1–4. https://doi.org/10.1109/ASICON58565.2023.10396314 · https://github.com/OpenOPC/OpenILT
12. **Synopsys Inc.** *Sentaurus Lithography (S-Litho) Rigorous Optical & Resist Simulation Platform.* https://www.synopsys.com/silicon/mask-synthesis/sentaurus-lithography.html
