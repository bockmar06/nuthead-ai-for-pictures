# Nuthead AI for Pictures: Full-Resolution RAW Development via Piecewise Neural-Reference Transfer and Pre-LUT CoreML Denoising

**Mario Bock**  
*Independent Researcher*  
`github.com/bockmar06/nuthead-ai-for-pictures` · [Full Nuthead AI Suite](https://bewegtbild-bock.de/nuthead-ai)  
December 2026

---

## Abstract

Modern diffusion and flow-matching image-editing models demonstrate strong aesthetic judgment in exposure recovery, white balance, and photographic contrast, yet direct generative output is unsuitable for professional RAW photography: spatial resolution is constrained (typically $\le 1024\text{ px}$), fine text and facial identities drift subtly, highlights clip under punchy latent decoding, and latent upscaling introduces chrominance speckle. Conversely, purely parametric deterministic pipelines struggle to match high-level creative grading across mixed backlit, shaded, and studio lighting.

We present **Nuthead AI for Pictures**, a fully local, commercial-friendly open-source RAW development and color-transfer architecture running natively on Apple Silicon. Rather than exporting synthetic pixels, our pipeline uses a locally executed `FLUX.2-klein-4B` generative pass (1024 px, 4-bit GGUF on Metal) purely as an *aesthetic color reference*, distilling its tonal and chromatic edits back onto the full-resolution (12–33 MP) 16-bit camera sensor image via: (1) linear-to-filmic preconditioning with Sony roll/tilt straightening; (2) **pre-LUT neural denoising** via a CoreML GPU SCUNet runtime so noise never corrupts subsequent 3D lattice nodes; (3) foreground/background dual-matte guided decomposition combining Apple Vision and Fast Guided Filtering; (4) three parallel multi-scale $65^3$ CIE $L^*a^*b^*$ residual 3D lookup tables regularized with a 40-cluster entropic Sinkhorn Optimal Transport prior, two-pass IRLS robustness, $5\times$ inner-face skin weighting, bi-Lipschitz monotonicity bounds, and warm-skin/neutral-shadow blue-cast guards; and (5) inner-face skin-tone calibration, highlight-shoulder preservation, and ISO-adaptive micro-grain. Across seven full-resolution personal Sony RAW photographs (ILCE-7SM3, ILCE-7M3, ILCE-6500; ISO 100–1600 pushed up to $12.11\times$) plus burst-culling validation, our pipeline achieves **zero hallucinated geometry**, a mean foreground color fit of **$\Delta E_{76} = 3.35$** to the neural reference, and reduces highlight clipping ($L^* > 98\%$) by **275×** vs. naive RAW development ($4.394\% \to 0.016\%$) and **70×** vs. raw generative output ($1.115\% \to 0.016\%$) in a mean total runtime of **134.56 s/photo** on Apple Silicon (32 GB). We conclude with a technical generalization extending this neural-reference 3D LUT architecture to **Log Video Color Grading** (Sony S-Log3, Apple Log, ARRI LogC3/C4).

---

## 1. Introduction & Problem Formulation

Computational photography pipelines face an unresolved tension between **semantic aesthetic intelligence** and **optical pixel fidelity**:

1. **Direct Generative Image-to-Image Editing Fails Photographic Constraints:** Even well-prompted multimodal image-editing diffusion models alter eyelashes, jewelry patterns, foliage silhouettes, and skin pore micro-texture; clamp highlights above 98% luminance; inject chromatic diffusion artifacts; and operate economically only around 768–1024 px on consumer 16–32 GB unified memory workstations.
2. **Global Color Grading Breaks on Mixed-Light Scenes:** A single global 1D tone curve or single 3D LUT learned between an underexposed foreground subject (e.g., musicians inside a shaded gazebo or a couple silhouetted against an overcast sky) and the reference cannot simultaneously lift shaded skin tones by +0.8 EV while protecting sunlit white lace or foliage in the background.
3. **Post-LUT Denoising Cannot Undo Noisy Lattice Fitting:** Applying LUT transformations to high-ISO RAW sensor noise stretches and clusters chromatic speckles into blotchy color bands before denoising ever sees them; denoising *after* a strong tonal transform fails both perceptually and statistically.

**Core Thesis:** *Synthetic pixels must never be exported.* Instead, let $\mathbf{X}_{\text{raw}} \in [0, 1]^{H \times W \times 3}$ denote the demosaiced 16-bit full-resolution linear camera frame, $\mathbf{B}_{1024}$ its preconditioned $1024\text{ px}$ proxy, and $\mathbf{R}_{\text{gen}} = \mathcal{G}(\mathbf{B}_{1024}; p)$ a local generative reference. We seek a piecewise smooth, spatially regularized, bi-Lipschitz-constrained color-and-tone operator $\mathcal{T}_{\theta}(\cdot)$ parameterized by dual $65^3$ CIE $L^*a^*b^*$ lattices and per-person skin calibrations such that $\hat{\mathbf{Y}} = \mathcal{T}_{\theta}(\mathbf{X}_{\text{clean}}, \mathbf{M}_{\text{fg}})$ matches the colorimetry of $\mathbf{R}_{\text{gen}}$ while keeping 100% of geometric structure strictly from $\mathbf{X}_{\text{clean}}$.

![Pipeline Architecture](figures/fig1_pipeline_architecture.svg)

---

## 2. Stage 1: Multi-Format RAW Ingest, Culling & Sensor Straightening

### 2.1 Extensible 16-Bit RAW Decoding & On-Click Compatibility Updates
Every camera frame is decoded in linear 16-bit precision (`raw_compat.py`) through a hybrid backend combining macOS `CoreImage` (`nuthead-raw-decode`, Apple CIRAWFilter for modern compressed RAW variants including Sony lossless compressed ARW) and `rawpy`/LibRaw (16-bit linear `gamma=(1, 1)`, camera white balance, no auto-brightening).

To support future cameras without bundling copyleft binaries or silent background network polling, our standalone desktop app provides a **strictly click-initiated, Offline-respecting** updater (`photo.rs: update_raw_definitions`):
- Fetches upstream open camera definitions on explicit user click from Darktable RawSpeed (`cameras.xml`), RawTherapee (`camconst.json`), and the DNGLab/Rawler camera vendor index, with jsDelivr CDN fallbacks.
- Validates and stores user-imported `.xml`, `.json`, or `.toml` camera definitions (up to 25 MB, verified via `ElementTree` / `serde_json` / `toml_edit`) in `raw-overrides/custom/`.
- Enforces fail-closed blocking whenever Offline mode is enabled.

### 2.2 Automated Sharpness, Blink & Burst Culling
Before spending GPU compute on neural generation, frames pass through local multi-criteria culling (`photo_core.py`, `faces_cpu.py`):
- **Subject-Weighted Focus:** Tenengrad + Laplacian focus sharpness weighted onto YuNet (`face_detection_yunet_2023mar.onnx`) face ROIs when faces are detected.
- **Eye-Aperture Blink Scoring:** MediaPipe `face_landmarker.task` eye-aspect-ratio (EAR) blink detector rejects involuntary blinks.
- **Chronological Burst Grouping:** Frames shot within $\Delta t \le 6\text{ s}$ with matching orientation/camera are clustered into burst groups and ranked so only the sharpest open-eye capture proceeds.

In our validation burst pair (**`A7S08235.ARW`** vs **`A7S08238.ARW`**, Sony ILCE-7SM3, ISO 1600, captured `3.44 s` apart at `1742486209.526` and `1742486212.962`):
- Both frames grouped into **`group: 1`** with `main_faces = 1`.
- `A7S08235` measured `focus = 0.08843`, `blink = 0.2610`; `A7S08238` measured `focus = 0.08515`, `blink = 0.1856` and was ranked **`"Best rated in burst"`** with `A7S08235` flagged `"Burst alternative"`.

### 2.3 Sony Roll / Tilt Metadata Straightening
Minor horizon canting ($\pm 0.5^\circ$–$4^\circ$) is corrected deterministically when enabled (`auto_straighten.py`) by parsing camera roll/tilt sensor metadata embedded in Sony ARW EXIF/MakerNote tags and applying aspect-safe center rotation with clean edge clamping, supplemented by geometric horizon fallback when metadata is absent.

---

## 3. Stage 2: Linear-to-Filmic Preconditioning & Pre-LUT CoreML Denoising

### 3.1 Linear-to-Filmic Preconditioning & Skin-Target Lifting
Raw camera linear data spans wide dynamic range with flat shadow contrast and uncalibrated exposure. Using 16-bit full-resolution decoding, `reference_grade.py` computes a scene-adaptive linear gain $e_{\text{gain}}$, highlight compression knee, and neutral white-balance basis normalization (`prepare_basis_preview` & `_apply_filmic_linear_gain`) executed across up to 8 CPU threads (`ThreadPoolExecutor`):
- Shadow and midtone signal is lifted smoothly toward a filmic working curve so underexposed portraits (up to $e_{\text{gain}} = 12.11\times$ on backlit APS-C `DSC06724.ARW` and $9.45\times$ on `A7309392.ARW`) retain readable detail without crushing dark fabrics or clipping bright foliage/sky.
- Critically, the same preconditioning transform is applied identically both to the $1024\text{ px}$ generative input proxy $\mathbf{B}_{1024}$ and to the **full-resolution base image $\mathbf{X}_{\text{base}}$** so the generative reference and full-res anchor start from a shared color space.

### 3.2 Why CoreML Neural Denoising Runs *Before* LUT Fitting
Early prototypes ran denoising after color transfer or inside an OpenCV `fastNlMeansColored` fallback. Both failed under heavy shadow pushes (effective pushed ISO $= \text{ISO}_{\text{exif}} \times e_{\text{gain}}$ reaching $8{,}141$–$13{,}524$ in our test set):
1. Post-LUT denoising tries to remove nonlinearly stretched chromatic noise whose RGB covariance changes wildly across every tonal zone.
2. OpenCV `fastNlMeans` is slower on high-megapixel frames (**`56.76 s`** on 12 MP `A7S08235` and **`81.28 s`** on 24 MP `DSC06724`) and over-smooths hair/fabric detail (Ablation B, Figure 4).

Instead, **Nuthead AI for Pictures** executes **SCUNet** (compiled CoreML `photo_denoise.mlmodelc`, 81.17 MB Apache-2.0) **directly on the preconditioned full-resolution linear base prior to curve/LUT fitting**, parameterized continuously by effective ISO:
$$\alpha_{\text{denoise}} = \operatorname{clip}\!\left(0.55 + 0.07 \log_2 \frac{\max(\text{ISO}_{\text{eff}}, 1200)}{1000},\; 0.55,\; 0.90\right), \quad \tau_{\text{keep}} = 0.22.$$

Two critical engineering findings govern `nuthead-photo-denoise`:
- **GPU Compute Only (`--compute gpu`):** On 33 MP frames, Apple CoreML `.all` (ANE + GPU split) incurred repeated CPU/ANE memory copy overhead totaling **`156.77 s`**, whereas `--compute gpu` completed the identical network in **`62.13 s`** — a **$2.52\times$ speedup**. Across our 7 personal test frames, SCUNet GPU processed **70 tiles (12 MP) in `31.53–41.75 s`** and **126 tiles (24 MP) in `51.47–68.79 s`** with zero tile fallbacks (`fallbackTiles = 0`).
- **Tile Overlap `64 px`:** Reducing tile overlap from `64 px` to `32 px` introduced visible block seams up to $\max = 42.19 / 255$; `64 px` feathering eliminates tile boundary artifacts completely.

---

## 4. Stage 3: Local 1024 px Generative Color Reference (`sd-cli` Metal)

From the preconditioned proxy $\mathbf{B}_{1024}$ (aspect-ratio preserved, $\max(H, W) = 1024\text{ px}$), `local_gen.py` invokes bundled `stable-diffusion.cpp` (`sd-cli`) running `FLUX.2-klein-4B` (`Q4_0` GGUF, ~2.9 GB) + `Qwen3-4B` text encoder (`Q4_K_M`, ~2.1 GB) + `FLUX.2` VAE (~160 MB) with fixed photographic quality conditioning (`BASE_QUALITY_PROMPT`):

> *"Natural, gentle photo editing of this exact photograph as captured by a professional camera, with neutral, even contrast and gentle, restrained, realistic colors. Keep the original ambient exposure faithful to the input. Expose faces naturally at around 70% luminance with even, lifelike skin tones. Preserve fine detail in both highlights and shadows with clean white balance. Keep the exact people, expressions, clothing, background, and composition unchanged."*

Inference hyperparameters derived through iterative testing:
- **`init_strength = 0.60`**, **`steps = 4`** (`sched_steps = max(4, round(4 * 1.5)) = 6`), **`cfg_scale = 1.0`** (flow-matched distilled schedule).
- **Critical Metal Optimization Findings:**
  1. **Disable `--vae-tiling`:** Removing VAE tiling on `1024×688` unified memory cuts `sd-cli` runtime from `71.00 s` to `55.98 s` (`-15.02 s/photo`) while removing subtle VAE tile luminance steps.
  2. **Never use `--mmap` with Metal Q4\_0 weights:** Memory-mapped Q4\_0 loading on Apple Metal triggered silent weight/decode corruption (`MAE = 20.3 / 255`). Full eager load stays intact.
  3. **Restrict Flash Attention (`--attn-type off,diffusion=flash`):** Enabling flash attention globally on VAE/text encoder washed out global contrast (`MAE = 20.3 / 255`); applying it strictly to the diffusion backbone preserves true contrast.
- **Why `1024 px` Instead of `768 px` (Ablation C):** On `A7309392.ARW`, running at `768 px` reduced `sd-cli` time from `64.88 s` to `36.82 s`, but produced under-lifted shadows (`L50 = 46.72` vs. `53.79` at `1024 px`) and coarser chromatic cues on multi-person small faces inside the gazebo, yielding higher final color error and duller tonal separation. Across all 7 personal frames, `1024 px` generation time remained highly stable at **`63.47–71.53 s` (mean `65.93 s`)**.

---

## 5. Stage 4: Foreground Matting & Shared-Anchored Dual $65^3$ CIE Lab LUTs

### 5.1 Dual Vision/Guided Foreground Matting & Region-Aware Tone Curves
Person separation (`rgb_matting.py`, `nuthead-vision-masks`) fuses Apple Vision instance/person segmentation with YuNet face localization and smooths the soft foreground matte $\mathbf{M}_{\text{fg}} \in [0, 1]^{H \times W}$ at high resolution via edge-aware Fast Guided Filtering (`r = 16, eps = 0.0012`) guided by the full-res base luminance. Two decoupled monotonic quantile tone curves (`_fit_foreground_priority_curve` and `_fit_bg_tone_curve_direct`, weighted cleanly by `fg_matte > 0.65` with highlight rolloff fade guards above $L^* > 74$ and $L^* > 72$) pre-align foreground and background luminance distributions before 3D color transfer.

### 5.2 Multi-Scale $65^3$ CIE $L^*a^*b^*$ Residual Lattice with Sinkhorn OT Prior (`lut3d.py`)
Fitting a full-resolution color transform between $\mathbf{X}_{\text{toned}}$ and $\mathbf{R}_{\text{gen}}$ requires filling unobserved gamut voxels safely without haloing. For each region we learn a $65^3$ residual lattice $\Delta\mathbf{L} \in \mathbb{R}^{65 \times 65 \times 65 \times 3}$ over CIE $L^*a^*b^*$ bounds $[0, 100] \times [-70, 75] \times [-70, 80]$:

1. **40-Cluster Entropic Sinkhorn Optimal Transport Prior:** Source and target pixels are clustered via K-Means++ (`k = 40`, cluster medians) and aligned via 180-iteration Sinkhorn transport under weighted Lab ground cost:
   $$c_{ij} = \left(\frac{L_i - L_j}{1.35}\right)^2 + (a_i - a_j)^2 + (b_i - b_j)^2, \quad K_{ij} = \exp\!\left(-\frac{c_{ij}}{210.0}\right).$$
   Unobserved LUT nodes fall back smoothly to this global palette transport prior rather than snapping to zero residual.
2. **Three-Scale Separable Gaussian Blend + 2-Pass IRLS:** Grid residuals accumulate counts & weighted deltas across fine ($\sigma_f=(1.5,1.25,1.25)$), medium ($\sigma_m=(2.6,2.8,2.8)$), and coarse ($\sigma_c=(4.2,4.2,4.2)$) scales, blended by adaptive occupancy confidence weights $w_s = S_s / (S_s + k_s)$ where $k_s$ is anchored to the lower occupied percentiles. Pass 2 applies Iteratively Reweighted Least Squares:
   $$w^{\text{IRLS}}_i = w_i \cdot \min\!\left(1.0,\; \frac{8.5}{\max(\|\Delta\mathbf{e}_{ab}\|_2 + 0.5|\Delta e_L|,\; 1.0)}\right).$$
3. **Bi-Lipschitz Luminance Monotonicity & Cast Guards:** Along every $L^*$ lattice column, first differences are clamped to $d_L \in [0.45\,\Delta_{\text{step}}, 1.65\,\Delta_{\text{step}}]$ and re-centered via median shift, mathematically preventing flat posterized ceilings or sudden dark cliffs. Highlight guards attenuate downward darkening above $L^* > 78$ and full residual strength above $L^* > 93$. Shadow zones ($L^* < 38$) explicitly enforce warm skin protection ($a^* \ge 2.5, b^* \ge 1.5 \implies b^*_{\text{out}} \ge -1.5\cdot\text{ramp}$) while letting neutral dark fabrics cool cleanly to slate.

### 5.3 Parallel Shared-Anchored Dual LUT Topology
Instead of fitting one naive global LUT (which blends bright backlit skies into shaded faces) or two uncoupled LUTs (which risk edge divergence along hair/veil boundaries), `reference_grade.py` solves **three LUTs in parallel** (`ThreadPoolExecutor(max_workers=3)`, accelerating solve time from **`5.28 s` to `1.83 s` — $2.89\times$ speedup**):
- **Shared Scene LUT ($\mathbf{L}_{\text{sh}}$):** Trained 50/50 on foreground (`fg > 0.62`) + background (`fg < 0.22`) samples.
- **Foreground LUT ($\mathbf{L}_{\text{fg}}$):** Trained with $l_{\text{weight}} = 0.68$ and **$5.0\times$ importance weighting on true inner-face skin pixels** (YuNet ellipse masked by strict chrominance & luminance bounds) so vibrant outfits never outvote facial skin hue.
- **Background LUT ($\mathbf{L}_{\text{bg}}$):** Trained with $l_{\text{weight}} = 0.26$ (conservative luminance shift, $4.0\times$ face boost where secondary faces appear in background), preserving natural sky/lawn contrast.

Blending $\mathbf{L}_{\text{fg}}$ and $\mathbf{L}_{\text{bg}}$ through the guided foreground matte $\mathbf{M}_{\text{fg}}$ yields zero hard mask seams even across sheer bridal veils (`A7309525`, `IMG08424`).

---

## 6. Stage 5: Skin Calibration, Highlight Protection & Adaptive Micro-Grain

1. **Inner-Face Chroma & Luminance Calibration:** Over inner-face ellipses verified by YuNet + skin chrominance, a smooth 4-quartile chroma ratio curve clipped to **$[0.78, 1.02]$** ($\sigma = 8.0$ blur) damps generative orange/red saturation overshoot on sunny cheeks (`A7309377`), paired with per-person $L^*$ curves and chroma scaling $c_{\text{scale}} \in [0.93, 1.03]$.
2. **Highlight Protection Shoulder:** Pure-luminance rolloff guards keep bright wedding dresses, cake highlights, and overcast skies cleanly below clipping ($>98\%$ CIE $L^*$).
3. **Adaptive High-ISO Micro-Grain:** High-ISO scenes denoised heavily by SCUNet can look overly synthetic on flat gray walls if left completely sterile. When effective ISO is high, tiny calibrated neutral luminance micro-grain (`grainSigma = 0.0` at ISO 100–125 `A7309525`/`A7309377`, scaling smoothly to `0.097–0.281` at eff. ISO `6,335–8,366`, and `0.413–0.467` at eff. ISO `12,055–13,524`) restores crisp organic photographic grain without chromatic noise.

---

## 7. Experimental Evaluation (Personal Sony RAW Benchmark)

To ensure clean open-source reproducibility and strict data hygiene, **all evaluations were performed exclusively on eight personal Sony ARW RAW captures** provided by the author (five full-frame ILCE-7M3 / ILCE-7SM3 portraits & wedding scenes, one 24 MP APS-C ILCE-6500 backlit embrace, one zero-person landscape castle scene, plus the second frame of a burst pair for automated culling).

| Sample ID | Camera | EXIF ISO | Native Pixels | Precond Gain $e$ | Effective ISO | Gen Sec | Render Sec | Total Sec | SCUNet GPU (Tiles) | Grain $\sigma$ | All $\Delta E_{76}$ | FG $\Delta E_{76}$ | $>98\%$ Clip (Naive $\to$ Gen $\to$ Ours) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A7S08235` | ILCE-7SM3 | 1600 | $2848 \times 4240$ | $4.99\times$ | 13,524 | 65.76 | 40.72 | **106.48** | 31.53 s (70) | 0.467 | 2.59 | 2.96 | 0.206% $\to$ 0.175% $\to$ **0.000%** |
| `DSC06724` | ILCE-6500 | 640 | $4024 \times 5988$ | $12.11\times$ | 8,366 | 63.47 | 74.64 | **138.11** | 57.90 s (126) | 0.281 | 3.97 | 3.28 | 4.369% $\to$ 0.000% $\to$ **0.000%** |
| `KEF07129` | ILCE-7M3 | 100 | $5988 \times 4024$ | $2.28\times$ | 6,335 | 71.53 | 70.31 | **141.84** | 57.30 s (126) | 0.097 | 2.25 | — | 0.000% $\to$ 0.000% $\to$ **0.003%** |
| `A7309525` | ILCE-7M3 | 125 | $4024 \times 5988$ | $7.31\times$ | 1,206 | 64.94 | 88.48 | **153.42** | 68.79 s (126) | 0.000 | 3.19 | 1.93 | 7.153% $\to$ 0.018% $\to$ **0.004%** |
| `A7309392` | ILCE-7M3 | 1000 | $5988 \times 4024$ | $9.45\times$ | 12,055 | 64.88 | 77.19 | **142.07** | 57.82 s (126) | 0.413 | 6.99 | 5.06 | 7.877% $\to$ 5.419% $\to$ **0.082%** |
| `A7309377` | ILCE-7M3 | 100 | $5988 \times 4024$ | $8.32\times$ | 901 | 65.50 | 76.08 | **141.58** | 51.47 s (126) | 0.000 | 3.20 | 3.69 | 11.133% $\to$ 2.180% $\to$ **0.021%** |
| `IMG08424` | ILCE-7SM3 | 640 | $4240 \times 2848$ | $7.57\times$ | 8,141 | 65.40 | 53.04 | **118.44** | 41.75 s (70) | 0.229 | 2.44 | 3.16 | 0.017% $\to$ 0.011% $\to$ **0.002%** |
| **Mean ($n=7$)** | — | — | 12–24 MP | $7.43\times$ | 7,218 | **65.93** | **68.64** | **134.56** | **52.37 s** | 0.212 | **3.52** | **3.35** | **4.394% $\to$ 1.115% $\to$ 0.016%** |

*Notes:* All 7 scenes ran on Apple Silicon M-series 32 GB unified memory via `FLUX.2-klein-4B Q4_0` at `1024 px` max edge with `fallbackTiles = 0` in every CoreML pass. `A7S08238` (`focus=0.0852, blink=0.1856`) paired with `A7S08235` (`focus=0.0884, blink=0.2610`) validated chronological burst grouping (`group: 1`, `"Best rated in burst"`).

![Hero Full-Resolution Comparisons](figures/fig2_hero_comparisons.jpg)

### 7.1 Ablation Studies

- **Ablation A — Single Global LUT vs. Dual FG/BG 65³ LUT:** Tested on hard dual-zone scenes (Figure 3):
  - **`A7309392` (Shaded Musicians vs. Sunlit Lawn):** Single Global LUT suffers overall $\Delta E_{76} = 8.80$ (`FG = 7.31, BG = 8.96`) with `0.534%` highlight clipping; Dual FG/BG reduces overall $\Delta E_{76}$ to **`6.99`**, foreground error by **`-30.8%`** (`FG = 5.06`), and clipping by **`6.5×`** (`0.082%`).
  - **`A7309525` (Couple vs. Overcast Sky):** Single Global LUT yields `FG ΔE = 6.70` (`all = 5.43`); Dual FG/BG improves foreground color alignment by **`-71.2%`** (`FG = 1.93`, `all = 3.19`).

![Piecewise FG/BG Ablation](figures/fig3_piecewise_ablation.jpg)

- **Ablation B — Pre-LUT CoreML SCUNet + Micro-Grain vs. OpenCV Fallback & Upscaled Reference:** (Figure 4) SCUNet CoreML GPU is both cleaner and faster than CPU OpenCV (`40.72 s` vs. `56.76 s` total render on `A7S08235`; `74.64 s` vs. `81.28 s` on `DSC06724`), while restoring fine filmic grain ($\sigma = 0.281$–$0.467$) compared to color-blotchy upscaled references.

![1:1 Denoise and Micro-Grain Crops](figures/fig4_denoise_grain_1to1.jpg)

- **Ablation C — `768 px` vs. `1024 px` Generative Reference on `A7309392`:** While `768 px` lowers inference time (`36.82 s` vs. `64.88 s`, render `62.09 s` vs. `77.19 s`), it collapses shadow/midtone contrast (`L50 = 46.72` vs. `53.79` at `1024 px`), justifying `1024 px` as the quality-optimal default on 16–32 GB Apple Silicon.

![Highlight Protection and Skin Calibration](figures/fig5_highlights_skin.jpg)

![Quantitative Performance & Trade-offs](figures/fig6_performance_charts.svg)

---

## 8. Limitations & Honest Engineering Constraints

1. **Pure Color/Tone Domain Transfer (No Non-Local Relighting):** Because geometry strictly originates from the RAW base, if the generative reference paints an imaginary rim light or relights shadows asymmetrically across large disconnected areas, the 3D LUT absorbs only globally coherent chromatic/tonal statistics rather than hallucinating directional shadows.
2. **Extreme Monochromatic Mixed Stage Lighting:** Heavily saturated narrow-band RGB LED washes inside dark rooms still present ambiguity in a 3D CIE Lab lookup table whenever identical input chromaticities map to opposite creative hues across distant regions.
3. **Hardware Envelope & Throughput:** Local FLUX.2-klein-4B execution (`~66 s` gen + `~69 s` 24 MP render = `~2.2 min/photo`) requires Apple Silicon with $\ge 16\text{ GB}$ unified memory (`6.5 GB` disk for weights). Users on 8 GB Macs or Intel machines fall back automatically to fast CPU culling + direct archival copy.

---

## 9. Generalization & Outlook: Neural-Reference Transfer for Log Video Grading

While this paper validates the architecture on still RAW photographs, every mathematical stage generalizes directly to **Log-encoded cinema & mirrorless video grading** (e.g., **Sony S-Log3 / S-Gamut3.Cine**, **Apple Log**, **ARRI LogC3/C4**):

1. **Scene-Referred Log-to-Working Linearization:** Replacing RAW CFA demosaicing with exact inverse camera log OETFs and primary color-space matrices converts 10-bit/12-bit ProRes or XAVC Log frames cleanly into scene-referred linear working space for identical asinh highlight-safe preconditioning.
2. **Keyframe Neural Reference Synthesis:** Rather than running diffusion inference on all 24–60 frames per second (which would flicker temporally and cost minutes per frame), **only 1–3 representative keyframes per shot cut** require a `FLUX.2-klein-4B` reference pass (~65 s per shot, independent of clip length!).
3. **Temporally Coherent Dual 3D LUT Export (`.cube`):** The resulting $65^3$ (or compact $33^3$) foreground and background CIE Lab LUTs convert algebraically into standard `.cube` 3D LUTs evaluated natively on GPU at **>120 fps in Final Cut Pro or DaVinci Resolve**.
4. **Cross-Shot Palette OT Consistency & Mask Tracking:** Extending our 40-cluster Sinkhorn OT prior across consecutive keyframes within a multi-camera edit anchors skin-tone stability across angle cuts, while lightweight optical-flow / tracking propagation of $\mathbf{M}_{\text{fg}}$ prevents matting flicker across dialogue shots.

Integrating this temporal video LUT engine alongside automated A-Roll moderation editing and multicam B-Roll synchronization is an active research direction in the full **Nuthead AI** ecosystem ([bewegtbild-bock.de/nuthead-ai](https://bewegtbild-bock.de/nuthead-ai)).

---

## 10. Licensing, Open-Source Reproducibility & Attribution

All original algorithms, source code, build scripts, and documentation authored in `bockmar06/nuthead-ai-for-pictures` are released by **Mario Bock** under the **Mario Bock Permissive Commercial & Prominent UI Attribution License (v1.0)** — explicitly permitting **commercial products, plugins, APIs, and services** provided derivative works retain copyright notices and display a clear, unobscured UI attribution directly in the Initiation Interface where users configure or launch the algorithm:

> `"Powered by Mario Bock's Nuthead AI RAW Neural-Reference Transfer Algorithms (https://github.com/bockmar06/nuthead-ai-for-pictures)"`

The standalone macOS release removes all standalone video/audio binaries (`ffmpeg`, `ffprobe`, `parakeet`, `node`), transparently documents upstream PyPI wheel transitive dylibs (`opencv-python-headless` `cv2/.dylibs/`) in `THIRD_PARTY_NOTICES.md` (with source build option `-DWITH_FFMPEG=OFF` for strictly copyleft-free environments), and ships signed & Apple-notarized without bundling generative weights (`FLUX.2-klein-4B`, Apache-2.0, downloaded cleanly on demand by the user). Full Python CLI usage (`algorithms/cli.py`), Swift CoreML helper build scripts (`scripts/build-swift-helpers.sh`), and Tauri 2 desktop sources (`app/`) are included in the repository.

---

## References

1. Labs, B. F. (2026). *FLUX.2-klein-4B Flow-Matched Image Editing Weights (Apache-2.0)*. Hugging Face.
2. Lee, J. (2025). *stable-diffusion.cpp: Pure C/C++ Metal Diffusion & Flow-Matching Inference*. GitHub (MIT).
3. Zhang, K., et al. (2023). *Practical Blind Denoising via Swin-Conv-UNet and Data Synthesis (SCUNet)*. Machine Intelligence Research (Apache-2.0).
4. Apple Inc. (2025). *Vision Framework (`VNGeneratePersonSegmentationRequest`), CoreImage (`CIRAWFilter`), & CoreML GPU Execution*. macOS Developer Documentation.
5. Lugaresi, C., et al. (2019). *MediaPipe Face Landmarker & YuNet OpenCV Zoo* (Apache-2.0 / MIT).
6. Coffin, D., & LibRaw LLC. (2025). *LibRaw Multi-Format RAW Decoder & Darktable RawSpeed Camera Database* (CDDL-1.0 / LGPL-2.1).
7. Cuturi, M. (2013). *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*. NeurIPS.
