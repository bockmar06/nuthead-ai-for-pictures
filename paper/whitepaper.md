# Nuthead AI for Pictures: Full-Resolution RAW Development via Semantic Color Oracles, Decoupled Tone Curves, and Shared-Anchored Dual $65^3$ CIE $L^*a^*b^*$ LUTs

**Author:** Mario Bock, Independent Researcher  
**Repository:** [https://github.com/bockmar06/nuthead-ai-for-pictures](https://github.com/bockmar06/nuthead-ai-for-pictures)  
**Date:** December 14, 2026  

![Nuthead AI for Pictures — Original RAW, AI Color Guide, and Graded Full-Res RAW](figures/fig1_hero_overview.jpg)

---

## Abstract

Generative image-to-image models excel at solving difficult photographic exposure problems—lifting backlit faces, balancing harsh sun, and correcting extreme mixed color casts. Yet exporting synthetic pixels directly violates core RAW photography requirements: resolution caps near $1024\text{ px}$, fine textures blur or drift, and bright whites clip cleanly off the tonal scale. We present **Nuthead AI for Pictures**, a two-track open-source architecture governed by one strict invariant: *zero generative pixels ever appear in the exported photograph*. A temporary $1024\text{ px}$ generative edit serves solely as a semantic color and lighting guide, while 100% of spatial geometry remains anchored on the full-resolution (12–61 MP) 16-bit camera sensor array. Part I gives a holistic visual walkthrough of how brightness curves, spatial masks, and 3D LUT color transfer cooperate. Part II specifies each stage mathematically—including `dark_mood` subject-anchored preconditioning, a fast ~0.1 s flat-patch Immerkaer sensor noise gate, decoupled foreground/background 13-quantile monotonic curves, shared-anchored dual $65^3$ CIE $L^*a^*b^*$ residual LUTs regularized via a 40-cluster entropic Sinkhorn Optimal Transport prior, continuous multi-factor skin restraint, unified sharpness/blink culling, and the extension to temporally coherent **Log Video Color Grading**.

---

# Part I — Intuitive Overview & Visual Walkthrough

## 1. The Core Idea: Aesthetic Guide vs. Untouched Sensor Pixels

Direct AI photo editors and traditional global LUTs fail for opposite reasons:

- **Direct AI editing** understands what matters in a scene (faces vs. bright windows vs. black stage curtains), so its global lighting decisions look remarkably photographic. However, pushing every pixel through a diffusion/flow network caps resolution, alters faces/foliage micro-geometry, and creates synthetic sharpening or upscaling noise.
- **Global mathematical LUTs** preserve megapixel sharpness completely, yet have zero semantic awareness: a single curve cannot brighten a backlit face without blowing out the sky behind it, nor recover skin under extreme colored party light if hues started clustered together.

**Nuthead AI for Pictures takes the best of both worlds** (`fig2`):

![End-to-End Concept: Aesthetic AI Guide vs. Full-Resolution Sensor Pipeline](figures/fig2_pipeline_concept.svg)

1. **Supporting Preparation (Lower Track):** We decode the camera RAW cleanly, give it balanced baseline exposure, white balance, and color-wheel separation (`preconditioning`), and ask a local generative model (`FLUX.2-klein-4B`) on a small `1024 px` copy to propose natural lighting and color harmony. That AI image is **only measured, never saved**.
2. **Core Full-Res Transfer (Upper Track):** We inspect the native 16-bit sensor data for real flat-patch noise, split subjects from background, fit separate foreground and background brightness curves plus dual 3D color lookup tables to match the AI guide, and apply subtle perceptual polish (natural skin contrast preservation and smooth highlight protection) directly onto the untouched high-resolution RAW.

---

## 2. Where Brightness Curves Sit: Foreground vs. Background Decomposition

If a couple stands in deep shadow in front of a bright sky or window, a single brightness curve faces an impossible choice: lifting shadows washes out the bright background, while protecting the window leaves faces dark.

Our transfer therefore begins by segmenting subjects (`fg_matte`) using Vision person/subject segmentation refined with an RGB Fast Guided Filter, and fitting **two completely separate 1D lightness curves** in CIE $L^*$ space (`fig3`):

![Where Brightness Curves Act: Foreground vs. Background Decomposition](figures/fig3_spatial_split_and_curves.jpg)

- **Foreground Curve (amber):** Matches the brightness distribution of people (`A7309525` `1.32x`, `IMG09286` `1.27x`) smoothly using percentile anchors, raising shaded skin and clothing clearly without hard knees.
- **Background Curve (blue):** Moves independently so bright skies (`A7309525`) and indoor windows (`IMG09286`) stay crisp and unclipped.
- **Night & Stage `dark_mood` Lock (bottom row, `LuM201282`):** When more than $55\%$ of the linear sensor image falls in genuine dark shadow (`dark_frac = 0.68`), standard shadow lifting would wash a starry courtyard or black stage curtain into noisy gray. Instead, preconditioning switches to `dark_mood`—anchoring exposure strictly to faces/string lights and keeping the background toe locked near $L^* = 0$ so black stays authentically black.

---

## 3. How Colors Move from AI to RAW: Gamut Spreading & Dual $65^3$ 3D LUTs

Transferring complex color shifts (such as unwinding extreme magenta stage lighting in `A7403803`) faces two classic failure modes:

1. **Clustered Input Colors:** When heavy monochrome light or underexposure compresses all RAW hues into one narrow spot of the $(a^*, b^*)$ color plane, adjacent vertices in a 3D LUT receive conflicting targets or zero samples. Lightweight preconditioning solves this *first* (`fig4`, Top Row Panel 2), unwinding monochromatic casts and gently fanning midtones across the color wheel *identically* for both the AI preview and full-res sensor anchor.
2. **Foreground/Background Color Bleed & AI Softness:** A single global 3D LUT compromises between warm indoor skin and cool sunlit grass (`A7309392`, Bottom Row Panel 1, foreground $\Delta E_{76} = 7.31$). Training two linked $65^3$ lattices—one weighted for foreground, one for background, both pulled toward a Shared Scene LUT—cuts foreground color error to $\Delta E_{76} = 4.31$ (and $1.89$ on `A7309525`) while keeping **100% 24 MP lens sharpness** compared to the soft `1024 px` AI guide (Panel 3 vs. Panel 4).

![How Colors Transfer: Gamut Spreading and Dual 65^3 CIE Lab 3D LUTs](figures/fig4_color_transfer_and_3dlut.jpg)

---

## 4. Adaptive Skin Restraint & Smooth Highlight Recovery

Even an accurate 3D LUT can run into two subtle traps:

- **Over-Damped Well-Lit Portraits (`fig5`, Top Row):** Early global skin-orange clamps worked great when flatly lit tungsten group faces turned overly orange—but applying the same fixed clamp to an already crisp, contrast-rich studio portrait (`A7S08235`) washed natural cheeks gray (face $\Delta E = 7.27$). A **continuous multi-factor skin gate** (`_face_skin_calm_weight`) measures facial dynamic range, high-frequency micro-detail, face area fraction, surround chroma separation, and LUT chroma push: crisp well-lit faces receive almost zero restraint (`0.020`, face $\Delta E = 3.56$), while flatter/warmer scenes ramp smoothly (`0.185–0.689`).
- **Hard Highlight Clipping (`fig5`, Bottom Row):** Pushing curves into $L^* > 98$ burns wedding cake icing and bright white dresses flat. A soft hyperbolic-tangent highlight shoulder above $L^* = 89$ compresses pure luminance without shifting hue, dropping mean $>98\%$ clipping across our 10-scene benchmark from `2.824%` (naive RAW) and `0.902%` (AI guide) down to **`0.010%`**.

![Adaptive Perceptual Guards: Continuous Skin Gate and Highlight Recovery](figures/fig5_skin_calibration_and_highlights.jpg)

---

## 5. Supporting Steps: Noise-Gated Denoising & Automated Culling

Two supporting stages run cleanly around the core transfer:

- **Fast Flat-Patch Noise Gate (~0.1 s, `fig6`):** Running high-ISO denoising *after* steep tone curves distorts chroma noise irreparably, yet unconditionally denoising clean ISO 100 RAWs (`KEF07129`) smears slate and stone micro-texture. Checking flat shadow patches before grading skips clean shots completely (`noiseIndex = 0.611–0.716`, `skipped_clean`) while cleaning noisy shots (`1.936–8.446`, e.g., ISO 12,800 `DSC02982`) *prior* to curves and LUTs.
- **Unified Sharpness & Multi-Cue Blink Culling (`fig7`):** Before a single image is graded, automated culling unifies RAW and bright JPEG scales (`<= 3600 px`), bypasses deceptively crushed dark camera JPEGs back to half-res RAW, scores dominant primary portraits with eye-weighted Laplacian focus (`0.35 * eye + 0.65 * face`, `0.45 * min_focus` for detail scenes without faces), and detects closed eyes via geometric Eye Aspect Ratio + blendshapes without dropping valid looking-down portraits.

| Supporting Noise Gate (`fig6`) | Culling & Multi-Scene Benchmark (`fig7`) |
|---|---|
| ![Supporting Noise Gate](figures/fig6_pre_lut_denoise_gate.jpg) | ![Automated Culling and Benchmark](figures/fig7_culling_and_benchmark.jpg) |

---

# Part II — Structured Algorithmic & Mathematical Specification

## 6. Linear 16-Bit RAW Preparation & Mode-Adaptive Preconditioning (`reference_grade.py`)

Given linear 16-bit sensor array $\mathbf{x}_{\text{lin}} \in [0, 1]^{H \times W \times 3}$ decoded via Apple `CIRAWFilter` / `rawpy` (`gamma=(1,1)`), CIE luminance is computed as $Y = 0.2126 R + 0.7152 G + 0.0722 B$ and darkness fraction as $d_{\text{frac}} = \text{mean}(Y < 0.015)$.

- **Standard Scene Mode ($d_{\text{frac}} \le 0.55$, `normal`):** Filmic exposure gain $g_e = \operatorname{clip}(\min(0.18 / Y_{50},\, \max(1.55 / Y_{98}, 2.8)), 0.72, 15.0)$ passes through a hue-preserving rational highlight shoulder ($\text{knee}=0.36, \text{room}=0.61$). Monochromatic illuminant casts with hue concentration $\text{mono}_{r0} = \|\mathbb{E}[(\cos \theta, \sin \theta)]\|_2$ unwind proportionally via $w_{\text{wb}}$, shadow medians lift softly toward $L^* = 52$, and midtones fan out via $c_{\text{boost}} = \operatorname{clip}(18.5 / \max(C_{50}, 8.0), 1.05, 1.55)$ with neutral/highlight fades (`L* > 70` negative-$b^*$ guard prevents blue highlight flips).
- **Dark Scene Mode ($d_{\text{frac}} > 0.55$, `dark_mood`):** Instead of median luminance (which locks onto black background pixels), `fit_linear_precondition_params` detects subjects via YuNet (`min_area=120`) or salient bright regions ($Y \ge \max(0.010, 0.22 Y_{95})$), targets $0.15 / Y_{\text{face}}$ (or $0.12 / Y_{\text{POI}}$, capped at $g_e \le 12.0$), reduces global WB aggression (`0.75 * wb_s`), attenuates shadow lift with $d_{\text{keep}} = 1 - \operatorname{clip}((d_{\text{frac}} - 0.55)/0.25, 0, 0.85)$, and gates both shadow lift and chroma spreading by $\operatorname{smoothstep}((L^* - 10)/14)$ so deep blacks stay near $L^* = 0$.

Crucially, `apply_linear_precondition(lin, params)` is evaluated *identically* on both the `1024 px` AI input proxy and the full-resolution linear array, guaranteeing an exact shared reference domain.

---

## 7. Fast Native-Resolution Sensor Noise Gate & Pre-LUT Denoising

Camera EXIF ISO alone fails to reflect pushed low-ISO RAWs (`DSC06724`: EXIF ISO 640 pushed `12.11x` exhibits strong shadow noise, `noiseIndex = 2.283`) vs. well-exposed ISO 640 scenes (`IMG08424`: `0.703`). `measure_sensor_noise` computes a zero-mean $3 \times 3$ Immerkaer Laplacian MAD noise index over a $3 \times 3$ grid of $192 \times 192$ native patches restricted to textureless regions (bottom quartile of blurred Sobel edge energy inside $4 < L^* < 92$):

$$\text{noiseIndex} = \max\!\left(\frac{\sigma_{\text{flat},L}}{0.30},\; \frac{\sigma_{\text{flat},C}}{0.60},\; \frac{\sigma_{\text{shad},L}}{0.45},\; \frac{\sigma_{\text{shad},C}}{0.90}\right)$$

- If $\text{noiseIndex} < 1.0$ and $\text{ISO}_{\text{EXIF}} < 2500$: Stage 3 returns `skipped_clean`, passing $\mathbf{x}_{\text{lin}}$ untouched with zero detail smoothing and $\sigma_{\text{grain}} = 0$.
- Otherwise (`noiseIndex >= 1.0`): Pre-LUT neural denoising (CoreML `SCUNet-Real` FP16, blending back $22\%$ high-pass monochrome luma texture $\tau_{\text{keep}}=0.22$, with OpenCV pre-LUT Lab NLM fallback) cleans high-ISO speckles *before* nonlinear curve/LUT inflection bends noise hues.

---

## 8. Scene-Adaptive Generative Oracle (`local_gen.py`)

The $1024\text{ px}$ preconditioned basis image is edited locally (`init_strength=0.60`, `cfg=1.0`, `euler`, `6` steps) using automatic prompt selection driven by `scene_mode`:

- **`normal` (`BASE_QUALITY_PROMPT`):** Natural neutral contrast, ambient exposure faithful to input, faces targeted around `~70%` luminance with clean white balance and highlight/shadow detail retention.
- **`dark_mood` (`DARK_SCENE_QUALITY_PROMPT`):** Exposes main subjects, instruments, and lit faces naturally while explicitly instructing the oracle *not* to brighten black curtains, night skies, or nocturnal shadows into washed-out gray.

SIFT + RANSAC affine registration (`detect_crop`) recovers subtle framing adjustments when enabled (`allowCrop=True`), aligning the high-res RAW crop cleanly to the `1024 px` guide coordinates.

---

## 9. Core Transfer Engine: Matting, Monotonic 1D Curves & Dual $65^3$ Solver (`lut3d.py`)

### 9.1 Foreground/Background Guided Matting (`rgb_matting.py`)
Subject masks are extracted using Apple Vision (`VNGeneratePersonInstanceMaskRequest` / `ForegroundInstanceMaskRequest`) plus zoomed per-person re-segmentation, refined against full-color luminance/chrominance edges via a custom pure-OpenCV 3-channel Fast Guided Filter ($r=16, \varepsilon=0.0012$) producing continuous matte $\mathbf{M}_{\text{fg}} \in [0, 1]^{H \times W}$.

### 9.2 Physical EV Alignment & Decoupled 1D Lightness Curves
First, rational filmic linear-light foreground EV gain aligns median foreground luminance:

$$g_{\text{fg}} = 2^{\operatorname{clip}(\operatorname{median}_{q \in \{50,70,85\}} \log_2(Y_{\text{ref},q} / Y_{\text{src},q}) \cdot \beta_s,\; -0.8,\; 2.5)}$$

Next, two separate 13-quantile monotone curves $C_{\text{fg}}(L^*)$ and $C_{\text{bg}}(L^*)$ (on `L_GRID` of `1001` points, $0 \dots 100$) are fitted directly against the reference with highlight-guard attenuation above $L^* > 72$ and background shadow-toe protection ($\text{slope} \ge 0.20$ for $L^* < 25$). Luminance-linked chroma scaling ($c_{\text{scale}} \in [0.25, 1.45]$) keeps saturation proportional to brightness shifts.

### 9.3 Shared-Anchored Dual $65^3$ CIE $L^*a^*b^*$ Residual Lattice (`lut3d.py`)
Inside `65 x 65 x 65` CIE $L^*a^*b^*$ lattices, a 40-cluster weighted K-means + entropic **Sinkhorn Optimal Transport** plan fills sparse/unobserved palette cells:

$$c_{ij} = \left(\frac{\Delta L^*}{1.35}\right)^2 + (\Delta a^*)^2 + (\Delta b^*)^2, \qquad K_{ij} = \exp\!\left(-\frac{c_{ij}}{210.0}\right)$$

followed by multi-scale Gaussian smoothing across coarse-to-fine lattice bands, 2-pass IRLS Huber weighting, $5\times$ inner-face skin sample weighting, warm-skin shadow protection, and **Bi-Lipschitz $L^*$ monotonicity bounds** ($[0.45, 1.65]\,\Delta_{\text{step}}$). To eliminate seam artifacts across soft mask borders, separate foreground ($\mathbf{L}_{\text{fg}}$) and background ($\mathbf{L}_{\text{bg}}$) lattices are anchored toward a coupled Shared Scene lattice ($\mathbf{L}_{\text{sh}}$) weighted by local vertex support $w_{\text{own}} = s / (s + k)$:

$$\mathbf{L}_{\text{reg}} = \mathbf{L}_{\text{sh}} + w_{\text{own}} \operatorname{clip}(\mathbf{L}_{\text{raw}} - \mathbf{L}_{\text{sh}},\, \pm[12, 20, 24])$$

---

## 10. Continuous Multi-Factor Skin Gate, Highlight Shoulder & Gated Grain

For each detected YuNet face inside its inner skin ellipse, `_face_skin_calm_weight` computes four normalized signals:

1. **Dynamic & Detail Disparity (`dyn_gap`):** Compares 10–90% skin $L^*$ span, highlight headroom ($L^*_{90} - L^*_{50}$), and $3\text{ px}$ high-pass texture energy against the AI reference.
2. **Chromatic Excess (`sat_over`, `mod_sat`):** Measures median chroma $C_{\text{med}}$ beyond `24.5` and $a^*_{\text{med}}$ beyond `18.5`.
3. **Contextual Factors:** Surround separation `sep_factor` $\in [0.85, 1.15]$ (face chroma vs. surrounding non-skin ring), face area fraction `size_factor` $\in [0.65, 1.0]$ (close-ups preserve natural warmth), and LUT chroma push `push_factor` $\in [0.85, 1.15]$ relative to preconditioned RAW chroma.

The resulting continuous weight `calm_w` $\in [0, 0.95]$ smoothly interpolates radial skin damping: crisp portraits (`A7S08235`: `0.020`) keep full lively facial color while over-saturated flat tungsten group shots (`230_indoor`: `0.689`) are restrained without graying crisp skin. Finally, an orange high-chroma soft limiter ($C > 43$), an analytic pure-$L^*$ highlight shoulder ($\text{knee}=89.0, \text{room}=9.8$), and noise-gated monochrome micro-grain ($\sigma_{\text{grain}} = 0$ whenever Stage 3 skipped) complete full-resolution tiled rendering.

---

## 11. Unified Sharpness & Look-Down-Safe Multi-Cue Culling (`faces_cpu.py`, `photo_core.py`, `adapter.py`)

To reliably eliminate out-of-focus and blinking burst frames without dropping low-key scenes or candid looking-down shots:

- **Unified Scale & Dark-JPEG Bypass:** Camera companion JPEGs are resized to $\le 3600\text{ px}$ to match half-res RAW pixel pitch; any dark companion JPEG ($\text{median} < 0.18$, $P_{75} < 0.30$, or $P_{95} < 0.45$) is bypassed automatically in favor of half-res 16-bit RAW decoding.
- **Dominant-Face & Detail Separation:** Primary dominant faces ($\text{area} \ge 0.40 \max(\text{area})$) are scored as $f_{\text{comb}} = 0.35\,f_{\text{eye}} + 0.65\,f_{\text{face}}$ against calibrated thresholds `0.052 / 0.062 / 0.068` (`soft / balanced / strict`); scenes with zero faces use `0.45 * min_focus`.
- **Multi-Cue Blink Logic:** Evaluates worst dominant face (`area >= 0.45 * max`) across minimum bilateral eye blendshape `blink_min`, maximum `blink_max`, geometric landmark Eye Aspect Ratio `ear_min`, and `look_down` blendshape: catches true blinks `(bmn > 0.45 and emn < 0.16 and lkd < 0.50) or (bmn > 0.76) or (bmx > 0.82 and bmn > 0.55 and lkd < 0.65)` while sparing downward glances (`A7309377`, `A7309392`).

---

## 12. Experimental Evaluation (10 Personal Sony RAW Scenes + Culling Matrix)

| Scene | ISO | Mode | Noise Gate (`nIdx`) | FG / All $\Delta E_{76}$ | Naive / Ref / Final Clip $>98\%$ | Skin Weight `calm_w` |
|---|---:|---|---|---:|---|---|
| `KEF07129` (Landscape) | 100 | `normal` | `skipped_clean` (`0.684`) | `2.49` | `0.000%` / `0.000%` / `0.001%` | `0.000` |
| `IMG08424` (Backlit Couple) | 640 | `normal` | `skipped_clean` (`0.703`) | `3.23` / `2.68` | `0.012%` / `0.011%` / `0.002%` | `0.589` |
| `A7309377` (Harsh Sunlight) | 100 | `normal` | `skipped_clean` (`0.611`) | `3.11` / `2.89` | `10.762%` / `2.180%` / `0.013%` | `0.000` |
| `A7309525` (Overcast Sky) | 125 | `normal` | `skipped_clean` (`0.716`) | `1.89` / `2.97` | `7.077%` / `0.018%` / `0.002%` | `0.647` |
| `A7309392` (Gazebo Duo) | 1000 | `normal` | `coreml` (`2.046`) | `4.72` / `5.73` | `6.738%` / `5.419%` / `0.086%` | `0.002` |
| `A7S08235` (Studio Portrait) | 1600 | `normal` | `coreml` (`1.977`) | `2.68` / `2.63` | `0.203%` / `0.175%` / `0.000%` | `0.020` |
| `IMG09286` (Window Backlight) | 1600 | `normal` | `coreml` (`1.936`) | `2.88` / `2.52` | `2.919%` / `0.421%` / `0.000%` | `0.054` |
| `LuM201282` (Night Courtyard) | 2500 | `dark_mood` | `coreml` (`4.442`) | `3.10` / `4.99` | `0.507%` / `0.340%` / `0.000%` | `0.315` |
| `A7403803` (Magenta Light) | 5000 | `normal` | `coreml` (`3.067`) | `6.83` / `6.63` | `0.018%` / `0.087%` / `0.000%` | `0.185` |
| `DSC02982` (Night High-ISO) | 12800 | `normal` | `coreml` (`8.446`) | `4.98` / `5.47` | `0.005%` / `0.367%` / `0.000%` | `0.252` |
| **Mean across $n=10$** | — | — | **4 skipped / 6 denoised** | **`3.59` / `3.90`** | **`2.824%` → `0.902%` → `0.010%`** | continuous |

Unified culling validation achieved **22 / 22** accurate separation across 8 verified blurry frames (`0.0366–0.0587`), 1 blink frame (`UC2026_129`), 9 sharp portraits (`0.0661–0.1293`, including `A7309377` and `A7309392` looking down), and 4 sharp detail/low-face frames (`0.0308–0.0870`).

---

## 13. Limitations & Outlook: Temporally Coherent Log Video Color Grading

### 13.1 Honest Limitations
- Extreme localized AI edits (e.g., painterly local relighting in isolated spots) cannot be captured by a global FG/BG pair of 3D LUTs—this boundary is intentional so synthetic AI geometry cannot leak into photographs.
- Non-linear film/colored stage casts (e.g., intense disco lasers affecting half of a face) remain bounded by the smoothness of continuous 3D lattices (`max_delta`), yielding faithful photographic color recovery (`A7403803` `all_dE = 6.63`) rather than synthetic inpainting.

### 13.2 Generalization to Log Video Grading (S-Log3, Apple Log, ARRI LogC3/C4)
Because the entire core transfer operates on scene-referred linear light plus decoupled CIE $L^*a^*b^*$ curves and continuous $65^3$ lattices, the exact architecture extends naturally to **Log Video Color Grading**:

1. **Swap RAW Decode for Log Inverse OETF:** Replace Bayer RAW demosaicing with exact logarithmic inverse transfer functions (Sony S-Log3/S-Gamut3.Cine, Apple Log, ARRI LogC3/LogC4).
2. **Sparse Keyframe Oracles Instead of Per-Frame Diffusion:** Rather than calling a generative model on every video frame ($24\text{–}60\text{ fps}$), run the `1024 px` oracle once per editorial shot/cut (or `1–3` representative keyframes), preventing frame-to-frame temporal flicker by construction.
3. **Direct `.cube` 3D LUT Export & Multi-Cam Alignment:** Serialize the resulting regularized $65^3$ lattices directly as GPU-standard `.cube` LUTs, and anchor A-Cam/B-Cam shots across multicam edits using cross-angle Sinkhorn Optimal Transport matching.

---

## 14. License, Attribution & References

Released by **Mario Bock** under the **Mario Bock Permissive Commercial & Prominent UI Attribution License (v1.0)** ([`../LICENSE`](../LICENSE)). Derivative apps, plugins, or services with an interactive UI must display clearly in their Initiation Interface:

> `Powered by Mario Bock's Nuthead AI RAW Neural-Reference Transfer Algorithms (https://github.com/bockmar06/nuthead-ai-for-pictures)`

### References
1. He, K., Sun, J., & Tang, X. (2013). *Guided Image Filtering*. IEEE TPAMI.
2. Immerkaer, J. (1996). *Fast Noise Variance Estimation*. Computer Vision and Image Understanding.
3. Cuturi, M. (2013). *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*. NeurIPS.
4. Zhang, K. et al. (2023). *Practical Blind Image Denoising via Swin-Conv-UNet and Data Synthesis* (SCUNet). Machine Intelligence Research.
5. Black Forest Labs (2025). *FLUX.2-klein-4B* Apache-2.0 Weights (`sd-cli` / `stable-diffusion.cpp`).
6. MediaPipe / Google (2023). *Face Landmarker & Blendshapes*; OpenCV *YuNet*; Apple *Vision* & *Core Image RAW*.
