# Nuthead AI for Pictures: Full-Resolution RAW Development via Semantic Color Oracles, Decoupled Tone Curves, and Linked Dual $65^3$ CIE $L^*a^*b^*$ LUTs

**Author:** Mario Bock, Independent Researcher  
**Repository:** [https://github.com/bockmar06/nuthead-ai-for-pictures](https://github.com/bockmar06/nuthead-ai-for-pictures)  
**License:** Apache License, Version 2.0 + Prominent UI Attribution (`with algorithm by Mario Bock`)  
**Date:** December 14, 2026  

![Nuthead AI for Pictures — Original RAW, AI Color Guide, and Graded Full-Res RAW](figures/fig1_hero_overview.jpg)

---

## Abstract

Generative image-editing models demonstrate remarkable perceptual intelligence on hard lighting—rescuing backlit portraits, unwinding extreme party color casts, and balancing mixed indoor/outdoor illumination. Yet saving synthetic outputs directly destroys photographic integrity: resolution caps near $1024\text{ px}$, skin and lens micro-detail smooth or drift, and bright highlights clip hard. **Nuthead AI for Pictures** enforces one strict architectural invariant: *zero generative pixels ever appear in the exported photograph*. A bounded $1024\text{ px}$ generative edit functions purely as an aesthetic color and exposure guide, constrained by mode-adaptive linear RAW preconditioning (`normal` vs. closely aligned `dark_mood`) so the oracle enhances faithful scene lighting instead of hallucinating a generic aesthetic. Across 100% untouched full-resolution (12–61 MP) 16-bit sensor data, the engine executes a ~0.1 s flat-patch Immerkaer sensor noise gate (preserving clean ISOs untouched while extracting high-pass monochrome luminance residual prior to CoreML denoising on high-ISO frames), Vision + 3-channel Fast Guided Filter subject splitting, decoupled 1D curves, tightly linked dual $65^3$ CIE $L^*a^*b^*$ LUTs anchored to a 40-cluster entropic Sinkhorn Optimal Transport prior, a continuous worst-case skin safety check, pure-$L^*$ highlight compression, and subtle authentic original RAW luminance grain. Across 13 diverse Sony RAW scenes (`ISO 100–12,800`), the system achieves mean foreground $\Delta E_{76} = 3.98$, reduces highlight clipping $271\times$ vs. naive RAW ($2.172\% \to 0.008\%$), cleanly skips denoising on 4/13 low-ISO RAWs, and transfers **1:1 to video color grading** with mature automatic matting tools ready today.

---

# Part I — Intuitive Overview & Visual Walkthrough

## 1. End-to-End Pipeline Order & Architectural Separation

Conventional automation forces a false binary choice: pure generative editing (semantically smart, spatially destructive) versus global mathematical filters (spatially lossless, semantically blind). **Nuthead AI for Pictures** resolves the trade-off by routing **Color Intelligence** and **Spatial Pixels** along strictly decoupled tracks in the exact execution sequence below (`fig2`):

![End-to-End Concept: Culling -> Preconditioning -> 1024 px AI Oracle -> Full-Res Sensor Transfer](figures/fig2_pipeline_concept.svg)

1. **Ingest, Culling & Straightening (Steps 1–2):** All 16-bit linear camera RAW files pass an automated pre-filter that drops blurry/motion-blurred shots, closed-eye portraits, and redundant burst frames, while leveling horizon roll/tilt directly from camera metadata.
2. **Shared Preparation & Dark/Normal Detection (Step 3):** Linear sensor data is preconditioned with baseline exposure, contrast, monochrome-cast white balance, and midtone hue spreading, while classifying standard lighting vs. intentionally dark scenes (`dark_mood`).
3. **Bounded `1024 px` AI Color Oracle (Step 4, Non-Exported):** Using that preconditioned image strictly as a structured *hint* together with scene-adaptive system prompts, a local generative model (`FLUX.2-klein-4B`) proposes refined exposure, neutral contrast, and realistic skin tones. Its pixels are *measured and immediately discarded*.
4. **Full-Resolution Sensor Rendering (Steps 5–8):** Starting back on your original 16-bit RAW, the core engine applies conditional Pre-LUT denoising (saving the original RAW luminance differential), global EV alignment + soft foreground/background 1D curves, shared-anchored dual $65^3$ 3D LUTs, a worst-case skin safety check comparing edited skin back against the original RAW, pure-$L^*$ highlight roll-off, and subtle real RAW grain.

Additional challenging examples—including silhouetted backlighting, dark-stage close-ups, and severe pink/magenta party lighting—are shown across full frames in `fig3`:

![Additional Lighting Examples Including Magenta Party Light Skin Recovery](figures/fig3_more_lighting_examples.jpg)

---

## 2. Why RAW Preparation & `1024 px` Resolution Unlock Reliable AI Guidance (`fig4`)

Two design choices make the AI oracle trustworthy across extreme real-world shoots (`fig4`):

![RAW Preconditioning Prepares Difficult Lighting Cleanly for the AI Guide](figures/fig4_raw_preparation_for_ai.jpg)

- **Why the AI Needs a Structured Preconditioned Hint (`Column 1 -> Column 2`):**
  Unmodified RAWs under monochromatic LEDs (`A7403803`, top row) pack nearly every pixel into one saturated magenta wedge (`C50 = 37.87`); dark scenes (`Scene_ConcertStage`, middle row) leave human eyes too dark for stable palette judgment; extreme backlights (`IMG08424`, bottom row) hide subjects inside shadow noise. Preconditioning unwinds heavy monochromatic casts, gently fans midtone hues apart, and triggers `dark_mood` when `>55%` of linear luminance is dark—anchoring brightness on lit subjects instead of raising deep black backgrounds into noisy gray. Because both the AI input and our downstream 3D LUT anchor use this identical preconditioning step, the oracle never reinvents the photograph from scratch—it delivers faithful light and skin targets without generic "AI look" drift.
- **Why `1024 px` Oracle Resolution Matters (`Column 2 -> Column 3`):**
  Running diffusion/flow editors at smaller resolutions (`<= 512 px`) collapses eye, lip, and skin micro-contrast into coarse blocks, pushing models toward crunchy global contrast and blown highlights. At `1024 px`, facial geometry stays crisp and readable—yielding calmer, neutral contrast, natural ~`70% L*` face exposure, and cleaner color separation.

---

## 3. Step-by-Step Transfer From AI Guide to Untouched Full-Res RAW (`fig5`)

Figure 5 opens the transfer black box across three completely different lighting regimes, showing each intermediate full-frame state between the preconditioned anchor and the final full-resolution export:

![Step-by-Step Transfer Stages from Preconditioned Anchor to Final Graded Full-Res RAW](figures/fig5_ai_to_raw_walkthrough.jpg)

1. **Column 1 (`Preconditioned RAW`):** Balanced exposure/spread starting anchor matched to the AI input domain.
2. **Column 2 (`FG / BG Split Matte`):** Vision person/subject segmentation refined by a 3-channel RGB Fast Guided Filter splits people/subjects (`amber`) cleanly from surroundings (`blue`) along fine hair, veil, and instrument boundaries.
3. **Column 3 (`After 1D Tone Curves`):** Separate smooth monotonic 1D curves lift foreground subjects cleanly (`A7309525` couple) without pushing clouds or bright skies over `100 L*`, while keeping `Scene_CelloDetail` dark background shadows anchored near black.
4. **Column 4 (`After Dual 65³ 3D LUTs`):** Paired foreground and background $65^3$ CIE $L^*a^*b^*$ LUTs—tightly pulled toward a shared Optimal Transport scene prior so foreground and background LUTs never drift far apart—unwrap severe pink/magenta stage casts (`A7403803`) back into natural brick, dress, and neutral white balance.
5. **Column 5 (`Final Full-Res Output`):** Continuous worst-case skin calibration, pure-$L^*$ highlight shoulder (`L* > 89`), and genuine original RAW luminance grain complete the 12–33 MP render without a single hallucinated pixel.

---

## 4. Curves, Color Spread, Worst-Case Skin Safety & Genuine RAW Grain (`fig6`)

![Decoupled 1D Curves, Color-Wheel Spread, Worst-Case Skin Check, Highlight Shoulder and Noise Gate](figures/fig6_curves_skin_and_denoise.jpg)

- **Why Decoupled Curves & Dual LUTs Work (`Row 1`):** Plotting real $L^*_{\text{in}} \to L^*_{\text{out}}$ curves shows foreground curves rising comfortably above background curves in backlight (`A7309525`) while `dark_mood` keeps the sky/background toe pinned near zero (`LuM201282`). Simultaneously, the $(a^*, b^*)$ scatter on `A7403803` confirms how preconditioning fans clustered magenta RAW pixels out across the color wheel so the Dual $65^3$ LUT centers skin and neutrals cleanly.
- **Worst-Case Adaptive Skin Safety Check (`Row 2`):** Unconditional skin-orange suppression destroys crisp, well-lit studio portraits (`A7S08235`: washing cheeks gray, $\Delta E = 7.27$). Comparing post-LUT facial luminance contrast and detail back against the original RAW yields a continuous gate `calm_w` $\in [0, 0.95]$: well-lit crisp faces receive near-zero damping (`0.020`, $\Delta E = 2.63$), while flat, heavily shifted indoor shoots activate calm protection automatically (`0.185–0.689`). Adjacent highlights above $L^* = 89$ pass through a smooth `tanh` shoulder that reduces `>98%` clipping $271\times$ vs. naive RAW.
- **Pre-LUT Sensor Noise Gate & 100% Authentic Original RAW Grain (`Row 3`):** Clean ISO 100 captures (`KEF07129`, `nIdx = 0.684`) bypass denoising (`skipped_clean`, 0% blur). Noisy high-ISO shots (`DSC02982`, ISO 12,800, `nIdx = 8.446`) run Pre-LUT CoreML `SCUNet-Real` denoising *before* curves bend sensor noise, keeping `22%` real luma detail while extracting the high-pass monochrome luminance residual between original and denoised RAW (`orig_y - cln_y`). That pure monochrome differential—free of LUT-distorted chroma noise—is gently blended back after grading (`L* = 6–92`), ensuring zero synthetic PRNG grain anywhere.
- **Brief Note on Automated Culling:** Pre-run filtering combines eye-weighted portrait focus (`0.35 * eye + 0.65 * face`) with noise-cleaned multiscale edge steepness (`grad(0.5)/grad(2.8)`) to catch motion blur and shallow-DoF bokeh misses, look-down-safe multi-cue blink checks, and grayscale ORB+RANSAC burst deduplication immune to RAW/JPEG color divergence—configured in UI solely through simple checkboxes (`Discard blurry`, `Discard closed eyes`, `Group bursts`) with no fragile sensitivity sliders.

---

# Part II — Structured Algorithmic & Mathematical Specification

## 5. Linear Preconditioning & Mode-Adaptive Oracle Prompts (`reference_grade.py`, `local_gen.py`)

Given linear 16-bit sensor array $\mathbf{x}_{\text{lin}} \in [0, 1]^{H \times W \times 3}$ (`gamma=(1,1)` via `CIRAWFilter` / `rawpy`), CIE luminance $Y = 0.2126 R + 0.7152 G + 0.0722 B$ yields shadow fraction $d_{\text{frac}} = \text{mean}(Y < 0.015)$:

- **Standard Lighting ($d_{\text{frac}} \le 0.55$, `normal`):** Filmic gain $g_e = \operatorname{clip}(\min(0.18 / Y_{50},\, \max(1.55 / Y_{98}, 2.8)), 0.72, 15.0)$ passes through a hue-preserving rational knee ($\text{knee}=0.36, \text{room}=0.61$). Monochromatic illuminant concentration $\text{mono}_{r0} = \|\mathbb{E}[(\cos \theta, \sin \theta)]\|_2$ unwinds proportional white balance, and midtone chroma fans via $c_{\text{boost}} = \operatorname{clip}(18.5 / \max(C_{50}, 8.0), 1.05, 1.55)$ with neutral/highlight fades (`L* > 70` negative-$b^*$ guard prevents blue highlight flips).
- **Dark Scene Mode ($d_{\text{frac}} > 0.55$, `dark_mood`):** Instead of median luminance, `fit_linear_precondition_params` anchors exposure to YuNet face pixels ($0.15 / Y_{\text{face}}$) or bright salient regions ($0.12 / Y_{\text{POI}}$, capped at $g_e \le 12.0$), reduces WB aggressiveness (`0.75 * wb_s`), attenuates shadow lifting via $d_{\text{keep}}$, and gates shadow adjustments by $\operatorname{smoothstep}((L^* - 10)/14)$ so deep blacks remain anchored near $L^* = 0$.
- **Closely Aligned Universal System Prompts:** Rather than injecting brittle motif-specific nouns, `DARK_SCENE_QUALITY_PROMPT` aligns closely with `BASE_QUALITY_PROMPT`—instructing `FLUX.2-klein-4B` at `1024 px` (`init_strength=0.60, cfg=1.0, 6 steps`) to preserve the original mood, lighting spirit, and ~`70%` natural facial luminance while leaving intentionally dark backgrounds/shadows authentically dark rather than washed-out gray.

---

## 6. Fast Native-Resolution Sensor Noise Gate & Genuine RAW Differential Grain

Because EXIF ISO alone misses pushed underexposed RAWs, `measure_sensor_noise` evaluates a zero-mean $3 \times 3$ Immerkaer Laplacian MAD noise index over a $3 \times 3$ grid of $192 \times 192$ native patches inside textureless zones (bottom quartile of Sobel energy within $4 < L^* < 92$):

$$\text{noiseIndex} = \max\!\left(\frac{\sigma_{\text{flat},L}}{0.30},\; \frac{\sigma_{\text{flat},C}}{0.60},\; \frac{\sigma_{\text{shad},L}}{0.45},\; \frac{\sigma_{\text{shad},C}}{0.90}\right)$$

- If $\text{noiseIndex} < 1.0$ and $\text{ISO}_{\text{EXIF}} < 2500$: Stage 3 returns `skipped_clean` with zero filtering and `grainSigma = 0.0`.
- Otherwise (`noiseIndex >= 1.0`): Pre-LUT CoreML `SCUNet-Real` (FP16) cleans sensor color/luma speckles while retaining `22%` real RAW texture (`texture_keep = 0.22`). For heavy high-ISO captures ($\text{ISO}_{\text{eff}} \ge 5000$), the differential monochrome high-pass texture between pre-denoised `lifted_u16` and denoised `clean_u16`:

$$\Delta Y_{\text{grain}} = (Y_{\text{orig}} - Y_{\text{clean}}) - G_{\sigma=1.4} * (Y_{\text{orig}} - Y_{\text{clean}})$$

is quantized into signed `int8` (`orig_grain_i8`) and lightly blended into final Lab $L^*$ inside midtones ($6 < L^* < 92$) after all 3D LUTs have finished—reintroducing 100% genuine sensor structure with zero synthetic noise or LUT-amplified chroma speckles.

---

## 7. Matting, Decoupled 1D Curves, Linked Dual $65^3$ LUTs & Skin Gate

1. **Subject Matting (`rgb_matting.py`):** Apple Vision person/foreground segmentation + zoomed per-person re-segmentation refined by a pure-OpenCV 3-channel RGB Fast Guided Filter ($r=16, \varepsilon=0.0012$) yields soft matte $\mathbf{M}_{\text{fg}} \in [0, 1]^{H \times W}$.
2. **Physical EV + Decoupled 1D Lightness Curves:** Rational filmic linear-light foreground EV gain $g_{\text{fg}} = 2^{\operatorname{clip}(\operatorname{median}_{q \in \{50,70,85\}} \log_2(Y_{\text{ref},q}/Y_{\text{src},q}) \cdot \beta_s,\, -0.8,\, 2.5)}$ aligns foreground exposure, followed by separate 13-quantile monotone curves $C_{\text{fg}}(L^*)$ and $C_{\text{bg}}(L^*)$ with highlight guard (`L* > 72`) and background shadow-toe slope protection (`slope >= 0.20` for `L* < 25`).
3. **Linked Dual $65^3$ CIE $L^*a^*b^*$ Lattices (`lut3d.py`):** Within `65 x 65 x 65` grids, a 40-cluster K-means + entropic Sinkhorn Optimal Transport plan (`K_{ij} = exp(-c_{ij}/210)`) populates sparse palette cells cleanly, refined by multi-scale Gaussian smoothing, 2-pass IRLS Huber regression, $5\times$ inner-skin weighting, warm-skin shadow protection, and Bi-Lipschitz $L^*$ bounds ($[0.45, 1.65]\,\Delta_{\text{step}}$). Anchoring $\mathbf{L}_{\text{fg}}$ and $\mathbf{L}_{\text{bg}}$ toward a coupled Shared Scene prior $\mathbf{L}_{\text{sh}}$ prevents foreground/background palette seams.
4. **Continuous Skin Safety Check & Highlight Shoulder:** For each face ellipse, `_face_skin_calm_weight` combines dynamic range gap, $3\text{ px}$ high-pass texture ratio, chromatic excess beyond $C > 24.5$, surround chroma separation, face size, and LUT chroma push into continuous `calm_w` $\in [0, 0.95]$, sparing crisp well-lit portraits (`0.020`) while moderating flat oversaturated shots (`0.32–0.69`), finished by an orange high-chroma limiter ($C > 43$) and analytic pure-$L^*$ `tanh` roll-off ($\text{knee}=89.0, \text{room}=9.8$).

---

## 8. Multiscale Culling & Burst-Blink Deduplication (`photo_core.py`, `faces_cpu.py`, `adapter.py`)

To eliminate false sharpness passes caused by correlated high-ISO noise or tiny motion-blurred faces as well as ungrouped LED-flicker bursts:
- **Noise-Cleaned Multiscale Edge Steepness:** Alongside normalized Laplacian `focus()`, `edge_steepness(rgb)` applies adaptive NLM noise suppression tuned to measured high-pass noise $\sigma_n$, then computes median structural edge steepness $\operatorname{median}(\|\nabla_{0.5}\| / (\|\nabla_{2.8}\| + 10^{-4}))$ on face crops (`thr = 1.18`) and full 1600 px non-face scenes (`thr = 1.78`, `min_focus * 0.85`).
- **Color-Shift-Immune Burst Grouping & Open-Eye Preference:** `similar()` no longer rejects pairs on HSV histogram shift alone when DCT hash similarity (`h <= 28`) allows grayscale ORB + RANSAC partial-affine verification (`inliers >= 0.65`, `coverage > 0.15`). Within viable burst siblings, frames with open eyes (`blink <= 0.42`) automatically outrank squint/half-blink siblings (`blink > 0.42`).
- **Two-Stage Post-Denoise Verification & Idle-Aware Overlap:** For noisy or borderline Stage-1 survivors (`ISO >= 2500` or `focus < 0.095`), `verify_sharpness_post_denoise()` extracts a native 1:1 face or focal-plane tile (`<= 512 px`), runs 1-tile CoreML denoising before invoking the generative oracle, and verifies real post-denoise edge sharpness (`19/19` ground-truth pass), promoting the next sharp burst sibling if needed. Batch execution overlaps oracle generation for frame `N+1` with full-resolution grading of frame `N` only when user input is idle (`HIDIdleTime >= 60 s`, `>= 22 GB` RAM), staying unobtrusive during interactive desktop use.

---

## 9. Quantitative Summary Across 13 Personal Sony RAW Scenes

| Scene | EXIF ISO | Mode | Denoiser / `noiseIndex` | `calm_w` | `fg_dE` | `all_dE` | `>98%` Clip (`Final`) |
|---|---|---|---|---|---|---|---|
| `KEF07129` (Castle Landscape) | 100 | `normal` | `skipped_clean` (`0.684`) | 0.000 | 2.49 | 2.49 | 0.001% |
| `IMG08424` (Deep Shadow Backlight) | 640 | `normal` | `skipped_clean` (`0.703`) | 0.589 | 3.23 | 2.68 | 0.002% |
| `A7309377` (Direct Sunlight) | 100 | `normal` | `skipped_clean` (`0.611`) | 0.000 | 3.11 | 2.89 | 0.013% |
| `A7309525` (Backlit Couple) | 125 | `normal` | `skipped_clean` (`0.716`) | 0.647 | 1.89 | 2.97 | 0.002% |
| `A7309392` (Mixed Daylight/Door) | 1000 | `normal` | `coreml` (`2.046`) | 0.002 | 4.72 | 5.73 | 0.086% |
| `A7S08235` (Crisp Studio Portrait) | 1600 | `normal` | `coreml` (`1.977`) | 0.020 | 2.68 | 2.63 | 0.000% |
| `IMG09286` (Soft High-ISO Indoor) | 1600 | `normal` | `coreml` (`1.936`) | 0.054 | 2.88 | 2.52 | 0.000% |
| `LuM201282` (Night String Lights) | 2500 | `dark_mood` | `coreml` (`4.442`) | 0.315 | 3.10 | 4.99 | 0.000% |
| `A7403803` (Extreme Pink Stage Light) | 5000 | `normal` | `coreml` (`3.067`) | 0.185 | 6.83 | 6.63 | 0.000% |
| `DSC02982` (Extreme High-ISO Reception) | 12800 | `normal` | `coreml` (`8.446`) | 0.252 | 4.98 | 5.47 | 0.000% |
| `Scene_ReceptionGlasses` | 12800 | `dark_mood` | `coreml` (`9.829`) | 0.000 | 6.35 | 6.41 | 0.000% |
| `Scene_CelloDetail` | 12800 | `dark_mood` | `coreml` (`7.481`) | 0.000 | 4.07 | 3.77 | 0.000% |
| `Scene_ConcertStage` | 10000 | `dark_mood` | `coreml` (`4.851`) | 0.000 | 5.46 | 3.41 | 0.000% |
| **13-Scene Aggregate** | **100–12800** | **9 norm / 4 dark** | **4 skipped / 9 CoreML** | **0.00–0.65** | **3.98** | **4.05** | **0.008%** |

*(Mean highlight clipping >98%: Naive RAW `2.172%` · AI Guide `0.744%` · Graded Final `0.008%` — **271× reduction vs. naive RAW**.)*

---

## 10. Next Step & Outlook: 1:1 Transfer to Video Footage (Log & RAW)

Every architectural piece of **Nuthead AI for Pictures** was designed from inception to generalize **1:1 onto motion-picture Log and RAW video** (Sony S-Log3, Apple Log, ARRI LogC3/C4, ProRes RAW). Modern automatic video matting and segmentation models already generate temporally smooth foreground/background alpha mattes, and all downstream grading modules in this repository are complete and ready today:

1. **Swap Only Input Decode:** Replace linear RAW decoding with exact logarithmic camera OETF inversion (converting camera Log directly to linear scene light).
2. **Keyframe-Only AI Oracle:** Evaluate the `1024 px` oracle on just **1–3 representative keyframes per editorial shot** instead of every frame—eliminating diffusion flicker completely while keeping scene-level exposure and skin targets consistent.
3. **Export Temporal-Free Dual `.cube` LUTs:** Solve the shared-anchored dual $65^3$ lattices and 1D curves once per cut, blend smoothly across automatic foreground/background video masks, and retain native monochrome grain/detail cleanly at up to 6K+ cinema timelines.

**The Proof of Concept for Log Video Color Grading will follow shortly, with the full production implementation shipping directly inside [Nuthead AI](https://bewegtbild-bock.de/nuthead-ai).**

---

> **License & Mandatory Prominent UI Attribution (`Apache-2.0` + Section 4(d) UI Credit):** Authored by **Mario Bock** under the **Apache License, Version 2.0 + Prominent UI Attribution Notice** (`LICENSE`, `NOTICE`). Commercial use, modification, and redistribution are permitted; any graphical or interactive derivative product incorporating these algorithms **MUST** clearly display `with algorithm by Mario Bock` directly inside the UI trigger area where the user configures or starts the algorithm.
