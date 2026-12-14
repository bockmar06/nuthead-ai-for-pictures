# Nuthead AI for Pictures: Algorithmic Architecture for Full-Resolution RAW Development via Semantic Color Oracles, Dual $65^3$ CIE $L^*a^*b^*$ Lattices, and Adaptive Perceptual Guards

**Mario Bock**  
*Independent Researcher*  
`https://github.com/bockmar06/nuthead-ai-for-pictures` · [Full Nuthead AI Suite](https://bewegtbild-bock.de/nuthead-ai)  
December 2026

---

## Abstract

Diffusion and flow-matching image-editing models exhibit strong semantic visual judgment—knowing intuitively how much to open shadows inside a shaded gazebo, how to balance mixed window light, and how to preserve sky drama behind a silhouetted subject—yet direct generative outputs violate the fundamental requirements of photographic RAW development. Generative synthesis constrains output dimensions ($\le 1024\text{ px}$), subtly alters facial identity, eyelashes, foliage geometry, and fabric weaves, clips diffuse specular highlights, and introduces chromatic diffusion speckle upon upscaling. Conversely, conventional parametric color grading struggles to solve spatially heterogeneous lighting cleanly without manual brushing.

We present **Nuthead AI for Pictures**, a completely local, open-source algorithmic architecture that resolves this trade-off through one strict architectural invariant: **synthetic pixels never leave the statistics estimator**. Instead of exporting generated imagery, a bounded semantic proxy (`1024 px`) serves purely as an *aesthetic color oracle* whose exposure, tonal curves, white balance, and regional palette relationships are decomposed, regularized, and transferred onto the untouched full-resolution (`12–61 MP`) linear 16-bit sensor image.

Our pipeline introduces six coupled algorithmic contributions: (1) **Gamut-Spreading Linear Preconditioning**, expanding narrow RAW tonal and chromatic clusters prior to lookup-table fitting so 3D lattice knots remain well conditioned; (2) a **Fast Flat-Patch Sensor Noise Gate** using Immerkaer's $3 \times 3$ Laplacian noise estimator over smooth gradient masks so genuinely noisy high-ISO frames are denoised *before* nonlinear LUT distortion while clean low-ISO RAWs bypass denoising untouched with zero optical detail loss; (3) **Vision + Fast Guided Spatial Decomposition** yielding halo-free foreground and background mattes across sheer fabrics and hair; (4) **Shared-Anchored Dual $65^3$ CIE $L^*a^*b^*$ Residual 3D LUTs** regularized by a 40-cluster entropic Sinkhorn Optimal Transport prior, multi-scale Gaussian confidence blending, two-pass IRLS robustness, $5\times$ inner-face importance weighting, bi-Lipschitz column monotonicity bounds, and warm-skin shadow locks; (5) a **Luminance-Detail-Gap Facial Skin Gate** that suppresses synthetic highlight-induced color buildup on flatly lit faces while preserving natural skin chroma whenever original sensor facial contrast already matches the oracle; and (6) **Pure-Luminance Highlight Protection & Noise-Gated Micro-Grain**. Across an open-source evaluation benchmark of eight personal full-resolution Sony ARW photographs (`ILCE-7SM3`, `ILCE-7M3`, `ILCE-6500`; linear pushes up to $12.11\times$), the architecture preserves **100% native optical geometry**, achieves a mean overall color fit of **$\Delta E_{76} = 3.20$** (foreground **$3.01$**) to the semantic oracle, and cuts highlight clipping ($L^* > 98\%$) by **$277\times$** versus naive linear RAW development ($4.152\% \to 0.015\%$) and **$74\times$** versus the raw generative oracle ($1.115\% \to 0.015\%$). We conclude by deriving how this keyframe-oracle + `.cube` dual-lattice decomposition generalizes directly to **temporally coherent Log Video Color Grading** (Sony S-Log3, Apple Log, ARRI LogC3/C4).

---

## 1. Core Problem Formulation & Failure Modes of Naive Pipelines

Why can neither a standalone diffusion model nor a standalone global lookup table solve general RAW photography automatically? Systematic failure analysis reveals five coupled bottlenecks:

1. **Generative Pixel Corruption:** Even mild image-to-image flow-matching rewrites micro-geometry. Eyelashes thicken, linen embroidery turns painterly, masonry cracks blur into averaged textures (`fig7`), and upscaling a `1024 px` oracle onto a `24–61 MP` canvas discards $80\text{--}95\%$ of optical sensor detail.
2. **Domain Collapse in Naive RAW Inputs:** Unedited 16-bit camera sensor arrays under dark or mixed light exhibit skewed luminance and tightly clustered neutral chromaticity. Passing compressed gray-brown inputs directly to either a neural oracle or a 3D LUT solver leaves nearly the entire $[0,100]\times[-70,75]\times[-70,80]$ CIE $L^*a^*b^*$ lattice unobserved, causing harsh contour posterization and monochrome washes.
3. **Global LUT Conflict on Mixed-Light Scenes:** In backlit scenes (`A7309392`, `A7309525`), sunlit lawn or overcast sky shares similar mid-tone luminance with brightly lit clothing while shaded faces fall $2\text{--}3\text{ stops}$ lower. A single global 1D tone curve or single 3D LUT cannot pull shaded skin hues warm and bright while simultaneously compressing bright foliage and white bridal lace (`fig3`).
4. **Post-LUT Noise Amplification:** Applying steep tonal lifting and 3D chromatic warping *before* denoising stretches Gaussian sensor variance nonlinearly along highlight/shadow transitions, turning fine high-ISO luminance grain into mottled chrominance blotches that no post-process denoiser can cleanly separate from fabric texture.
5. **Unconditional Skin Restraint Harming Well-Modeled Portraits:** Earlier iterations applied fixed skin-chroma damping (`0.78–1.02` curve restraint) unconditionally to mitigate orange/red cheek overshoot caused when the generative oracle painted artificial specular contrast onto flat real faces. When applied to already clean, well-modeled portraits (`A7S08235`), unconditional restraint washed lively skin tone back into muted gray (`fig6`).

![Conceptual Decomposition & Transfer Architecture](figures/fig1_pipeline_architecture.svg)

**Governing Invariant:** Let $\mathbf{X}_{\text{lin}} \in [0, 1]^{H \times W \times 3}$ denote the demosaiced 16-bit linear camera array. We construct two representations driven by an **identical deterministic preconditioning operator** $\mathcal{P}_{\phi}(\cdot)$:
- A clean full-resolution sensor anchor $\mathbf{X}_{\text{clean}} = \mathcal{D}_{\text{gate}}\!\big(\mathcal{P}_{\phi}(\mathbf{X}_{\text{lin}})\big) \in \mathbb{R}^{H \times W \times 3}$, and
- A bounded semantic proxy $\mathbf{B}_{1024} = \operatorname{Resize}_{1024}\!\big(\mathcal{P}_{\phi}(\mathbf{X}_{\text{lin}})\big)$ fed to the generative oracle $\mathbf{R}_{\text{gen}} = \mathcal{G}(\mathbf{B}_{1024}; p)$.

Notice that $\mathbf{R}_{\text{gen}}$ serves strictly to solve a piecewise regularized transfer operator $\mathcal{T}_{\theta}(\cdot; \mathbf{M}_{\text{fg}})$ applied solely to $\mathbf{X}_{\text{clean}}$. Thus every edge, hair strand, stone brick, and skin pore in the final exported image originates **100% from the physical camera sensor**.

---

## 2. Stage 1: Linear 16-Bit RAW Ingest, Culling & Sensor Geometry

### 2.1 Linear 16-Bit Decoding & Click-Only Camera Profiles
All incoming photographs are decoded strictly in scene-referred **16-bit linear space** (`raw_compat.py`) via a hybrid backend combining macOS `CoreImage` (`CIRAWFilter`, handling modern lossless compressed Sony ARW formats) and `rawpy`/LibRaw (`gamma=(1, 1)`, camera white balance, zero auto-brightening, 16-bit linear output). Keeping camera data linear prior to tone mapping prevents early display gamma or highlight clipping inside the decoder from throwing away recoverable bridal-dress and cloud texture (`fig4`: `A7309377` naive display RAW clips `10.762%` of highlights, all retained inside 16-bit linear highlights).

To maintain future camera compatibility without silent network telemetry, the standalone desktop interface supports strictly **user-clicked, Offline-respecting** profile fetching from upstream open camera databases (`cameras.xml`, `camconst.json`, DNGLab vendor indices) and schema-validated custom `.xml`, `.json`, or `.toml` overrides (`raw-overrides/custom/`).

### 2.2 Automated Sharpness, Blink & Burst Ranking
Before any aesthetic inference executes, frames are screened locally (`photo_core.py`, `faces_cpu.py`) using three complementary signals:
- **Subject-Weighted Sharpness:** Gradient-energy Tenengrad and Laplacian variance weighted toward faces detected by `YuNet` (`face_detection_yunet_2023mar.onnx`), ensuring sharp backgrounds never rescue an out-of-focus portrait.
- **Eye-Aspect-Ratio (EAR) Blink Scoring:** Landmark extraction via `MediaPipe` measures vertical-to-horizontal palpebral aperture on primary subjects to reject involuntary half-blinks.
- **Chronological Burst Clustering ($\Delta t \le 6\text{ s}$):** Captures from the same body/orientation shot within a 6-second burst window are ranked jointly, retaining only the highest composite open-eye sharpness candidate while preserving exact chronological EXIF order.

![Automated Burst Culling Validation](figures/fig8_culling_burst_pair.jpg)

Figure 8 validates this gate directly on our studio burst pair captured `3.44 s` apart (`A7S08235.ARW` vs. `A7S08238.ARW`, Sony `ILCE-7SM3`, ISO `1600`): both frames cluster into `group: 1` (`main_faces = 1`), where `A7S08235` scores `focus = 0.0884, blink = 0.2610` and `A7S08238` scores `focus = 0.0852, blink = 0.1856` and is promoted as `"Best rated in burst"`.

### 2.3 EXIF Roll/TiltHorizon Straightening
Subtle handheld roll canting ($\pm 0.5^\circ\text{--}4.0^\circ$) is eliminated deterministically (`auto_straighten.py`) from camera orientation roll/tilt telemetry encoded in Sony ARW metadata, followed by aspect-safe center crop-and-rotation so edge borders never expose black padding wedges.

---

## 3. Stage 2: Gamut-Spreading Linear Preconditioning

Feeding dark, flat, or strongly monochromatic linear RAW images straight into either a generative model or a 3D color lattice creates severe mathematical instability: when 90% of input pixels cluster tightly within a narrow sub-volume around $(L^* \approx 30, a^* \approx 2, b^* \approx 5)$, the resulting 3D LUT has almost zero spatial support across skin hues, foliage greens, and highlight neutrals. Small stochastic noise then tilts local LUT slopes wildly, causing color banding and washed monochrome frames.

To maximize usable perceptual leverage **both** for the semantic oracle $\mathcal{G}$ **and** for the subsequent CIE $L^*a^*b^*$ lattice regression, `fit_linear_precondition_params` and `apply_linear_precondition` transform the linear sensor image through four bounded steps:

1. **Filmic Exposure Push With Highlight Protection:** From linear luminance $Y_0 = 0.2126 R + 0.7152 G + 0.0722 B$, linear gain is anchored to the 50th and 98th percentiles:
   $$e_{\text{gain}} = \operatorname{clip}\!\left(\min\!\left(\frac{0.18}{P_{50}(Y_0)},\; \max\!\left(\frac{1.55}{P_{98}(Y_0)},\; 2.8\right)\right),\; 0.72,\; 15.0\right).$$
   Rather than hard multiplying `lin * e_gain` (which blows out sunlit lawns and wedding dresses), brightness above a linear shoulder `knee = 0.65` compresses softly through a monotonic rational shoulder while blending saturated highlights toward channelwise preservation (`w_desat = 0.60 * smoothstep((mx - 0.65)/0.70)`). This unlocks **up to $12.11\times$ shadow lifting (`DSC06724.ARW`) with zero linear clipping**.
2. **Monochromatic Cast-Gated White Balance Anchor:** Under clean diffuse illumination (`y_e > 0.025`, `max(rgb) < 0.78`), the diffuse illuminant is estimated from a 50/50 median of all valid pixels and the upper 65th luminance tier (`illum = 0.50 * med_rgb + 0.50 * hi_rgb`). Crucially, correction strength `wb_s` is gated both by median chromaticity cast and **chromatic angle concentration** (`mono_r0`, resultant vector length of Lab hue vectors):
   $$s_{\text{cast}} = \operatorname{clip}\!\left(\frac{\text{cast}_0 - 2.0}{6.0}, 0, 1\right), \quad s_{\text{mono}} = \operatorname{clip}\!\left(\frac{\text{mono}_{r0} - 0.45}{0.35}, 0, 1\right), \quad wb_s = \operatorname{clip}\!\left(s_{\text{cast}}(0.30 + 0.52\, s_{\text{mono}}), 0, 0.80\right).$$
   Truly multicolored daylight scenes (`mono_r0` low) retain their natural warm/cool diversity untouched, whereas oppressive single-cast scenes unwind just enough to re-populate the color wheel before oracle inference.
3. **Shadow Log-Lift Toward Midtone Anchor (`L* = 52`):** If median pre-conditioned lightness drops below $52.0$, a smooth mid-shadow bell curve `bump(L/100)` lifts faces and foliage cleanly without touching pure black (`L*=0`) or bright specular sky (`L*>80`).
4. **Controlled Midtone Chroma Dispersion:** Before calling $\mathcal{G}$, midtone median chroma ($10 < L^* < 76$, $C^* > 2.2$) is fanned cleanly toward a healthy working spread:
   $$\text{chroma\_boost} = \operatorname{clip}\!\left(\frac{18.5}{\max(C_{50}, 8.0)},\; 1.05,\; 1.55\right),$$
   attenuated cleanly toward zero near highlights (`L* > 72`) and deep blacks (`L* < 22`) so whites never tint and dark wool never picks up chroma noise. Quantitatively (Figure 9A), this expands $C_{95}$ chromatic dispersion across compressed RAWs from **$16.91 \to 26.80$** on `A7S08235`, **$20.61 \to 30.78$** on `A7309525`, **$17.84 \to 28.58$** on `IMG08424`, and **$28.46 \to 36.89$** on `DSC06724`.

![Anatomy of Stage-by-Stage Portrait Transfer A7S08235](figures/fig2_stage_walkthrough_portrait.jpg)

Look closely at Panels 1–3 of **Figure 2 (`A7S08235`)**: Panel 1 is the raw 16-bit sensor array; Panel 2 is naive gamma tone-mapping (flat, compressed gray background, $C_{95}=16.91$); Panel 3 shows how **Gamut-Spreading Preconditioning** widens dynamic separation and chroma range ($C_{95}=26.80$, $4.99\times$ linear push) *equally* for both the AI oracle and the full-resolution anchor before any aesthetic editing happens.

---

## 4. Stage 3: Fast Native-Resolution Sensor Noise Gate & Pre-LUT Denoising

### 4.1 Why Denoising Must Precede Nonlinear Curve & 3D LUT Distortion
Whenever an underexposed ISO `640`–`1600` photograph undergoes $+2.5\text{ to }+3.5\text{ EV}$ shadow recovery (`effective_iso` $= \text{ISO}_{\text{exif}} \times e_{\text{gain}} \approx 8{,}141\text{--}13{,}538$), two mathematical effects collide if denoising runs *after* color transfer:
1. A 3D Lab LUT bends adjacent shadow voxels nonlinearly by different vectors $\Delta\mathbf{L}(\mathbf{x})$; raw chromatic sensor speckles in the shadows get projected along contrasting directions, magnifying grain into blocky colored confetti.
2. Post-LUT denoising can no longer assume zero-mean, spatially stationary sensor noise, forcing heavy blurring that erodes hair strands and eyelid sharpness.

Running `SCUNet` (Swin-Conv-UNet) **strictly on the linear-preconditioned full-resolution base $\mathbf{X}_{\text{pre}}$ BEFORE fitting curves or LUTs** resolves both issues simultaneously. Because preconditioning is gentle and globally smooth, sensor statistics remain well behaved and denoised LUT samples yield silk-smooth shadow transitions. Denoising strength scales logarithmically with effective pushed ISO:
$$\alpha_{\text{denoise}} = \operatorname{clip}\!\left(0.55 + 0.07 \log_2 \frac{\max(\text{ISO}_{\text{eff}}, 1200)}{1000},\; 0.55,\; 0.90\right),$$
blended with a subtle high-frequency luminance residual retention ($\tau_{\text{keep}} = 0.22$) so natural pores and linen weave never take on a plastic painted look.

### 4.2 Why EXIF ISO Alone Is Wrong: The Fast Flat-Patch Immerkaer Gate (~0.1 s)
While effective pushed ISO identifies pushed noise in high-gain shadows, **basing denoising strictly on EXIF metadata creates unnecessary softening on clean, low-ISO captures** that still received an exposure boost on white highlights (`KEF07129` ISO 100, `A7309525` ISO 125, `A7309377` ISO 100) or brightly exposed low-noise sensor frames (`IMG08424` ISO 640 on dual-base-ISO Sony A7S III). Running a neural denoiser on a noise-free castle stone facade wastes transformation effort and risks slight micro-detail smoothing (`fig7`, bottom row).

To measure *actual sensor noise in the image pixels themselves*, `measure_sensor_noise` samples a compact $3 \times 3$ grid of native-resolution $192 \times 192$ crops across the preconditioned sensor array, isolates **genuinely flat textureless regions** via the 25th-percentile threshold of a blurred Sobel gradient magnitude (`gmag <= max(P25(gmag), 1.5)` over valid mid-tones $4 < L^* < 92$), and evaluates **Immerkaer's zero-mean 3×3 noise operator**:
$$K_{\text{Imm}} = \begin{bmatrix} 1 & -2 & 1 \\ -2 & 4 & -2 \\ 1 & -2 & 1 \end{bmatrix}, \qquad \sigma_{\text{MAD}} = 0.0888 \cdot \operatorname{median}\!\big(|I * K_{\text{Imm}}|_{\text{flat}}\big).$$
Both global flat-patch noise ($\sigma_{\text{flat}, L}, \sigma_{\text{flat}, C}$) and shadow flat-patch noise ($\sigma_{\text{shad}, L}, \sigma_{\text{shad}, C}$ for $L^* < 48$) normalize into one scalar gate metric:
$$\text{noiseIndex} = \max\!\left(\frac{\sigma_{\text{flat},L}}{0.30},\; \frac{\sigma_{\text{flat},C}}{0.60},\; \frac{\sigma_{\text{shad},L}}{0.45},\; \frac{\sigma_{\text{shad},C}}{0.90}\right).$$

Only when `noiseIndex >= 1.0` (or extreme hardware ISO $\ge 2500$) does SCUNet execute (`skipped_clean` otherwise).

![1:1 Native Resolution Noise Gate & Micro-Grain Verification](figures/fig7_denoise_gate_and_crops.jpg)

Look at **Figure 7** and **Figure 9D**:
- All four clean scenes score well below threshold: **`A7309377` (`0.611`)**, **`KEF07129` (`0.684`)**, **`IMG08424` (`0.703`)**, and **`A7309525` (`0.716`)** — every single one triggers **`skipped_clean`**, preserving razor-sharp 24 MP castle slate masonry (`fig7` row 3) with zero smoothing.
- Conversely, genuinely noisy scenes score nearly $3\times$ higher: **`A7S08235` (`1.977`)**, **`A7309392` (`2.046`)**, and **`DSC06724` (`2.283`)** — triggering full Pre-LUT SCUNet cleaning that eliminates chroma speckle completely compared to the upscaled AI oracle (`fig7` rows 1–2).

---

## 5. Stage 4: Generative Semantic Color Oracle (`1024 px`)

From the preconditioned proxy $\mathbf{B}_{1024}$ (aspect-exact, $\max(H, W) = 1024\text{ px}$), `local_gen.py` executes `FLUX.2-klein-4B` conditioned with photographic prompt invariants (`init_strength = 0.60`, `steps = 4`, `cfg_scale = 1.0`). Through systematic prompt ablation, three prompt rules proved essential for universal transferability:

1. **Zero Scene-Specific Vocabulary:** Naming arbitrary scene objects ("roof", "wall", "trees") biases generation into hallucinated structural replacements. Every prompt token describes strictly *photographic exposure, white balance, skin target, and contrast restraint*:
   > *"Natural, gentle photo editing of this exact photograph as captured by a professional camera, with neutral, even contrast and gentle, restrained, realistic colors. Keep the original ambient exposure faithful to the input. Expose faces naturally at around 70% luminance with even, lifelike skin tones. Preserve fine detail in both highlights and shadows with clean white balance. Keep the exact people, expressions, clothing, background, and composition unchanged."*
2. **Why Target `~70%` Facial Luminance Softly:** Without a soft skin exposure target, generative editing frequently leaves backlit faces broodingly dark or pushes bright studio portraits above `85%` clipping. Targeting natural `~70%` face luminance centers portraits inside the sweet spot of the human tone curve where cheekbones retain roundness.
3. **Why `1024 px` Semantic Resolution Outperforms `768 px` (Ablation B):** On `A7309392`, shrinking the oracle proxy from `1024 px` to `768 px` collapsed midtone shadow lift (`L50 = 46.72` vs. `53.79` at `1024 px`) because small shaded musician faces inside the pergola occupied too few pixels for the diffusion attention blocks to register facial features accurately, degrading downstream curve alignment (`output L50 = 46.72` vs. `52.66`). Maintaining `1024 px` ensures crisp, spatially grounded color targets even across wide multi-person scenes.

And once $\mathbf{R}_{\text{gen}}$ returns, it enters only the statistical fitting stages below — **never the final full-resolution pixel export**.

---

## 6. Stage 5: Spatial Matte Decomposition & Shared-Anchored Dual $65^3$ CIE $L^*a^*b^*$ LUTs

### 6.1 Foreground Matting & Zoomed Edge Refinement
Applying a single global LUT fails whenever subjects and environments stand under opposite exposure regimes (`fig3`: `A7309392` musicians inside shade against bright sunlit foliage; `A7309525` white bridal gown against overcast valley foliage). `rgb_matting.py` computes a continuous full-resolution subject alpha matte $\mathbf{M}_{\text{fg}} \in [0, 1]^{H \times W}$ by fusing subject/person instance segmentation with per-person zoomed ROI inference on detected human silhouettes, then refining boundaries against the sharp native base luminance via an edge-aware **3-channel Fast Guided Filter** (`radius = 16`, `eps = 0.0012`). Consequently, flowing hair and translucent bridal veils (`A7309525` Panel 4 in **Figure 3**) transition smoothly without bright cutout halos. If zero people exist in a frame (`KEF07129`, **Figure 5**), $\mathbf{M}_{\text{fg}} \equiv \mathbf{0}$ and the pipeline falls back gracefully to a single unified scene lattice.

![Dual-Zone Wedding Walkthrough and Single vs Dual LUT Ablation](figures/fig3_stage_walkthrough_wedding.jpg)

### 6.2 Decoupled Highlight-Guarded Monotonic 1D Curves
Prior to 3D color fitting, region-specific 13-quantile monotone curves (`L_GRID` `[0..100]`, smoothed at $\sigma = 7.0$ and slope-bounded $[0.34, 1.80]$) align coarse foreground and background exposure independently:
- **Foreground Priority Curve** (weighted on `fg_matte > 0.65`) aligns subject skin & clothing toward $\mathbf{R}_{\text{gen}}$.
- **Background Curve** (weighted on `fg_matte < 0.25`) gently matches environmental atmosphere **with two vital nonlinear protections**: (1) a **Highlight Fade Guard** clamping downward or upward jumps cleanly above $L^* > 72\text{--}74$ (`hi_fade`, `drop_fade`) so already bright overcast skies neither invert into flat gray clouds nor blow out; and (2) a **Shadow-Toe Guard** maintaining local curve slope $\ge 0.20$ below $L^* < 25$ so dark suits and slate stone never crush into hard black islands (seen earlier in raw shadow crashes when naive curves dropped slope near zero).
- Crucially, luminance modulation applies conservative chroma scaling $c_s = \operatorname{clip}((L_{\text{out}} + 4)/(L_{\text{in}} + 4))$ when darkening and gentle lift scaling $c_s = \operatorname{clip}((L_{\text{out}} + 10)/(L_{\text{in}} + 10)) \in [1.0, 1.45]$ when lifting, preventing deep shadow chroma explosion.

![Backlit, Veil & High-Push Stage Walkthroughs](figures/fig4_stage_walkthrough_sunlight.jpg)

![Zero-Person Landscape Transfer KEF07129](figures/fig5_landscape_zero_person.jpg)

### 6.3 Multi-Scale $65^3$ Residual Lattice With Entropic Sinkhorn OT Prior (`lut3d.py`)
Representing 3D chromatic edits on an empty discrete lattice risks discontinuous color jumps wherever unobserved colors lie between sampled clusters. We solve each $65^3$ residual lattice $\Delta \mathbf{L} \in \mathbb{R}^{65 \times 65 \times 65 \times 3}$ over CIE $L^*a^*b^*$ bounds $[0, 100] \times [-70, 75] \times [-70, 80]$ in four mathematically regularized stages:

1. **40-Cluster Entropic Sinkhorn Optimal Transport Prior:** Both toned source pixels and $\mathbf{R}_{\text{gen}}$ pixels are quantized via weighted K-Means++ into $K = 40$ palette centroids. A balanced **180-iteration entropic Sinkhorn OT plan** aligns source-to-target clusters under luminance-weighted CIE $L^*a^*b^*$ ground cost:
   $$c_{ij} = \left(\frac{L_i - L_j}{1.35}\right)^2 + (a_i - a_j)^2 + (b_i - b_j)^2, \qquad K_{ij} = \exp\!\left(-\frac{c_{ij}}{210.0}\right).$$
   Unobserved LUT grid vertices smoothly inherit this global optimal-transport displacement field rather than collapsing toward zero delta.
2. **Three-Scale Separable Gaussian Confidence Blend:** Empirical sample residuals splat onto the $65^3$ lattice and blur separably across **fine** ($\sigma_f = (1.5, 1.25, 1.25)$), **medium** ($\sigma_m = (2.6, 2.8, 2.8)$), and **coarse** ($\sigma_c = (4.2, 4.2, 4.2)$) kernels. Scales blend via adaptive density-confidence gates $w_s = S_s / (S_s + k_s)$ anchored to low occupied percentiles: densely sampled colors follow razor-accurate fine deltas, while rare saturated hues fall back seamlessly onto broad smooth coherence.
3. **Two-Pass IRLS Outlier Robustness:** After Pass 1 establishes a pilot lattice, per-pixel fit residuals reject edge misalignment and semantic hallucinations via Iteratively Reweighted Least Squares:
   $$w^{\text{IRLS}}_i = w_i \cdot \min\!\left(1.0,\; \frac{8.5}{\max(\|\Delta\mathbf{e}_{ab}\|_2 + 0.5|\Delta e_L|,\; 1.0)}\right).$$
4. **Bi-Lipschitz Column Monotonicity & Cast Safety Guards:**
   - Every vertical luminance column along $L^*$ enforces strict first-difference bounds $d_L \in [0.45\,\Delta_{\text{step}}, 1.65\,\Delta_{\text{step}}]$, making contour inversions and flat posterized bands (`step-jumping ceilings`) algebraically impossible.
   - Above $L^* > 78$ and $L^* > 93$, highlight guards taper residual strength smoothly to avoid LUT-driven white blowout.
   - Below $L^* < 38$, a **Warm-Skin Shadow Lock** prevents cool background shadow LUT vectors (`a*, b*` shifted toward slate blue) from turning shaded facial edges blue whenever source skin satisfies $a^* \ge 2.5, b^* \ge 1.5$.

### 6.4 Parallel Shared-Anchored Topology
Fitting Foreground and Background LUTs cleanly without visible halos along hair and veils requires solving **three coupled $65^3$ lattices**:
- **Shared Scene Lattice ($\mathbf{L}_{\text{sh}}$):** Trained 50/50 across both zones as a conservative semantic prior.
- **Foreground Lattice ($\mathbf{L}_{\text{fg}}$):** Trained with luminance weight $l_{\text{weight}} = 0.68$ and **$5.0\times$ pixel importance inside YuNet inner-face skin masks** so dark navy jackets or bright red flowers cannot outvote accurate facial skin color.
- **Background Lattice ($\mathbf{L}_{\text{bg}}$):** Trained with conservative $l_{\text{weight}} = 0.26$ (and $4.0\times$ weighting on any secondary faces standing in background crowds, e.g., `A7309377`), anchored back toward $\mathbf{L}_{\text{sh}}$.

Quantitatively (**Figure 9B**), switching from a single global $65^3$ LUT to this Dual Shared-Anchored topology slashes foreground color error by **`-41.0%` on `A7309392` (`7.31 → 4.31 ΔE`)** while cutting highlight clipping `6.2×` (`0.534% → 0.086%`), and by **`-71.8%` on `A7309525` (`6.70 → 1.89 ΔE`)**. Visually (**Figure 3**, Panels 5 vs. 6), the pergola musicians' skin and instruments match the golden-warm ambient tone without turning the sunlit background lawn yellow or clipping white bridal embroidery.

---

## 7. Stage 6: Luminance-Detail-Gap Skin Gate, Highlight Shoulder & Gated Micro-Grain

### 7.1 Why Fixed Skin Chroma Damping Breaks Well-Lit Portraits
When our generative oracle inspects a dimly or flatly lit face, it frequently invents dramatic cheekbone highlights and shadow contour depth that do not physically exist on the flat camera capture. When Stage 5 preserves the sensor's real low-contrast lighting, the face's entire surface shifts into the darker, richer chrominance regime learned from the oracle's shadowed regions—while missing the bright low-chroma specular highlights that kept the overall portrait visually balanced. Left unchecked, flat faces appear slightly over-orange (flat-lit warm indoor scenes, `A7309525` shaded bride profile).

However, clamping skin chroma unconditionally (`0.78–1.02`) inflicts real damage on portraits that **already possess healthy optical contrast and specular highlight modeling matching the oracle** (most visibly `A7S08235.ARW`, **Figure 2 & Figure 6**):
- In `v1.0.0`, unconditional restraint stripped `A7S08235`'s face down from AI ref $C_{\text{med}} = 25.7$ to **`20.6` (`face ΔE = 7.27`, pale grayish skin)** even though the raw capture already matched the AI reference's luminance span ($44.1$ vs. $45.4$ $L^*$) and micro-detail!

### 7.2 The Luminance-Detail-Gap Gate (`_face_skin_calm_weight`)
To resolve both regimes with one unified perceptual rule, Stage 6 computes an automatic restraint gate `calm_w ∈ [0.0, 1.0]` **independently for every detected inner face** (`A7S08235`, bridal pair, wedding guests) by measuring *contrast disparity* and *detail disparity* directly between the post-LUT face (`src`) and the oracle face (`dst`):

$$\text{span\_gap} = \operatorname{clip}\!\left(\frac{0.90 - \frac{\Delta L_{15\text{--}85}(\text{src})}{\Delta L_{15\text{--}85}(\text{dst})}}{0.28},\; 0,\; 1\right), \qquad \text{detail\_gap} = \operatorname{clip}\!\left(\frac{0.88 - \frac{\text{MAD}(|L_{\text{src}} - G_3*L_{\text{src}}|)}{\text{MAD}(|L_{\text{dst}} - G_3*L_{\text{dst}}|)}}{0.30},\; 0,\; 1\right).$$

Combined with a soft chroma-excess term (`chroma_ex`) activating only when real facial chroma visibly exceeds healthy portrait range (`C_med > 26.5`) at natural strength $s$:
$$\text{calm\_w} = s \cdot \operatorname{clip}\!\left(0.45\,\text{span\_gap} + 0.55\,\text{detail\_gap} + 0.35\,\text{chroma\_ex},\; 0,\; 1\right).$$

![Skin Detail-Gap Gate A/B Comparison Across Four Portraits](figures/fig6_skin_detail_gap_ab.jpg)

Look at **Figure 6** across four distinct portrait conditions:
- **`A7S08235` (Clean Studio Light):** Real sensor modeling already matches the oracle (`L_span = 44.3` vs `45.4`). The gate computes **`calm_w = 0.053`** (`face calm_w = 0.017`), keeping natural healthy skin chroma **$C_{\text{med}} = 24.6$** (vs. oracle $25.7$) and cutting face color error in half: **`7.27 → 3.56 ΔE`**!
- **`A7309377` (Direct Sunlight):** Crisp sunlit cheekbone modeling gives **`calm_w = 0.0`**, restoring sunlit groom skin fidelity ($C_{\text{med}} = 21.1 \to 25.5$ vs. oracle $27.6$).
- **`A7309525` & `IMG08424` (Flat Overcast/Shaded Profiles):** Because shaded profiles show lower optical detail depth against sky highlights, the gate engages smoothly (`calm_w = 0.647` / `0.589`), actually *improving* both facial fits (`9.88 → 7.75 ΔE` and `5.89 → 5.39 ΔE`) while holding flat high-contrast indoor tungsten faces (`calm_w = 0.699–0.800`) completely free of orange overshoot.

### 7.3 Pure-Luminance Highlight Shoulder & Noise-Gated Micro-Grain
Finally, a gentle highlight shoulder prevents any high-value LUT output pixel from saturating near $100\%$, dropping dataset mean $>98\%$ highlight clipping across all seven test scenes down to **`0.015%`** (compared to `4.152%` naive RAW and `1.115%` generative output — `A7309377` alone drops from `10.762%` down to **`0.013%`**). Only if Stage 3 (`noiseCheck >= 1.0`) actually invoked denoising does Stage 6 inject calibrated monochromatic micro-grain ($\sigma = 0.281\text{--}0.467$) to break any sterile denoiser smoothing on flat studio walls (`fig7` row 1); all four clean low-ISO RAWs stay strictly **`grainSigma = 0.000`**.

---

## 8. Algorithmic Parameter & Bound Justification

Every numerical threshold in **Nuthead AI for Pictures** serves a concrete algebraic or perceptual guard determined across iterative full-resolution tests:

| Parameter / Constant | Range / Value | Algorithmic Role | Prevented Failure Mode |
| :--- | :---: | :--- | :--- |
| Precond. Linear Gain $e_{\text{gain}}$ | $[0.72, 15.0]$ | Expands dark/backlit linear RAW toward 18% gray anchor | Underexposed flat blacks where neural & LUT models collapse |
| Mono-Cast WB Gate `wb_s` | $[0.0, 0.80]$ | Unwinds monochrome tint proportionally to `mono_r0` | Neutralizing genuine multi-color sunset or foliage variety |
| Midtone Chroma Spread `c50` | $[1.05, 1.55]$ | Expands `chroma_boost = 18.5/max(c50, 8.0)` | Clustered neutral midtones yielding unstable LUT gradients |
| Flat-Patch `noiseIndex` Gate | `>= 1.0` | Normalizes 3×3 Immerkaer MAD across p25 Sobel patches | Over-smoothing clean ISO 100–640 RAW detail (`KEF07129`) |
| Guided Filter `r`, `eps` | `r=16`, `eps=0.0012` | Edge-aware alpha refinement from native base luma | Halo fringes around dark hair, glasses, and bridal veils |
| Oracle Proxy Size & `init_str` | `1024 px`, `0.60` | Provides small-face contrast cues without relighting drift | Shadow collapse at `768 px` (`L50=46.7` vs `53.8`) |
| Sinkhorn OT Prior Clusters | `K = 40`, `iter = 180` | Fills unobserved $65^3$ LUT vertices globally | Hue discontinuities between sparsely populated gamut islands |
| Foreground Inner-Face Weight | `5.0×` (`4.0×` BG) | Upweights verified YuNet skin during $65^3$ fit | Dark suits or red/green foliage pulling skin hues |
| Bi-Lipschitz Column Slope | $[0.45, 1.65]\Delta_{\text{step}}$ | Bounds every $L^*$ LUT column derivative | Posterized white skies or abrupt tone-curve step cliffs |
| Detail-Gap Skin Gate `calm_w` | `s * [0.0, 1.0]` | Triggers editorial skin restraint on contrast/detail disparity | Pale washed faces on crisp portraits (`A7S08235` `dE: 7.27→3.56`) |

---

## 9. Experimental Evaluation (Personal Sony RAW Benchmark)

To ensure clean open-source reproducibility and strict privacy hygiene, **all benchmarks use exclusively eight personal Sony ARW RAW photographs** provided by the author (`ILCE-7SM3`, `ILCE-7M3`, `ILCE-6500`), stripping all embedded EXIF bytes from figures.

| Sample ID | Scene & Camera | EXIF ISO ($e_{\text{gain}}$) | Noise Gate (`nIdx` / Mode) | `calm_w` | Face $\Delta E$ (`v1.0 → v1.1`) | All $\Delta E_{76}$ | FG $\Delta E_{76}$ | $>98\%$ Clip (Naive $\to$ Gen $\to$ **Ours**) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A7S08235` | Studio Portrait (`7SM3`) | 1600 (`4.99×`) | `1.977` / `coreml` ($\sigma=0.467$) | **0.053** | 7.27 $\to$ **3.56** | **2.54** | **2.58** | 0.203% $\to$ 0.175% $\to$ **0.000%** |
| `DSC06724` | Backlit Embrace (`6500`) | 640 (`12.11×`) | `2.283` / `coreml` ($\sigma=0.281$) | **0.000** | 3.50 $\to$ **2.36** | **3.59** | **2.92** | 4.273% $\to$ 0.000% $\to$ **0.000%** |
| `KEF07129` | Castle Landscape (`7M3`) | 100 (`2.29×`) | `0.684` / **`skipped_clean`** ($\sigma=0$) | — | — | **2.21** | — | 0.000% $\to$ 0.000% $\to$ **0.001%** |
| `A7309525` | Bridal Portrait (`7M3`) | 125 (`7.32×`) | `0.716` / **`skipped_clean`** ($\sigma=0$) | **0.647** | 9.88 $\to$ **7.75** | **2.97** | **1.89** | 7.077% $\to$ 0.018% $\to$ **0.002%** |
| `A7309392` | Gazebo Musicians (`7M3`) | 1000 (`9.48×`) | `2.046` / `coreml` ($\sigma=0.415$) | **0.000** | 5.97 $\to$ **3.68** | **5.49** | **4.31** | 6.738% $\to$ 5.419% $\to$ **0.086%** |
| `A7309377` | Sunlit Cake Cut (`7M3`) | 100 (`8.33×`) | `0.611` / **`skipped_clean`** ($\sigma=0$) | **0.000** | 4.82 $\to$ 5.22 | **2.89** | **3.11** | 10.762% $\to$ 2.180% $\to$ **0.013%** |
| `IMG08424` | Tight Bridal Veil (`7SM3`) | 640 (`7.57×`) | `0.703` / **`skipped_clean`** ($\sigma=0$) | **0.589** | 5.89 $\to$ **5.39** | **2.68** | **3.23** | 0.012% $\to$ 0.011% $\to$ **0.002%** |
| **Mean ($n=7$)** | — | — (`7.44×`) | **4 Skipped / 3 Denoised** | — | **6.22 $\to$ 4.66** | **3.20** | **3.01** | **4.152% $\to$ 1.115% $\to$ 0.015%** |

*Additional Validation:* Chronological burst pair **`A7S08235`** vs. **`A7S08238`** verified multi-criteria burst ranking (`fig8`); separate stress checks on flat-lit tungsten group frames confirm the detail-gap gate consistently activates (`median calm_w = 0.70–0.80`) whenever generative modeling exaggerates cheek contrast relative to optical fill.

![Quantitative Algorithmic Validation Charts](figures/fig9_algorithmic_metrics.svg)

---

## 10. Honest Limitations & Outlook: Log Video Color Grading

### 10.1 Current Limitations
1. **No Non-Local Relighting:** Because all edges and lighting gradients come strictly from $\mathbf{X}_{\text{clean}}$, if a generative oracle invents a directional rim light across only one side of a wall, the regional 3D LUT learns only smooth color/tone alignment and will never paint synthetic beams onto the RAW file.
2. **Narrow-Band RGB LED Stage Washes:** Extreme monochromatic narrow-band club/stage LED illumination maps nearly identical chromatic coordinates across distant subjects to distinct semantic objects, which remains fundamentally ambiguous for purely coordinate-based 3D LUTs without finer object-part masks.
3. **Hardware Envelope:** Running local generative oracle weights requires ~6.5 GB storage and Apple Silicon $\ge 16\text{ GB}$ unified memory; lower-memory systems automatically fall back to local culling and chronological archival organization.

### 10.2 Generalization to Temporally Coherent Log Video Grading
Every mathematical block of this architecture extends naturally from single still RAWs to **10-bit/12-bit Log-encoded cinema and mirrorless footage** (**Sony S-Log3 / S-Gamut3.Cine**, **Apple Log**, **ARRI LogC3/C4**):

1. **Exact Inverse Log Linearization:** Instead of CFA RAW demosaicing, inverse manufacturer log OETFs and primary matrices convert ProRes or XAVC Log clips directly into the identical scene-referred linear working space expected by `fit_linear_precondition_params`.
2. **Sparse Keyframe Oracle (Shot-Level Semantics):** Running diffusion on 24–60 fps frames individually would shimmer temporally and cost minutes per second of video. Because scene lighting changes mostly at editorial cuts, **only 1–3 keyframes per shot** require a semantic oracle pass.
3. **Algebraic Dual `.cube` Export for Real-Time NLE Grading:** Solving the resulting Shared, Foreground, and Background $65^3$ (or compact $33^3$) CIE $L^*a^*b^*$ lattices converts algebraically to industry-standard **`.cube` 3D LUTs**, deliverable directly inside Final Cut Pro or DaVinci Resolve timelines alongside propagated foreground masks and cross-cut **40-cluster Sinkhorn OT palette locks** so multi-camera skin tones stay locked across every angle cut.

---

## 11. Open-Source License & Mandatory Prominent Attribution

All original source code, algorithmic implementations, mathematical workflows, and documentation authored in `bockmar06/nuthead-ai-for-pictures` are released by **Mario Bock** under the **Mario Bock Permissive Commercial & Prominent UI Attribution License (v1.0)** (`LICENSE`), permitting **commercial applications, plugins, pipelines, and services** provided derivative products preserve copyright notices and display a clear, unobscured attribution notice directly inside the **Initiation Interface** where users enable, configure, or trigger the algorithm:

> `Powered by Mario Bock's Nuthead AI RAW Neural-Reference Transfer Algorithms (https://github.com/bockmar06/nuthead-ai-for-pictures)`

The standalone open-source macOS application strips all standalone audio/video tools (`ffmpeg`, `ffprobe`, `parakeet`, `node`), inventories transitive PyPI OpenCV libraries transparently in `THIRD_PARTY_NOTICES.md` (with source build option `-DWITH_FFMPEG=OFF`), and downloads generative model weights strictly on demand without bundling upstream model archives inside the release DMG.

---

## References
1. Black Forest Labs (2026). *FLUX.2-klein-4B Flow-Matched Image Editing Weights (Apache-2.0)*.
2. Lee, J. (2025). *stable-diffusion.cpp (MIT)*.
3. Zhang, K., et al. (2023). *Practical Blind Denoising via Swin-Conv-UNet (SCUNet, Apache-2.0)*. Machine Intelligence Research.
4. Immerkaer, J. (1996). *Fast Noise Variance Estimation*. Computer Vision and Image Understanding.
5. He, K., Sun, J., & Tang, X. (2013). *Guided Image Filtering*. IEEE TPAMI.
6. Cuturi, M. (2013). *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*. NeurIPS.
7. Apple Inc. (2025). *Vision Framework, CoreImage CIRAWFilter, & CoreML*.
8. Lugaresi, C., et al. (2019). *MediaPipe Face Landmarker & YuNet OpenCV Zoo*.
9. Coffin, D., & LibRaw LLC (2025). *LibRaw & Darktable RawSpeed Camera Database*.
