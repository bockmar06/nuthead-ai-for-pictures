# Nuthead AI for Pictures

**Full-Resolution RAW Culling & Piecewise Neural-Reference Color Transfer**

*Authored by **Mario Bock**, Independent Researcher* · [Whitepaper (PDF)](paper/Nuthead_AI_RAW_Neural_Reference_Transfer.pdf) · [Full Nuthead AI Video + Photo Suite](https://bewegtbild-bock.de/nuthead-ai) · **Apache-2.0 + Prominent UI Credit (`with algorithm by Mario Bock`)**

![Nuthead AI for Pictures — Original RAW, AI Color Guide, and Graded Full-Res RAW](paper/figures/fig1_hero_overview.jpg)

---

## The Core Idea: Semantic Color Oracle + Untouched 16-Bit Sensor Pixels

Automated full-resolution RAW editing breaks whenever pure generative AI or pure global LUTs work alone:
- **Direct AI editing** judges difficult light remarkably well (lifting backlit couples, balancing night/stage light, unwinding heavy neon casts), yet caps export resolution near `1024 px`, alters micro-geometry, and clips bright whites.
- **Global LUTs** preserve megapixel sharpness completely, yet cannot brighten shaded faces behind sunlit clouds or separate colors when monochromatic lighting clusters every pixel into one tight corner of the color wheel.

**Nuthead AI for Pictures enforces one strict invariant: zero AI-generated pixels ever leave the measurement stage.** Instead, a bounded `1024 px` generative image acts purely as an aesthetic color and exposure guide, while 100% of spatial detail stays anchored on your original 16-bit camera RAW:

![End-to-End Pipeline Order](paper/figures/fig2_pipeline_concept.svg)

### More Challenging Lighting Scenarios (`Original RAW` → `AI Guide` → `Graded Full-Res RAW`)

![Additional Lighting Examples Including Magenta Stage Light Recovery](paper/figures/fig3_more_lighting_examples.jpg)

---

## Step-by-Step How It Works

### 1. Why RAW Must Be Prepared Before the AI Sees It (`fig4`)
If you pass an underexposed, strongly cast-tinted RAW straight into a generative model—or generate from scratch—you either get washed-out shadows or a generic synthetic "AI look." Instead:
- **Culling & Horizon Alignment:** Drops blurry/motion-blurred frames (via noise-cleaned multiscale edge steepness), closes-eye blinks, and burst duplicates automatically (checkboxes only, zero manual threshold sliders), then levels roll/tilt from camera metadata.
- **Shared Linear Preconditioning:** Unwinds heavy monochromatic casts (like the pink stage wash in Row 1 below), spreads midtone hues around the color wheel, and automatically detects dark scenes (`dark_mood`, when `>55%` of linear luminance falls below `0.015`) so night skies and dark shadows stay deep instead of lifting into flat gray.
- **Why `1024 px` Resolution Matters:** Lower oracle sizes blur facial features and tempt diffusion/flow models to push heavy global contrast. At `1024 px`, eyes, skin, and fine edges remain crisp—producing calmer, neutral contrast and accurate color targets guided by a structured photographic hint rather than an imagined scene.

![RAW Preparation for the AI Color Guide](paper/figures/fig4_raw_preparation_for_ai.jpg)

### 2. How Colors & Brightness Transfer Step-by-Step Onto Your RAW (`fig5`)
Once the `1024 px` AI Color Guide exists, the pipeline returns directly to your **untouched full-resolution 16-bit sensor array** (running fast flat-patch Immerkaer denoising *before* LUT curves only when genuine sensor noise is detected, while saving the authentic monochrome RAW luminance-detail differential):

![Step-by-Step Transfer From Preconditioned RAW and Matte Split to Final Grade](paper/figures/fig5_ai_to_raw_walkthrough.jpg)

1. **Global Alignment + Soft Foreground/Background Split:** Vision segmentation refined with a pure-OpenCV 3-channel RGB Fast Guided Filter separates subjects from the environment so each receives its own smooth 1D lightness curve.
2. **Linked Dual $65^3$ CIE $L^*a^*b^*$ 3D LUTs:** Paired foreground and background 3D lattices—both regularized tightly toward a 40-cluster entropic Sinkhorn Shared Scene prior so foreground and background never diverge wildly or create halos—unwrap severe stage casts (`A7403803`) back into balanced skin tones and crisp whites.

### 3. Perceptual Safety Checks & 100% Real Original RAW Grain (`fig6`)
- **Decoupled Curve & Chromatic Verification:** Top row confirms clean separation between backlit lift, `dark_mood` shadow-toe lock (`L* -> 0`), and `(a*, b*)` color-wheel centering on `A7403803`.
- **Worst-Case Adaptive Skin Safety Check:** Compares post-LUT facial dynamics against the original RAW. Crisp, contrast-rich studio portraits (`A7S08235`, `calm_w = 0.020`) keep lively full color (`dE = 2.63`), whereas flat, overly orange indoor shots scale smooth restraint (`0.32–0.69`), followed by a pure-$L^*$ `tanh` highlight shoulder (`L* > 89`).
- **Pre-LUT Noise Gate + Real RAW Differential Grain:** Clean ISO 100–640 captures skip denoising completely (`skipped_clean`, zero texture loss). Heavy high-ISO shots (`ISO 12,800`, `DSC02982`) are denoised pre-LUT so chroma speckles never bend nonlinearly, then blend back a subtle fraction of the **original RAW's own monochrome luminance residual (`orig_y - cln_y`)**—zero synthetic PRNG grain anywhere.

![Curves, Color Spread, Skin Safety Check, Highlights and Pre-LUT Noise Gate](paper/figures/fig6_curves_skin_and_denoise.jpg)

### 4. Supporting Automated Culling & Idle-Aware Execution (Summary)
Before grading runs, automated **two-stage culling** first filters obvious blur/shaken shots (`edge_steepness` ratio of `grad(0.5)/grad(2.8)`), closed eyes (Eye Aspect Ratio + look-down-safe blendshapes), and bursts via grayscale ORB + RANSAC alignment with open-eye preference. Any noisy or borderline winner (`ISO >= 2500` or borderline focus) then undergoes a fast **post-denoise 1:1 sharpness verification** (`verify_sharpness_post_denoise`: 1-tile CoreML `SCUNet` on the native face or focal-plane patch in ~3 s) before invoking `FLUX.2`, automatically promoting sharp burst alternatives if a frame was only artificially sharpened by sensor noise. During batch execution, an **idle-aware 2-stage pipeline** overlaps `FLUX.2` oracle generation on the GPU with full-resolution RAW grading on CPU/ANE only when desktop input has been idle (`>= 60 s`, `>= 22 GB` RAM), falling back seamlessly to quiet sequential execution during active user work.

---

## Verified 13-Scene Sony RAW Benchmark (`v1.2.2` Engine)

Across 13 full-resolution Sony ARW scenes (`ILCE-7M4`, `ILCE-7SM3`, `ILCE-7M3`, `ILCE-6500`; `ISO 100–12,800`, 12–33 MP):

| Metric | Measured Result (`v1.2.2` Engine) |
|---|---|
| Synthesized geometry / fake grain | **0.0%** (100% native 16-bit pixels + genuine RAW luma residual) |
| Color fidelity vs. AI oracle ($n = 13$) | **Mean Foreground $\Delta E_{76} = 3.98$** · **Overall $\Delta E_{76} = 4.05$** |
| Highlight clipping ($L^* > 98\%$) | **0.008%** (**271× less** than naive RAW `2.172%`; **93× less** than AI guide `0.744%`) |
| Clean-RAW Noise Gate separation | **4 / 13 Clean Skipped (`0.611–0.716`)** vs. **9 / 13 Pre-LUT Denoised (`1.936–9.829`)** |
| Unified Blur & Burst-Blink Verification | **34 / 34 (100%)** on blur/sharp matrix + live burst blink-sibiling deduplication |

Read the complete intuitive walkthrough (**Part I**) and exact mathematical equations (**Part II**) in the **[Technical Whitepaper (PDF)](paper/Nuthead_AI_RAW_Neural_Reference_Transfer.pdf)** (also [`paper/whitepaper.md`](paper/whitepaper.md) and [`paper/whitepaper.tex`](paper/whitepaper.tex)).

---

## Next Step & Outlook: 1:1 Transfer to Video Footage (Log & RAW)

This entire architecture was engineered from day one so that **stills and video share the exact same mathematical core**. Modern automatic segmentation tools already generate clean, temporally stable foreground/background mattes for video, and every downstream component—mode-adaptive preconditioning, noise-gated denoising, linked dual $65^3$ CIE $L^*a^*b^*$ LUTs, continuous skin calibration, and pure-$L^*$ highlight protection—is ready today and transfers **1:1 to video footage** (Sony S-Log3, Apple Log, ARRI LogC3/C4, or CinemaDNG/RAW). Evaluating the semantic AI oracle on just 1–3 keyframes per editorial cut yields standard `.cube` LUTs + smooth curves with zero temporal shimmer.

**The standalone Proof of Concept will follow shortly, with the full production implementation releasing directly inside [Nuthead AI](https://bewegtbild-bock.de/nuthead-ai).**

---

## Standalone macOS App, CLI & License

Prebuilt signed & Apple-notarized installer available in **[GitHub Releases](https://github.com/bockmar06/nuthead-ai-for-pictures/releases)** (model weights `FLUX.2-klein-4B Q4_0 + Qwen3-4B + FLUX.2-VAE`, Apache-2.0, downloaded cleanly inside Step 3 or pointed locally).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r algorithms/requirements.txt

# Cull + develop RAW folder using local FLUX.2-klein-4B weights
python3 algorithms/cli.py --in ./RAW_Folder --out ./Export --model-dir ~/Library/Application\ Support/Nuthead\ AI\ for\ Pictures/models/flux2-klein-4b

# Fast culling & chronological archival copy only
python3 algorithms/cli.py --in ./RAW_Folder --out ./Export --cull-only
```

### License & Mandatory Prominent UI Credit
Authored by **Mario Bock** under the **Apache License, Version 2.0 + Prominent UI Attribution Notice** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Commercial use, modification, and redistribution are explicitly permitted; any graphical or interactive product using these algorithms MUST clearly display directly inside the UI trigger area:

> `with algorithm by Mario Bock`
