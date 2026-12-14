# Nuthead AI for Pictures

**Full-Resolution RAW Culling & Piecewise Neural-Reference Color Transfer**

*Authored by **Mario Bock**, Independent Researcher* · [Whitepaper (PDF)](paper/Nuthead_AI_RAW_Neural_Reference_Transfer.pdf) · [Full Nuthead AI Video + Photo Suite](https://bewegtbild-bock.de/nuthead-ai)

![Nuthead AI for Pictures — Original RAW, AI Color Guide, and Graded Full-Res RAW](paper/figures/fig1_hero_overview.jpg)

---

## The Core Idea in 30 Seconds

Image-editing AI models have become remarkably good at judging difficult lighting—fixing backlit silhouettes, recovering shadow balance, and unwinding harsh color casts. **Yet directly saving an AI-edited image ruins photography:** output resolution shrinks to $\sim 1024\text{ px}$, fine textures turn plastic, faces drift subtly, and bright whites clip.

**Nuthead AI for Pictures never exports a single AI-generated pixel.**

Instead, it lets the generative model act strictly as a temporary **aesthetic color & lighting guide** at `1024 px`, then mathematically transfers *only its light, contrast, and color relationships* onto your original full-resolution (12–61 MP) 16-bit camera RAW:

![End-to-End Two-Track Architecture](paper/figures/fig2_pipeline_concept.svg)

---

## How Colors & Brightness Move From AI Guide to Full-Res RAW

Rather than pushing an entire photograph through one rigid filter, the transfer splits the problem into simple, interpretable steps:

1. **Separate Foreground People from Background Light (`fig3`):**
   Applying one global curve to a backlit photo fails—brightening shaded faces blows out the sky behind them. A Vision + Fast Guided Filter matte separates subject from environment so each gets its own smooth 1D lightness curve. When a scene is genuinely nocturnal or dark-stage (`> 55%` dark luminance), a dedicated `dark_mood` curve anchors the background near black ($L^* \to 0$) instead of lifting night skies into haze.

![Where Brightness Curves Act: Foreground vs. Background Decomposition](paper/figures/fig3_spatial_split_and_curves.jpg)

2. **Spread Clustered Hues & Fit Dual $65^3$ CIE $L^*a^*b^*$ 3D LUTs (`fig4`):**
   Underexposed or heavily tinted RAWs (e.g., magenta stage lights) cluster tightly into one small corner of the color wheel, starving any 3D LUT of distinct samples. A simple lightweight preconditioning step unwinds heavy monochromatic casts and fans midtones out *symmetrically* for both the AI preview and the full-res sensor anchor. Paired foreground and background $65^3$ 3D LUTs—both regularized toward a Shared Scene prior with a 40-cluster entropic Sinkhorn Optimal Transport map—then transfer color smoothly without matte edge halos or loss of optical lens sharpness.

![How Colors Transfer: Gamut Spreading and Dual 65^3 CIE Lab 3D LUTs](paper/figures/fig4_color_transfer_and_3dlut.jpg)

3. **Keep Skin Natural & Protect Highlights (`fig5`):**
   An unconditional skin desaturation clamp ruins crisp, already well-lit portraits. A continuous multi-factor skin gate scales restraint from near `0.00` on high-contrast daylight/studio portraits (`A7S08235`) up toward `0.65–0.95` only when lighting is flat and pushed too orange, finished by a pure-luminance highlight shoulder ($L^* > 89$).

![Adaptive Perceptual Guards: Continuous Skin Gate and Highlight Recovery](paper/figures/fig5_skin_calibration_and_highlights.jpg)

4. **Supporting Steps (Denoise Only When Needed + Automated Culling):**
   - **Pre-LUT Sensor Noise Gate (`fig6`):** A fast (~0.1 s) flat-patch Immerkaer noise index skips denoising completely on clean ISO 100–640 RAWs (`skipped_clean`), while denoising pushed high-ISO captures *before* steep tone curves amplify sensor speckles.
   - **Automated Sharpness, Blink & Burst Culling (`fig7`):** Combines eye-weighted portrait focus (`0.35 * eye + 0.65 * face`) on a unified `<= 3600 px` scale, automatic half-res RAW fallback when camera companion JPEGs are too dark, and look-down-safe multi-cue blink filtering before EXIF-chronological batch grading.

| Supporting Denoise Gate (`fig6`) | Culling & Multi-Scene Benchmark (`fig7`) |
|---|---|
| ![Supporting Noise Gate](paper/figures/fig6_pre_lut_denoise_gate.jpg) | ![Automated Culling and Benchmark](paper/figures/fig7_culling_and_benchmark.jpg) |

---

### Verified 10-Scene Personal Sony RAW Benchmark (`v1.2.0` / `8.2.7` Engine)

Across 10 full-resolution personal Sony ARW scenes (`ILCE-7M4`, `ILCE-7SM3`, `ILCE-7M3`, `ILCE-6500`; `ISO 100–12,800`, 12–33 MP):

| Metric | Result (`v1.2.0` Engine) |
|---|---|
| Hallucinated geometry | **0.0%** (100% native 16-bit sensor detail) |
| Color fidelity to AI oracle ($n = 10$) | **Mean Overall $\Delta E_{76} = 3.90$** (**Foreground $\Delta E_{76} = 3.59$**) |
| Highlight clipping ($L^* > 98\%$) | **0.010%** (**$282\times$ less** than naive RAW `2.824%`; **$90\times$ less** than AI guide `0.902%`) |
| Clean-RAW Noise Gate separation | **4 / 10 Clean Skipped (`0.611–0.716`)** vs. **6 / 10 Pre-LUT Denoised (`1.936–8.446`)** |
| Unified Culling Matrix ($n = 22$ test shots) | **22 / 22 (100%)** separation across blurry, blink, sharp portrait & detail frames |

For the complete step-by-step intuitive walkthrough (**Part I**) and exact mathematical formulation (**Part II**, including generalization to **Log Video Color Grading**), see the **[Technical Whitepaper (PDF)](paper/Nuthead_AI_RAW_Neural_Reference_Transfer.pdf)** (also in [`paper/whitepaper.md`](paper/whitepaper.md) and [`paper/whitepaper.tex`](paper/whitepaper.tex)).

---

## Standalone macOS App & CLI

Prebuilt signed & Apple-notarized installer available in **[GitHub Releases](https://github.com/bockmar06/nuthead-ai-for-pictures/releases)**:
- Supports **English & German**, **System Light / Dark Mode**, strict **Offline Mode** switch, chronological EXIF renaming, optional 16-bit TIFF export, and drag-and-drop folders/RAWs.
- **Model weights downloaded separately on demand:** To keep the open-source installer lightweight and respect upstream weights cleanly, generative weights (**FLUX.2-klein-4B Q4\_0 + Qwen3-4B + FLUX.2-VAE**, Apache-2.0, ~5.1 GB) are not bundled inside the DMG and are downloaded directly inside Step 3 (or pointed to an existing local weights folder).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r algorithms/requirements.txt

# Cull + develop RAW folder using local FLUX.2-klein-4B weights
python3 algorithms/cli.py --in ./RAW_Folder --out ./Export --model-dir ~/Library/Application\ Support/Nuthead\ AI\ for\ Pictures/models/flux2-klein-4b

# Fast culling & chronological archival copy only (no generative weights needed)
python3 algorithms/cli.py --in ./RAW_Folder --out ./Export --cull-only
```

---

## License & Mandatory Prominent Attribution

All original source code, algorithms, and documentation authored by **Mario Bock** are licensed under the **Mario Bock Permissive Commercial & Prominent UI Attribution License (v1.0)** ([`LICENSE`](LICENSE)).

- **Commercial use, derivative apps, plugins, and services are explicitly permitted.**
- Any derivative product with a graphical or interactive UI **MUST display a clear, legible, unobscured notice directly inside the Initiation Interface** where users enable, configure, or start the algorithm:

  > `Powered by Mario Bock's Nuthead AI RAW Neural-Reference Transfer Algorithms (https://github.com/bockmar06/nuthead-ai-for-pictures)`

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/) for upstream library licenses.

---

## Looking for Video, Multicam Sync & Final Cut Pro Automation?

Explore the full **[Nuthead AI](https://bewegtbild-bock.de/nuthead-ai)** desktop suite for automated Final Cut Pro / DaVinci Resolve / Premiere workflows, local Parakeet transcription, talking-head A-Roll tightening, multicam B-Roll syncing, hardware video shrinking, and integrated photo processing.
