# Nuthead AI for Pictures

<p align="center">
  <strong>Local RAW Culling &amp; Automatic Neutral Color Correction for Apple Silicon macOS.</strong><br>
  Zero cloud uploads. Zero subscriptions. Real 16-bit detail preserved. Powered by <a href="https://github.com/bockmar06/autolut">AutoLUT v4</a>.
</p>

<p align="center">
  <a href="https://github.com/bockmar06/nuthead-ai-for-pictures/releases/tag/v1.3.0"><img alt="Download v1.3.0" src="https://img.shields.io/badge/Download-v1.3.0%20DMG-2563eb?logo=apple&logoColor=white"></a>
  <a href="https://bewegtbild-bock.de/nuthead-ai-pictures/"><img alt="Website" src="https://img.shields.io/badge/Website-DE%20%7C%20EN-0ea5e9"></a>
  <a href="https://github.com/bockmar06/autolut"><img alt="AutoLUT v4" src="https://img.shields.io/badge/Model-AutoLUT%20v4-0f172a"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache--2.0%20%2B%20Attribution-16a34a"></a>
</p>

<p align="center">
  <a href="https://github.com/bockmar06/nuthead-ai-for-pictures/releases/tag/v1.3.0">Download macOS DMG (v1.3.0)</a> ·
  <a href="https://bewegtbild-bock.de/nuthead-ai-pictures/">Product Page</a> ·
  <a href="docs/ARCHITECTURE.md">Technical Architecture</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="https://github.com/bockmar06/autolut">AutoLUT v4 Model</a>
</p>

---

> **Standalone Open-Source Photo App from the Nuthead Ecosystem:**
> - **This app (`Nuthead AI for Pictures`)** is the dedicated, open-source macOS desktop application for culling and automatic **Color Correction** (neutral, balanced colors — creative film looks stay a separate optional step).
> - **[AutoLUT v4 (`bockmar06/autolut`)](https://github.com/bockmar06/autolut)** is the standalone ML Color Correction model used as the final color layer — available with weights, whitepaper, and Mac CLI.
> - **[Nuthead AI (`bockmar06/nuthead-ai`)](https://github.com/bockmar06/nuthead-ai)** ([Website](https://bewegtbild-bock.de/nuthead-ai/)) includes the exact same Photo Color Correction engine plus A-roll rough cuts, B-roll sync, a Final Cut Pro Color Correction Beta, and a local 61-tool MCP server.

---

## Before & After: Neutral Color Correction on Real RAWs

Every example below was processed **100% locally** from unedited camera `.ARW` files on Apple Silicon:

![Nuthead AI for Pictures Naive RAW vs Final Neutral Color Correction](assets/fig_pictures_hero.jpg)

---

## How the Workflow Works (Plain-Language)

Nuthead AI for Pictures automates the repetitive technical preparation of large photo shoots so you start every edit with clean, neutral, balanced files — without losing real lens sharpness or sensor texture:

1. **Smart 2-Stage Culling:** Automatically filters out blurred or shaken shots, closed eyes (while sparing natural downward glances), and near-duplicate bursts — keeping the sharpest open-eye winner.
2. **Horizon Leveling & RAW Basis Preparation:** Decodes RAW files in full `16-bit` with **LibRaw**, straightens tilted horizons gently, and builds a clean, exposure- and white-balance-prepared basis without crushing shadows or clipping highlights.
3. **Soft Foreground & Background Layers:** Uses **Apple Vision** with color-tightened edges to separate people or main subjects from the background softly — so a backlit person and a bright sky each get natural exposure and balanced color without hard halos.
4. **Sensor-Aware Pre-LUT Denoising:** Predicts how much noise the camera sensor leaves *in the finished picture*. Clean low-ISO RAWs skip denoising completely. Noisy high-ISO shots are cleaned **before** color correction so rainbow color noise never explodes.
5. **Final Neutral Color Correction ([AutoLUT v4](https://github.com/bockmar06/autolut)):** Applies harmonized `65³` 3D LUTs predicted from a `1000 px` preview directly to the untouched full-resolution `16-bit` image, outputting neutral, balanced colors ready for delivery or an optional creative look afterwards.
6. **Original Luminance Detail Recovery (Denoised Shots Only):** Blends back a controlled share of the **original RAW's monochrome luminance residual** (no synthetic or invented grain) to recover fine detail softened during denoising and preserve realistic sensor texture.

![Nuthead AI for Pictures Local RAW Workflow Pipeline](assets/fig_pictures_pipeline.svg)

---

## Technical Highlights

### Soft Foreground / Background Layer Blending

Applying a single global LUT to a harsh backlit scene often leaves either the subject too dark or the sky blown out. Nuthead AI for Pictures computes two harmonized `65³` AutoLUT v4 cubes from the **exact same prepared basis**:

- **Foreground pass (`LUT_fg`):** Subject `100%`, background context `20%` (`BG_IN_FG = 0.20`)
- **Background pass (`LUT_bg`):** Background `100%`, subject context `45%` (`FG_IN_BG = 0.45`)
- **Final blend:** `out = m * LUT_fg + (1 - m) * LUT_bg` across the color-tightened Vision matte `m`.

![Layer Separation and Soft Matte Blending](assets/fig_pictures_layers.jpg)

### Sensor-Aware Pre-LUT Denoising & Original Detail Recovery

Why does denoising order matter? Applying strong color correction to an un-denoised high-ISO RAW amplifies raw color noise into distracting magenta/green speckles. Denoising *all* images, on the other hand, wastes time and can make low-ISO photos look plastic.

Nuthead AI for Pictures pushes a calibrated camera sensor noise model (`variance = a·ISO·signal + b·ISO²`) through the exact precondition, basis curves, and LUTs to predict the **visible L\* luminance noise `σ` in the finished image**:

- **Clean images (`σ < 0.55`):** Skip denoising completely.
- **Noisy images (`σ ≥ 0.55`):** Run `SCUNet` at full strength **before** the LUT (`--strength 1.0 --texture-keep 0.0`), removing chroma noise cleanly.
- **Original L\* detail recovery (Step 6):** After the LUT, a controlled share of the original photo's monochrome luminance residual is blended back to `min(0.50, σ - 0.30)` — recovering fine detail softened by denoising for realistic noise behavior, with no synthetic grain added.

![Sensor-Aware Pre-LUT Denoising and Original Luminance Detail Recovery 1:1 Crop](assets/fig_pictures_denoise_grain.jpg)

For the full module breakdown, thresholds, and pipeline parameters, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Download & Install (macOS Apple Silicon)

Download the signed and Apple-notarized DMG from the **[v1.3.0 Release Page](https://github.com/bockmar06/nuthead-ai-for-pictures/releases/tag/v1.3.0)**:

- **Asset:** `nuthead-ai-for-pictures.dmg` (522 MB, macOS Apple Silicon, **AutoLUT v4 bundled**)
- **SHA-256:** `4fdb2a92fe0a675e699ec372daf9a42ab7c2f717cbdbbf4a186a76d873348513`

Open the DMG and drag **Nuthead AI for Pictures** into `Applications`. No terminal setup or extra model downloads required.

### What's Bundled

- Tauri 2 desktop app (`DE` / `EN`, follows system Light/Dark)
- LibRaw (`rawpy`), `nuthead-raw-decode`, `nuthead-vision-masks` (Apple Vision), `nuthead-photo-denoise` (`SCUNet` CoreML)
- **AutoLUT v4** (`Base` + `Small` FP16 ONNX ensemble, CPU inference ~0.44 s per LUT)
- YuNet + MediaPipe eye/face culling helpers

---

## License & Mandatory Visible Attribution

- **Application & Pipeline:** Apache License 2.0 with mandatory prominent UI attribution (`LICENSE`, `NOTICE`).
- **AutoLUT v4 Model:** [Apache License 2.0 + Section 4(d) Attribution](https://github.com/bockmar06/autolut/blob/main/LICENSE).
- Commercial use is permitted; any interactive product executing these algorithms must visibly display at the point of execution:

  > `AI Color Correction by Mario Bock`

Third-party licenses are listed in **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.

---

## Ecosystem Links

- **Product Website (DE/EN, Interactive Sliders):** [bewegtbild-bock.de/nuthead-ai-pictures/](https://bewegtbild-bock.de/nuthead-ai-pictures/)
- **AutoLUT v4 ML Model & Whitepaper:** [github.com/bockmar06/autolut](https://github.com/bockmar06/autolut)
- **Nuthead AI (Full Video, FCP Color Correction Beta & MCP Suite):** [github.com/bockmar06/nuthead-ai](https://github.com/bockmar06/nuthead-ai) · [bewegtbild-bock.de/nuthead-ai/](https://bewegtbild-bock.de/nuthead-ai/)
- **Research & Publications:** [bewegtbild-bock.de/buch.html#autolut](https://bewegtbild-bock.de/buch.html#autolut)
- **Author:** [Mario Bock — bewegtbild-bock.de](https://bewegtbild-bock.de/)
