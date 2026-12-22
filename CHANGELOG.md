# Changelog

## v1.3.0 — 2026-12-22
- Integrated **AutoLUT v4** (`Base` + `Small` FP16 ONNX ensemble) bundled directly inside the app — zero extra model downloads needed.
- Added **Dual-Pass soft layer grading** (`FG 100% / BG 20%` and `BG 100% / FG 45%`) blended smoothly across color-tightened Apple Vision mattes.
- Added **calibrated sensor-model visible noise prediction** (`NOISE_LIMIT = 0.55 L*`) triggering pre-LUT CoreML `SCUNet` denoising only when needed.
- Added **real monochrome L\* luminance grain return** post-LUT (`min(0.50, σ - 0.30)`), eliminating chroma noise amplification while preserving organic texture.
- Added `ORT_DISABLE_TELEMETRY=1` before ONNX Runtime import and automatic GPU fallback (`--no-ane`) when `ANECompilerService` stalls.
- Streamlined UI around **neutral, balanced Color Correction** with mandatory visible attribution.

## v1.2.4 — 2026-12-16
- Refined 2-stage culling thresholds, look-down-safe eye openness check, and burst grouping.
- Improved macOS Apple Silicon signing, notarization, and EXIF chronological naming export.

## v1.1.0 — 2026-12-15
- Added post-denoise native sharpness verification and configurable burst keep count.
- Improved dark-scene RAW basis exposure handling and English/German localization.

## v1.0.0 — 2026-12-15
- Initial standalone release of **Nuthead AI for Pictures** for macOS Apple Silicon.
