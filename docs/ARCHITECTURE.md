# Technical Architecture — Nuthead AI for Pictures (v1.3.0)

This document details the exact processing pipeline implemented in `algorithms/autolut_grade.py`, `algorithms/autolut_model.py`, `algorithms/reference_grade.py`, `algorithms/rgb_matting.py`, and `algorithms/adapter.py`.

## End-to-End Pipeline

1. **2-Stage Culling (`algorithms/photo_core.py`, `algorithms/adapter.py`)**
   - Stage 1 evaluates sharpness (`edge_steepness`), eye openness (Eye Aspect Ratio + look-down-safe blendshapes), and burst grouping (grayscale ORB + RANSAC alignment with open-eye preference).
   - Stage 1.5 (`verify_sharpness_post_denoise`) runs a fast 1-tile CoreML `SCUNet` check on noisy or borderline frames before committing to full processing, promoting sharp burst alternatives when sensor noise created false sharpness.

2. **Full-Resolution RAW Decode & Preconditioning (`algorithms/autolut_grade.py`)**
   - RAW files (`.ARW`, `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.RAF`, etc.) are decoded via **LibRaw** (`rawpy`) into linear `16-bit` RGB arrays (`develop_raw_linear_u16`). Camera JPEGs/TIFFs bypass RAW preconditioning and are only sRGB-encoded.
   - `fit_linear_precondition_params` runs on a `1000 px` preview (`sc = min(1.0, 1000.0 / max(h, w))`), computing scene-aware linear gain and white balance.
   - Optional horizon leveling uses `estimate_geocalib_roll_deg`; rotations with `|roll| >= 0.40°` apply inscribed cropping (`_rotate_and_inscribe_crop`).

3. **Soft Foreground / Background Matting (`algorithms/rgb_matting.py`)**
   - Apple Vision (`nuthead-vision-masks`) runs on a mildly lifted preview (`L* ^ 0.78`) to detect subjects reliably in dim scenes.
   - Edges are tightened via `_color_tighten_matte` (halo-free hair & edge transitions).
   - Layer thresholds:
     - `fg.mean() <= 0.015` (`FG_MIN`): treated as background-only (single LUT).
     - `fg.mean() >= 0.985` (`FG_MAX`): treated as subject-only (single LUT).
     - `0.015 < fg.mean() < 0.985`: **Dual-Pass** layer grading (`dual = True`).

4. **Basis Preparation (`fit_basis` & `_apply_op`)**
   - **80/20 exposure balance:** `ev = clip(0.8 * ev_fg + 0.2 * ev_bg, *FACE_B_BASIS_EV)` (or `ev_bg` when no subject exists).
   - **Skin-anchored white balance:** applied if main faces are detected (`_skin_white_balance_b`).
   - **Layer residual EV & highlight curves:** subtle FG/BG exposure separation plus PCHIP highlight rolloff (`_fgbg_highlight_curves_b`) and shadow toe (`_basis_toe_b`).
   - The **exact same operation list `P["ops"]`** is evaluated on the `1000 px` preview and across full-resolution horizontal bands (`256 px` rows, parallelized via `ThreadPoolExecutor`).

5. **AutoLUT v4 Color Correction Prediction (`algorithms/autolut_model.py`)**
   - Bundled ONNX Runtime CPU inference (`ORT_DISABLE_TELEMETRY=1`) with **AutoLUT v4** (`autolut_v4_base_fp16.onnx` + `autolut_v4_small_fp16.onnx`).
   - Ensemble weights: `W_BASE_RGB = 0.50` (opaque), `W_BASE_ALPHA = 0.75` (alpha / Dual-Pass).
   - Dual-Pass alpha inputs:
     - Pass 1 (`LUT_fg`): `alpha = fg + 0.20 * (1 - fg)` (`BG_IN_FG = 0.20`)
     - Pass 2 (`LUT_bg`): `alpha = (1 - fg) + 0.45 * fg` (`FG_IN_BG = 0.45`)
   - Outputs `65³` trilinear LUT cubes targeting neutral, balanced colors. Creative film looks remain a separate downstream step.

6. **Sensor-Model Visible Noise Prediction & Pre-LUT Denoising**
   - Rather than thresholding on raw ISO, `visible_noise()` propagates calibrated per-channel sensor variance (`variance = a·ISO·signal + b·ISO²`) through the exact precondition, basis operations, and predicted LUTs to compute mean finished-image `L*` sigma `σ`.
   - Calibrated camera coefficients live in `SENSOR` (`ILCE-7M4`, `ILCE-7C`); uncalibrated cameras scale automatically via `_envelope_ratio` (`16 px` flat blocks, `ENVELOPE_REF = 5.0`).
   - Trigger: `σ >= 0.55` (`NOISE_LIMIT = 0.55`) runs `nuthead-photo-denoise` (`SCUNet`, CoreML) at `--strength 1.0 --texture-keep 0.0` **before** the LUT is applied.

7. **Full-Resolution LUT Application & Original Luminance Detail Recovery**
   - `LUT_fg` and `LUT_bg` are blended smoothly across the full-res mask: `y = m * apply_cube(x, LUT_fg) + (1 - m) * apply_cube(x, LUT_bg)`.
   - When denoised, a controlled share of the **original RAW's monochrome luminance residual** (`L_noisy_graded - L_clean`) is blended back post-LUT — recovering fine detail softened by `SCUNet` and preserving realistic sensor behavior without adding synthetic grain:
     ```text
     target = min(0.50, σ - 0.30)      # GRAIN_MAX = 0.50, GRAIN_DROP = 0.30
     keep   = target / σ
     L_out  = clamp(L_clean + keep * (L_noisy_graded - L_clean), 0, 100)
     ```
   - Final images are exported as high-quality sRGB JPEG (with EXIF metadata and optional ICC profile) and optionally `16-bit` TIFF.

## Related Repositories

- **AutoLUT v4 Model & Whitepaper:** https://github.com/bockmar06/autolut
- **Nuthead AI (Full Video, FCP Beta & MCP Suite):** https://github.com/bockmar06/nuthead-ai
- **Website:** https://bewegtbild-bock.de/nuthead-ai-pictures/
