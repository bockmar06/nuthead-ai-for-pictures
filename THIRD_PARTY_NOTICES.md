# Third-Party Notices — Nuthead AI for Pictures

`Nuthead AI for Pictures` is the standalone, photo-only edition of the Nuthead AI RAW photography pipeline. All third-party libraries and models bundled in the standalone macOS release or referenced by the open-source build are governed by their respective upstream licenses below (stored under `licenses/`).

> **Standalone App vs. Full Suite:** Unlike the full **Nuthead AI** video+photo suite (`https://bewegtbild-bock.de/nuthead-ai`), `Nuthead AI for Pictures` removes standalone video/audio CLI tools (`ffmpeg`, `ffprobe`, `parakeet`, `node`). For convenience in the prebuilt DMG, the upstream PyPI `opencv-python-headless` wheel carries transitive codec shared libraries inside `cv2/.dylibs/` (`libavcodec`, `libx264`, `libx265`); all corresponding upstream licenses are bundled under `licenses/` and `licenses/third-party/opencv-LICENSE-3RD-PARTY.txt`. Source builders needing an environment strictly free of copyleft wheel dylibs may compile OpenCV from source with `-DWITH_FFMPEG=OFF`.

## Bundled Runtime & Libraries

| Component | Version / Role | License | Notice / Text |
|---|---|---|---|
| **Python** | 3.12 runtime | PSF-2.0 (incl. Tcl/Tk BSD-style) | `runtime/python/lib/python3.12/LICENSE.txt` |
| **NumPy** | 2.2.6 array math | BSD-3-Clause | Python `numpy-*.dist-info` |
| **OpenCV (`opencv-python-headless`)** | 4.12.0.88 color/Lab/LSD (PyPI wheel bundles `cv2/.dylibs/` FFmpeg/x264/x265) | Apache-2.0 (`cv2`), LGPL-2.1+ / GPL-2.0+ (`cv2/.dylibs/` codecs) | `licenses/Apache-2.0.txt`, `licenses/third-party/opencv-LICENSE-3RD-PARTY.txt`, `licenses/FFMPEG-LICENSE.md`, `licenses/GPL-2.0.txt`, `licenses/LGPL-2.1.txt`, `licenses/X264-COPYING.txt`, `licenses/X265-COPYING.txt` |
| **Pillow** | 13.0.0 JPEG/EXIF/ICC | MIT-CMU | `licenses/third-party/pillow-LICENSE.txt` |
| **rawpy + LibRaw** | 0.28.0 RAW decoder | MIT (`rawpy`), **CDDL-1.0** (`LibRaw`, unmodified upstream) | `licenses/third-party/rawpy-MIT.txt`, `licenses/third-party/libraw-LICENSE.txt` |
| **tifffile** | 2026.11.26 16-bit TIFF writer | BSD-3-Clause | `licenses/third-party/tifffile-BSD-3-Clause.txt` |
| **stable-diffusion.cpp (`sd-cli`, `libstable-diffusion.dylib`) + GGML** | Metal inference engine | MIT | `licenses/third-party/stable-diffusion-cpp-MIT.txt` |
| **SCUNet CoreML (`scunet_color_real_psnr`)** | Pre-LUT neural denoising | Apache-2.0 | `licenses/third-party/scunet-APACHE-2.0.txt` |
| **MediaPipe Face Landmarker + TFLite** | Culling eye-blink / landmark scoring | Apache-2.0 | `licenses/third-party/mediapipe-APACHE-2.0.txt` |
| **OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`)** | Fast face bounding-box detection | MIT | `licenses/third-party/yunet-MIT.txt` |
| **Apple CoreML / Vision / ImageIO** | macOS system frameworks (native Swift helpers) | Apple System Frameworks | macOS 26+ |
| **Tauri 2 Desktop Framework** | Application shell & Rust backend | MIT / Apache-2.0 | `https://tauri.app/` |
| **Rust Crates (`serde`, `tokio`, `reqwest`, `objc2`, etc.)** | Backend utilities (all MIT / Apache-2.0 / BSD) | MIT / Apache-2.0 / BSD | Retrieve sources via `https://crates.io` |

## Optional User-Downloaded Generative Weights (Not Bundled in DMG)

To minimize installer size and preserve clean upstream weight provenance, the standalone DMG does **not** ship generative model weights inside the application bundle. On explicit user click in Step 3 of the app (or via CLI `--model-dir`), the user downloads:

- **FLUX.2-klein-4B (`flux-2-klein-4b-Q4_0.gguf` + `diffusion_pytorch_model.safetensors` VAE)** — Apache-2.0 (`https://huggingface.co/black-forest-labs/FLUX.2-klein-4B`, `https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF`)
- **Qwen3-4B Text Encoder (`Qwen3-4B-Q4_K_M.gguf`)** — Apache-2.0 (`https://huggingface.co/Qwen/Qwen3-4B-GGUF`)

## Optional Click-Only RAW Camera Profile Updates

Upon explicit user confirmation inside the app (respecting Offline Mode), updated camera decode tables may be fetched from:
- Darktable RawSpeed `cameras.xml` (LGPL-2.1)
- RawTherapee `camconst.json` (GPL-3.0 data table parsed as external user data config)
- DNGLab / LibRaw camera matrices (LGPL-2.1 / CDDL-1.0)
