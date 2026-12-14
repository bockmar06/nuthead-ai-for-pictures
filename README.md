# Nuthead AI for Pictures

**Full-Resolution RAW Culling & Piecewise Neural-Reference Color Transfer for Apple Silicon**

*Authored by **Mario Bock**, Independent Researcher* · [Whitepaper (PDF)](paper/Nuthead_AI_RAW_Neural_Reference_Transfer.pdf) · [Full Nuthead AI Video + Photo Suite](https://bewegtbild-bock.de/nuthead-ai)

![Nuthead AI for Pictures Hero Walkthrough](paper/figures/fig2_stage_walkthrough_portrait.jpg)

---

## Key Idea

Direct generative image-to-image models excel at global exposure recovery, white balance, and photographic contrast—but exporting synthetic pixels directly destroys megapixel resolution, subtly alters faces/foliage, clips highlights, and adds diffusion chroma speckle. Conversely, global LUTs break on mixed lighting and unconditional skin clamping washes crisp portraits gray.

**Nuthead AI for Pictures (`v1.1.0`)** never exports a single generative pixel. Instead, it treats a local 1024 px generative pass (`FLUX.2-klein-4B` Q4\_0 on Apple Metal) purely as a **non-exported aesthetic color oracle**, transferring its grading onto the full-resolution (12–61 MP) 16-bit sensor RAW image through:

1. **Multi-Format 16-bit RAW Ingest & Culling:** Apple `CIRAWFilter` + `rawpy`/LibRaw 16-bit linear decode, Sony roll/tilt horizon straightening, YuNet focus + MediaPipe blink/burst culling (`A7S08238` vs `A7S08235`), and click-only camera profile updates (`cameras.xml`, `camconst.json`, DNGLab, custom `.xml/.json/.toml` with strict Offline blocking).
2. **Gamut-Spreading Linear Preconditioning & Fast Sensor Noise Gate (`v1.1.0`):** Expands compressed underexposed linear RAW clusters symmetrically for both proxy and sensor anchor ($C_{95}$ up to $+60\%$), then runs a ~0.1 s **flat-patch Immerkaer sensor noise test** (`noiseIndex >= 1.0`). Clean low-ISO RAWs (`KEF07129`, `A7309525`, `A7309377`, `IMG08424`, `noiseIndex = 0.61–0.72`) skip denoising completely (`skipped_clean`, zero optical softening), while pushed high-ISO captures (`1.98–2.28`) run Pre-LUT CoreML SCUNet *before* nonlinear LUT distortion.
3. **Foreground/Background Guided Matting + Parallel Dual $65^3$ CIE $L^*a^*b^*$ LUTs + Detail-Gap Skin Gate (`v1.1.0`):** Apple Vision + Fast Guided Filter separation drives shared-anchored Dual $65^3$ residual lattices regularized with a 40-cluster entropic Sinkhorn Optimal Transport prior, 2-pass IRLS, $5\times$ inner-face skin weighting, Bi-Lipschitz monotonicity bounds, and warm-skin shadow locks. A per-face **Luminance-Detail-Gap Skin Gate** spares natural well-modeled portraits (`A7S08235` `calm_w = 0.053`, face $\Delta E_{76}: 7.27 \to 3.56$) while curbing orange buildup on flatly lit profiles (`0.59–0.80`), capped by a pure-$L^*$ highlight shoulder and noise-gated micro-grain.

### Verified Personal Sony RAW Benchmark ($n = 7$ Scenes + Burst Pair)

| Metric | Mean / Result (`v1.1.0`) |
|---|---|
| Hallucinated geometry | **0.0%** (100% full-res optical sensor detail) |
| Foreground color fit to neural oracle | **$\Delta E_{76} = 3.01$** ($3.20$ overall across 7 scenes) |
| Highlight clipping ($L^* > 98\%$) | **$0.015\%$** ($277\times$ less than naive RAW $4.152\%$; $74\times$ less than AI ref $1.115\%$) |
| Clean-RAW Noise Gate separation | **4 / 7 Clean Skipped (`0.61–0.72`) vs. 3 / 7 Denoised (`1.98–2.28`)** |

See [the expanded Technical Whitepaper (PDF)](paper/Nuthead_AI_RAW_Neural_Reference_Transfer.pdf) (also in [`paper/whitepaper.md`](paper/whitepaper.md) and [`paper/whitepaper.tex`](paper/whitepaper.tex)), covering all mathematical stages, parameter justifications, visual walkthroughs (`fig1`–`fig9`), ablations, and the extension to **Log Video Color Grading** (Sony S-Log3, Apple Log, ARRI LogC3/C4).

---

## Standalone macOS App (`v1.1.0`)

Prebuilt signed & Apple-notarized Universal/ARM64 installer available in **[GitHub Releases (`v1.1.0`)](https://github.com/bockmar06/nuthead-ai-for-pictures/releases/tag/v1.1.0)**:
- `nuthead-ai-for-pictures.dmg` (+ `.sha256`)
- Supports **English & German**, **System Light / Dark Mode**, strict **Offline Mode** switch, chronological EXIF renaming, optional 16-bit TIFF export, and drag-and-drop folders/RAWs.
- **Model weights downloaded separately on demand:** To keep the open-source DMG lightweight (~192 MB) and respect upstream weights cleanly, generative weights (**FLUX.2-klein-4B Q4\_0 + Qwen3-4B + FLUX.2-VAE**, Apache-2.0, ~5.1 GB) are **not bundled** inside the DMG. In Step 3 of the app, click *"Download AI model"* (or point to an existing local folder such as an existing Nuthead AI installation). Runs locally on Apple Silicon Macs with $\ge 16\text{ GB}$ RAM; older Macs automatically run **Cull only**.

---

## Repository Layout & Building from Source

```
nuthead-ai-for-pictures/
├── algorithms/               # Pure-Python + OpenCV/CoreML/Metal grading, culling, & Swift CoreML helpers
│   ├── cli.py                # Standalone CLI entrypoint
│   ├── reference_grade.py    # Preconditioning, pre-LUT CoreML denoise, dual 65^3 LUT, skin/highlight/grain
│   ├── lut3d.py              # Hierarchical 65^3 CIE Lab 3D LUT + Sinkhorn OT + bi-Lipschitz solver
│   ├── local_gen.py          # 1024px Metal sd-cli driver
│   ├── rgb_matting.py        # Vision + Fast Guided Filter matting
│   ├── photo_core.py / faces_cpu.py / raw_compat.py / auto_straighten.py
│   └── swift/                # Native macOS CoreML, Vision, and CIRAWFilter CLI helpers
├── app/                      # Tauri 2 + Rust standalone macOS desktop app
├── paper/                    # English Whitepaper (.md, .tex, .html, compiled PDF) & EXIF-free figures
├── scripts/                  # build-swift-helpers.sh, stage-bundle-runtime.sh, release-sign.sh, notarize.sh
├── LICENSE                   # Mario Bock Permissive Commercial & Prominent UI Attribution License v1.0
├── NOTICE
└── THIRD_PARTY_NOTICES.md    # Upstream dependencies & license inventory
```

### Python CLI Usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r algorithms/requirements.txt

# Cull + develop RAW folder using local FLUX.2-klein-4B weights
python3 algorithms/cli.py --in ./RAW_Folder --out ./Export --model-dir ~/Library/Application\ Support/Nuthead\ AI\ for\ Pictures/models/flux2-klein-4b

# Fast culling & chronological archival copy only (no generative weights needed)
python3 algorithms/cli.py --in ./RAW_Folder --out ./Export --cull-only
```

### Building the macOS App

```bash
./scripts/build-swift-helpers.sh
./scripts/stage-bundle-runtime.sh   # or install Python deps manually
cd app && cargo tauri build --bundles app
```

---

## License & Mandatory Prominent Attribution

All original source code, algorithms, and documentation authored by **Mario Bock** are licensed under the **Mario Bock Permissive Commercial & Prominent UI Attribution License (v1.0)** ([`LICENSE`](LICENSE)).

- **Commercial use, derivative apps, plugins, and services are explicitly permitted.**
- Any derivative product with a graphical or interactive UI **MUST display a clear, legible, unobscured notice directly inside the Initiation Interface** where users enable, configure, or start the algorithm (not solely hidden in a footer or About dialog):

  > `Powered by Mario Bock's Nuthead AI RAW Neural-Reference Transfer Algorithms (https://github.com/bockmar06/nuthead-ai-for-pictures)`

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/) for upstream library licenses.

---

## Looking for Video, Multicam Sync & Final Cut Pro Automation?

Explore the full **[Nuthead AI](https://bewegtbild-bock.de/nuthead-ai)** desktop suite for automated Final Cut Pro / DaVinci Resolve / Premiere workflows, local Parakeet transcription, talking-head A-Roll tightening, multicam B-Roll syncing, hardware video shrinking, and integrated photo processing.
