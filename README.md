# Nuthead AI for Pictures

**Full-Resolution RAW Culling & Piecewise Neural-Reference Color Transfer for Apple Silicon**

*Authored by **Mario Bock**, Independent Researcher* · [Whitepaper (PDF)](paper/Nuthead_AI_RAW_Neural_Reference_Transfer.pdf) · [Full Nuthead AI Video + Photo Suite](https://bewegtbild-bock.de/nuthead-ai)

![Nuthead AI for Pictures Hero Comparisons](paper/figures/fig2_hero_comparisons.jpg)

---

## Key Idea

Direct generative image-to-image models excel at global exposure recovery, white balance, and photographic contrast—but exporting synthetic pixels directly destroys megapixel resolution, subtly alters faces/foliage, clips highlights, and adds diffusion chroma speckle.

**Nuthead AI for Pictures** never exports a single generative pixel. Instead, it treats a local 1024 px generative pass (`FLUX.2-klein-4B` Q4\_0 on Apple Metal) purely as a **non-exported aesthetic color reference**, transferring its grading onto the full-resolution (12–61 MP) 16-bit sensor RAW image through:

1. **Multi-Format 16-bit RAW Ingest & Culling:** Apple `CIRAWFilter` + `rawpy`/LibRaw 16-bit linear decode, Sony roll/tilt horizon straightening, YuNet focus + MediaPipe blink/burst culling (`A7S08238` vs `A7S08235`), and click-only camera profile updates (`cameras.xml`, `camconst.json`, DNGLab, custom `.xml/.json/.toml` with strict Offline blocking).
2. **Pre-LUT CoreML SCUNet GPU Denoising:** Denoises the preconditioned linear base *before* LUT construction (`--compute gpu`, `64 px` overlap, $2.52\times$ faster than ANE split), preventing high-ISO noise from corrupting 3D lattice nodes.
3. **Foreground/Background Guided Matting + Parallel Dual $65^3$ CIE $L^*a^*b^*$ LUTs:** Apple Vision + Fast Guided Filter separation drives three parallel $65^3$ residual lattices (Shared + Foreground + Background; 2.89× parallel solve) regularized with a 40-cluster entropic Sinkhorn Optimal Transport prior, 2-pass IRLS, $5\times$ inner-face skin weighting, bi-Lipschitz luminance monotonicity, warm-skin/neutral-shadow cast guards, highlight protection shoulder, and ISO-adaptive micro-grain.

### Verified Personal Sony RAW Benchmark ($n = 7$ Scenes + Burst Pair)

| Metric | Mean / Result |
|---|---|
| Hallucinated geometry | **0.0%** (100% full-res optical sensor detail) |
| Foreground color fit to neural ref | **$\Delta E_{76} = 3.35$** (overall $3.52$) |
| Highlight clipping ($L^* > 98\%$) | **$0.016\%$** ($275\times$ less than naive RAW $4.394\%$; $70\times$ less than raw gen $1.115\%$) |
| End-to-end speed (Apple Silicon 32 GB) | **$134.56\text{ s/photo}$** ($65.93\text{ s}$ gen + $68.64\text{ s}$ CoreML/LUT/export) |

See [the full Technical Whitepaper (PDF)](paper/Nuthead_AI_RAW_Neural_Reference_Transfer.pdf) (also in [`paper/whitepaper.md`](paper/whitepaper.md) and [`paper/whitepaper.tex`](paper/whitepaper.tex)), including ablations A/B/C and the technical generalization roadmap for **Log Video Color Grading** (Sony S-Log3, Apple Log, ARRI LogC3/C4).

---

## Standalone macOS App (`v1.0.0`)

Prebuilt signed & Apple-notarized Universal/ARM64 installer available in **[GitHub Releases (`v1.0.0`)](https://github.com/bockmar06/nuthead-ai-for-pictures/releases/tag/v1.0.0)**:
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
