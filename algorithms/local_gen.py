"""Local image reference generation via bundled stable-diffusion.cpp (Metal) and fast local fallback."""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageCms

from photo_core import choose_edit, denoise_rgb, tone
from raw_compat import decode_image_16bit, read_exif_metadata
from reference_grade import develop_raw, prepare_basis_preview, prepare_basis_preview_with_meta

BASE_QUALITY_PROMPT = (
    "Natural, gentle photo editing of this exact photograph as captured by a professional camera, "
    "with neutral, even contrast and gentle, restrained, realistic colors. "
    "Preserve the original mood, lighting spirit, and ambient exposure faithful to the input. "
    "Expose faces naturally at around 70% luminance with even, lifelike skin tones. "
    "Preserve fine detail in both highlights and shadows with clean white balance. "
    "Keep the exact people, expressions, clothing, background, and composition unchanged."
)
DARK_SCENE_QUALITY_PROMPT = (
    "Natural, gentle photo editing of this exact photograph as captured by a professional camera, "
    "with neutral, even contrast and gentle, restrained, realistic colors. "
    "Preserve the original mood, lighting spirit, and low-light ambience faithful to the input: "
    "expose main subjects and lit faces naturally around 70% luminance with even, lifelike skin tones, "
    "while keeping elements that are meant to be dark authentically dark instead of lifting dark backgrounds or shadows into washed-out gray. "
    "Preserve fine detail in both highlights and shadows with clean white balance. "
    "Keep the exact people, expressions, clothing, background, and composition unchanged."
)
DEFAULT_EDIT_PROMPT = BASE_QUALITY_PROMPT


def build_edit_prompt(user_prompt: str | None = None, scene_mode: str = "normal") -> str:
    """Enforces scene-adaptive photographic quality rules and appends optional user instructions."""
    base = DARK_SCENE_QUALITY_PROMPT if scene_mode == "dark_mood" else BASE_QUALITY_PROMPT
    extra = str(user_prompt or "").strip()
    if not extra or extra == BASE_QUALITY_PROMPT or extra == DARK_SCENE_QUALITY_PROMPT:
        return base
    return f"{base} Additional style guidance: {extra}"


def find_sd_cli(explicit: str | Path | None = None) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("NUTHEAD_SD_CLI_BIN"):
        candidates.append(Path(os.environ["NUTHEAD_SD_CLI_BIN"]))
    here = Path(__file__).resolve()
    candidates.extend([
        here.parents[1] / "runtime/bin/sd-cli",
        here.parents[1] / "app/bundle-runtime/bin/sd-cli",
        here.parents[2] / "Resources/runtime/bin/sd-cli",
    ])
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def resolve_flux2_files(model_dir: str | Path | None = None) -> dict[str, Path] | None:
    d = Path(model_dir) if model_dir else (
        Path(os.environ["NUTHEAD_PHOTO_MODEL_DIR"]) if os.environ.get("NUTHEAD_PHOTO_MODEL_DIR") else None
    )
    if d is None or not d.is_dir():
        return None
    diff_candidates = [
        d / "flux-2-klein-4b-Q4_0.gguf",
        d / "flux-2-klein-4b-Q4_K_M.gguf",
        d / "flux-2-klein-4b-Q8_0.gguf",
        d / "flux-2-klein-4b.safetensors",
    ]
    llm_candidates = [
        d / "Qwen3-4B-Q4_K_M.gguf",
        d / "Qwen3-4B-Q4_0.gguf",
        d / "qwen_3_4b.safetensors",
    ]
    vae_candidates = [
        d / "flux2-vae.safetensors",
        d / "diffusion_pytorch_model.safetensors",
        d / "flux2_ae.safetensors",
    ]
    diff = next((p for p in diff_candidates if p.is_file()), None)
    llm = next((p for p in llm_candidates if p.is_file()), None)
    vae = next((p for p in vae_candidates if p.is_file()), None)
    if diff and llm and vae:
        return {"diffusion": diff, "llm": llm, "vae": vae}
    return None


def generate_flux2_reference(
    raw_path: Path,
    work_dir: Path,
    prompt: str,
    model_dir: str | Path | None = None,
    sd_cli_bin: str | Path | None = None,
    raw_decode_bin: Path | None = None,
    overrides_dir: Path | None = None,
    steps: int = 4,
) -> Path:
    """Renders a 1024px pre-conditioned RAW preview and runs FLUX.2-klein-4B via `sd-cli` (Metal)."""
    sd_cli = find_sd_cli(sd_cli_bin)
    if sd_cli is None:
        raise RuntimeError("sd-cli (stable-diffusion.cpp) nicht im Bundle gefunden.")
    weights = resolve_flux2_files(model_dir)
    if weights is None:
        raise RuntimeError("Lokale KI-Modelldateien fehlen. Bitte zuerst im Schritt 3 herunterladen oder lokal auswählen.")

    basis_path = work_dir / f"{raw_path.stem}_RAW_basis.jpg"
    ref_out = work_dir / f"{raw_path.stem}_KI_Referenz.png"
    _, tw, th, precond_meta = prepare_basis_preview_with_meta(
        raw_path, basis_path, max_edge=1024, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir
    )

    clean_prompt = build_edit_prompt(prompt, scene_mode=str(precond_meta.get("scene_mode") or "normal"))
    total_ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    target_steps = max(1, min(int(steps), 20))
    init_strength = 0.60
    sched_steps = max(4, round(target_steps * 1.5))
    cmd = [
        str(sd_cli),
        "--diffusion-model", str(weights["diffusion"]),
        "--llm", str(weights["llm"]),
        "--vae", str(weights["vae"]),
        "--vae-format", "flux2",
        "--attn-type", "off,diffusion=flash",
        "-r", str(basis_path),
        "-i", str(basis_path),
        "--strength", f"{init_strength:.2f}",
        "-p", clean_prompt,
        "-W", str(tw),
        "-H", str(th),
        "--steps", str(sched_steps),
        "--cfg-scale", "1.0",
        "--sampling-method", "euler",
        "--seed", "42",
        "-o", str(ref_out),
    ]
    if total_ram_gb < 22.0:
        cmd.append("--vae-tiling")
    if total_ram_gb <= 24.5:
        cmd.append("--offload-to-cpu")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0 or not ref_out.is_file():
        tail = (res.stderr or res.stdout or "").strip()[-500:]
        raise RuntimeError(f"Lokale KI-Bildgenerierung fehlgeschlagen ({res.returncode}): {tail}")
    return ref_out


def fast_local_grade(
    raw_path: Path,
    output_jpg: Path,
    output_tiff: Path | None = None,
    raw_decode_bin: Path | None = None,
    overrides_dir: Path | None = None,
) -> dict[str, Any]:
    """Immediate 100% offline RAW grading without heavy diffusion model weights."""
    import tifffile

    output_jpg.parent.mkdir(parents=True, exist_ok=True)
    meta = read_exif_metadata(raw_path)
    linear16, decoder = decode_image_16bit(
        raw_path,
        half=False,
        exposure=0.25,
        gamma=(1, 1),
        raw_decode_bin=raw_decode_bin,
        overrides_dir=overrides_dir,
    )
    linear = linear16.astype(np.float32) * (4.0 / 65535.0)
    h, w = linear.shape[:2]
    scale = min(1.0, 1600.0 / max(h, w, 1))
    small = cv2.resize(linear, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    edit = choose_edit(small, [], wb_mix=0.45)
    eff_iso = (meta.get("iso") or 0) * max(1.0, 2.0 ** edit["exposure_ev"])
    if eff_iso >= 3200:
        edit.update(denoise="chroma-guided-nlm", denoise_luma=2.0 if eff_iso < 12800 else 3.5)

    rgb = np.empty((h, w, 3), np.uint8)
    for row in range(0, h, 256):
        rgb[row : row + 256] = tone(linear[row : row + 256], edit)
    del linear
    rgb = denoise_rgb(rgb, edit)

    if output_tiff is not None:
        output_tiff.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(output_tiff, (rgb.astype(np.uint16) * 257), photometric="rgb")

    ex = Image.Exif()
    if meta["make"]:
        ex[271] = meta["make"]
    if meta["model"]:
        ex[272] = meta["model"]
    ex[274] = 1
    if meta["capture_text"]:
        ex[306] = meta["capture_text"]
        ex[36867] = meta["capture_text"]
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    tmp_jpg = output_jpg.with_suffix(".jpg.tmp")
    Image.fromarray(rgb).save(tmp_jpg, format="JPEG", quality=96, subsampling=0, icc_profile=icc, exif=ex)
    tmp_jpg.replace(output_jpg)

    return dict(
        outputJpg=str(output_jpg),
        outputTiff=str(output_tiff) if output_tiff else None,
        pixels=[w, h],
        decoder=decoder,
        exposureEv=round(edit["exposure_ev"], 3),
    )
