#!/usr/bin/env python3
"""Standalone CLI runner for Mario Bock's Piecewise Neural-Reference RAW Transfer Pipeline."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from auto_straighten import apply_exif_or_auto_straighten  # noqa: E402
from local_gen import find_sd_cli, generate_flux2_reference, resolve_flux2_files  # noqa: E402
from reference_grade import render_with_reference  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Nuthead AI for Pictures — Piecewise Semantic Neural-Reference RAW Transfer CLI\n"
        "Powered by Mario Bock's Nuthead AI RAW Neural-Reference Transfer Algorithms "
        "(https://github.com/bockmar06/nuthead-ai-for-pictures)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input_raw", type=Path, help="Path to source RAW/image file (.ARW, .CR3, .NEF, .DNG, ...)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output 8-bit sRGB JPEG path")
    parser.add_argument("--output-tiff", type=Path, default=None, help="Optional lossless 16-bit RGB TIFF output path")
    parser.add_argument("--reference", type=Path, default=None, help="Optional pre-generated 1024px neural reference PNG/JPG")
    parser.add_argument("--model-dir", type=Path, default=None, help="Directory with FLUX.2-klein-4B GGUF/VAE + Qwen3-4B GGUF weights")
    parser.add_argument("--prompt", type=str, default="", help="Optional style guidance appended to the base natural quality prompt")
    parser.add_argument("--strength", type=float, default=0.80, help="Look transfer strength in [0.0, 1.0] (default: 0.80)")
    parser.add_argument("--no-crop", action="store_true", help="Disable affine registration cropping")
    parser.add_argument("--straighten", action="store_true", help="Apply optional pitch-invariant auto-straighten post-pass")
    parser.add_argument("--sd-cli-bin", type=Path, default=None, help="Path to sd-cli executable")
    parser.add_argument("--raw-decode-bin", type=Path, default=None, help="Path to nuthead-raw-decode binary")
    parser.add_argument("--vision-masks-bin", type=Path, default=None, help="Path to nuthead-vision-masks binary")
    parser.add_argument("--denoise-bin", type=Path, default=None, help="Path to nuthead-photo-denoise binary")
    parser.add_argument("--denoise-model", type=Path, default=None, help="Path to photo_denoise.mlmodelc")
    args = parser.parse_args()

    if not args.input_raw.is_file():
        print(f"Input file not found: {args.input_raw}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="nh_cli_") as tmp:
        tmp_dir = Path(tmp)
        ref_path = args.reference
        if ref_path is None:
            if find_sd_cli(args.sd_cli_bin) is None or resolve_flux2_files(args.model_dir) is None:
                print(
                    "No --reference supplied and either sd-cli or FLUX.2 weights (--model-dir) are missing.\n"
                    "See README.md for downloading FLUX.2-klein-4B weights or pass --reference <ref.png>.",
                    file=sys.stderr,
                )
                return 2
            ref_path = generate_flux2_reference(
                args.input_raw,
                tmp_dir,
                args.prompt,
                model_dir=args.model_dir,
                sd_cli_bin=args.sd_cli_bin,
                raw_decode_bin=args.raw_decode_bin,
            )

        res = render_with_reference(
            raw_path=args.input_raw,
            reference_path=ref_path,
            output_jpg=args.output,
            output_tiff=args.output_tiff,
            strength=args.strength,
            allow_crop=not args.no_crop,
            raw_decode_bin=args.raw_decode_bin,
            vision_masks_bin=args.vision_masks_bin,
            denoise_bin=args.denoise_bin,
            denoise_model=args.denoise_model,
        )
        if args.straighten:
            from PIL import Image, ImageOps
            import numpy as np
            with Image.open(args.output) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
                st_rgb, st_deg = apply_exif_or_auto_straighten(rgb, args.input_raw)
                res["straightenDeg"] = round(float(st_deg), 2)
                if abs(st_deg) > 0.05:
                    Image.fromarray(st_rgb).save(args.output, format="JPEG", quality=96, subsampling=0)

        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
