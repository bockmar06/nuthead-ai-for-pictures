#!/usr/bin/env python3
"""Develop one photo with the bundled AutoLUT colour model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from autolut_grade import grade  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Nuthead AI for Pictures: develop a RAW or image file with the AutoLUT colour model")
    parser.add_argument("input_raw", type=Path, help="Path to source RAW/image file (.ARW, .CR3, .NEF, .DNG, ...)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output 8-bit sRGB JPEG path")
    parser.add_argument("--output-tiff", type=Path, default=None, help="Optional lossless 16-bit RGB TIFF output path")
    parser.add_argument("--strength", type=float, default=1.0, help="Strength of the colour look in [0.0, 1.0] (default: 1.0)")
    parser.add_argument("--straighten", action="store_true", help="Straighten a tilted horizon")
    parser.add_argument("--raw-decode-bin", type=Path, default=None, help="Path to nuthead-raw-decode binary")
    parser.add_argument("--vision-masks-bin", type=Path, default=None, help="Path to nuthead-vision-masks binary")
    parser.add_argument("--denoise-bin", type=Path, default=None, help="Path to nuthead-photo-denoise binary")
    parser.add_argument("--denoise-model", type=Path, default=None, help="Path to photo_denoise.mlmodelc")
    args = parser.parse_args()

    if not args.input_raw.is_file():
        print(f"Input file not found: {args.input_raw}", file=sys.stderr)
        return 1
    res = grade(
        args.input_raw,
        args.output,
        output_tiff=args.output_tiff,
        strength=args.strength,
        straighten=args.straighten,
        raw_decode_bin=args.raw_decode_bin,
        vision_masks_bin=args.vision_masks_bin,
        denoise_bin=args.denoise_bin,
        denoise_model=args.denoise_model,
    )
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
