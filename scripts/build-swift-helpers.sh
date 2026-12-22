#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_BIN="$ROOT_DIR/app/bundle-runtime/bin"
SWIFT_DIR="$ROOT_DIR/algorithms/swift"
SDK="$(xcrun --show-sdk-path)"
MACOS_FLAGS=(-O -target arm64-apple-macosx15.0 -sdk "$SDK")

mkdir -p "$OUT_BIN"

echo "[swift] Building nuthead-photo-denoise..."
swiftc "${MACOS_FLAGS[@]}" \
  "$SWIFT_DIR/photo_denoise.swift" \
  -framework CoreML -framework Vision -framework CoreImage -framework AppKit -framework Foundation \
  -o "$OUT_BIN/nuthead-photo-denoise"

echo "[swift] Building nuthead-vision-masks..."
swiftc "${MACOS_FLAGS[@]}" \
  "$SWIFT_DIR/vision_masks.swift" \
  -framework Vision -framework CoreML -framework CoreImage -framework AppKit -framework Foundation \
  -o "$OUT_BIN/nuthead-vision-masks"

echo "[swift] Building nuthead-raw-decode..."
swiftc "${MACOS_FLAGS[@]}" \
  "$SWIFT_DIR/raw_decode.swift" \
  -framework CoreImage -framework ImageIO -framework AppKit -framework Foundation \
  -o "$OUT_BIN/nuthead-raw-decode"

echo "[swift] Done:"
ls -lh "$OUT_BIN"/nuthead-*
