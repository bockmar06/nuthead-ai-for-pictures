#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CLOUD_ROOT="${NUTHEAD_CLOUD_ROOT:-/Volumes/Extreme Pro/antigravity spielwiese/Nuthead AI v8 Cloud}"
APP_DIR="$ROOT_DIR/app"
RT_DIR="$APP_DIR/bundle-runtime"
MODELS_DIR="$APP_DIR/bundle-models"
LIB_DIR="$APP_DIR/bundle-lib"

mkdir -p "$RT_DIR/bin" "$MODELS_DIR" "$LIB_DIR"

echo "[stage] Staging photo-only binaries (Zero GPL)..."

if [[ -f "$CLOUD_ROOT/runtime/bin/nuthead-photo-denoise" && -f "$CLOUD_ROOT/runtime/bin/nuthead-vision-masks" && -f "$CLOUD_ROOT/runtime/bin/nuthead-raw-decode" ]]; then
  cp "$CLOUD_ROOT/runtime/bin/nuthead-photo-denoise" "$RT_DIR/bin/"
  cp "$CLOUD_ROOT/runtime/bin/nuthead-vision-masks" "$RT_DIR/bin/"
  cp "$CLOUD_ROOT/runtime/bin/nuthead-raw-decode" "$RT_DIR/bin/"
else
  "$ROOT_DIR/scripts/build-swift-helpers.sh"
fi

echo "[stage] Staging bundled Python runtime..."
rm -rf "$RT_DIR/python"
ditto --noextattr "$CLOUD_ROOT/runtime/python" "$RT_DIR/python"

# Development parts of ONNX Runtime the app never loads
rm -rf "$RT_DIR/python/lib/python3.12/site-packages/onnxruntime/"{tools,transformers,quantization,datasets,backend}

# Ensure no GPL / video-only artifacts are carried into standalone photo bundle
rm -f "$RT_DIR/bin/ffmpeg" "$RT_DIR/bin/ffprobe" "$RT_DIR/bin/node"

echo "[stage] Staging non-generative CV & CoreML photo models..."
rm -rf "$MODELS_DIR/photo_denoise.mlmodelc"
ditto --noextattr "$CLOUD_ROOT/photo/models/photo_denoise.mlmodelc" "$MODELS_DIR/photo_denoise.mlmodelc"
cp "$CLOUD_ROOT/photo/models/face_detection_yunet_2023mar.onnx" "$MODELS_DIR/"
cp "$CLOUD_ROOT/photo/models/face_landmarker.task" "$MODELS_DIR/"
cp "$CLOUD_ROOT/photo/models/geocalib_fields.onnx" "$MODELS_DIR/"
mkdir -p "$MODELS_DIR/autolut_v4"
cp "$CLOUD_ROOT/photo/models/autolut_v4/"*.onnx "$MODELS_DIR/autolut_v4/"

if [[ -f "$CLOUD_ROOT/photo/lib/libmediapipe.dylib" ]]; then
  cp "$CLOUD_ROOT/photo/lib/libmediapipe.dylib" "$LIB_DIR/libmediapipe.dylib"
fi

chmod +x "$RT_DIR/bin/"* "$RT_DIR/python/bin/"* || true
echo "[stage] Staged runtime ready at $APP_DIR/bundle-*"
