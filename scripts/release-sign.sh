#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SIGN_IDENTITY="${SIGN_IDENTITY:-Developer ID Application: Mario Bock (7BL4D93A58)}"
ENTITLEMENTS="$ROOT_DIR/app/src-tauri/Entitlements.plist"
TARGET_BASE="${CARGO_TARGET_DIR:-$HOME/.cache/nuthead-ai-pictures-target}"
BUILT_APP="$TARGET_BASE/release/bundle/macos/Nuthead AI for Pictures.app"
RELEASE_DIR="$ROOT_DIR/release"
OUT_DMG="$RELEASE_DIR/nuthead-ai-for-pictures.dmg"

if [[ ! -d "$BUILT_APP" ]]; then
  echo "Built app not found at: $BUILT_APP" >&2
  exit 1
fi

STAGE="$(mktemp -d /tmp/nuthead_pic_sign.XXXXXX)"
DMG_STAGE="$(mktemp -d /tmp/nuthead_pic_dmg.XXXXXX)"
trap 'rm -rf "$STAGE" "$DMG_STAGE"' EXIT

APP_COPY="$STAGE/Nuthead AI for Pictures.app"
echo "[sign] Staging app on APFS ($APP_COPY)..."
ditto --noextattr "$BUILT_APP" "$APP_COPY"
test -x "$APP_COPY/Contents/MacOS/nuthead-ai-for-pictures" || {
  echo "ERROR: Main executable Contents/MacOS/nuthead-ai-for-pictures missing!" >&2
  exit 1
}

find "$APP_COPY" \( -name '._*' -o -name '.DS_Store' \) -delete
find "$APP_COPY" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
xattr -cr "$APP_COPY"

# Verify zero standalone non-photo tools crept into runtime/bin
for forbidden in ffmpeg ffprobe parakeet node; do
  if find "$APP_COPY/Contents/Resources/runtime/bin" -iname "$forbidden" | grep -q .; then
    echo "ERROR: Forbidden non-photo binary found: $forbidden" >&2
    exit 1
  fi
done

echo "[sign] Pass 1/3: Signing nested Mach-O shared libraries & modules..."
LIB_COUNT=0
while IFS= read -r -d '' file; do
  ft="$(file -b "$file")"
  if echo "$ft" | grep -q "Mach-O" && ! echo "$ft" | grep -q "executable"; then
    codesign --force --options runtime --timestamp --sign "$SIGN_IDENTITY" "$file" >/dev/null
    LIB_COUNT=$((LIB_COUNT + 1))
  fi
done < <(find "$APP_COPY/Contents" -type f -print0)

echo "[sign] Pass 2/3: Signing nested Mach-O executables with entitlements..."
BIN_COUNT=0
while IFS= read -r -d '' file; do
  ft="$(file -b "$file")"
  if echo "$ft" | grep -q "Mach-O" && echo "$ft" | grep -q "executable"; then
    codesign --force --options runtime --timestamp --entitlements "$ENTITLEMENTS" --sign "$SIGN_IDENTITY" "$file" >/dev/null
    BIN_COUNT=$((BIN_COUNT + 1))
  fi
done < <(find "$APP_COPY/Contents" -type f -not -path "$APP_COPY/Contents/MacOS/nuthead-ai-for-pictures" -print0)

echo "[sign] Signed $LIB_COUNT libraries and $BIN_COUNT nested executables."

# Explicit signature checks on critical helpers before wrapping bundle
for helper in \
  "$APP_COPY/Contents/Resources/runtime/bin/nuthead-raw-decode" \
  "$APP_COPY/Contents/Resources/runtime/bin/nuthead-vision-masks" \
  "$APP_COPY/Contents/Resources/runtime/bin/nuthead-photo-denoise" \
  "$APP_COPY/Contents/Resources/runtime/bin/sd-cli" \
  "$APP_COPY/Contents/Resources/runtime/python/bin/python3.12"; do
  codesign -vvv "$helper" >/dev/null 2>&1 || {
    echo "ERROR: codesign verification failed on $helper" >&2
    codesign -dvv "$helper" 2>&1 || true
    exit 1
  }
done

echo "[sign] Pass 3/3: Signing main app bundle..."
codesign --force --options runtime --timestamp --entitlements "$ENTITLEMENTS" --sign "$SIGN_IDENTITY" "$APP_COPY"
codesign --verify --deep --strict --verbose=2 "$APP_COPY"
codesign -dvv "$APP_COPY" 2>&1 | grep -E "Authority|TeamIdentifier|flags|Timestamp"

ln -s /Applications "$STAGE/Applications"
TMP_DMG="$DMG_STAGE/nuthead-ai-for-pictures.dmg"
echo "[dmg] Creating compressed UDZO DMG..."
hdiutil create -volname "Nuthead AI for Pictures" -srcfolder "$STAGE" -ov -format UDZO "$TMP_DMG" >/dev/null
codesign --force --timestamp --sign "$SIGN_IDENTITY" "$TMP_DMG"
codesign --verify --verbose=2 "$TMP_DMG"

mkdir -p "$RELEASE_DIR"
cp -f "$TMP_DMG" "$OUT_DMG"
shasum -a 256 "$OUT_DMG" | awk '{print $1 "  nuthead-ai-for-pictures.dmg"}' > "${OUT_DMG}.sha256"
echo "[sign] Created signed DMG: $OUT_DMG"
cat "${OUT_DMG}.sha256"
