#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DMG="${1:-$ROOT_DIR/release/nuthead-ai-for-pictures.dmg}"
KEYCHAIN_PROFILE="${NOTARY_PROFILE:-nuthead-notary}"

if [[ ! -f "$DMG" ]]; then
  echo "DMG not found: $DMG" >&2
  exit 1
fi

TMP_APFS="$(mktemp -d /tmp/nuthead_pic_notary.XXXXXX)"
trap 'rm -rf "$TMP_APFS"' EXIT
DMG_APFS="$TMP_APFS/nuthead-ai-for-pictures.dmg"
cp "$DMG" "$DMG_APFS"

echo "[notarize] Submitting DMG with keychain profile '$KEYCHAIN_PROFILE'..."
xcrun notarytool submit "$DMG_APFS" --keychain-profile "$KEYCHAIN_PROFILE" --wait

echo "[notarize] Stapling notarization ticket..."
xcrun stapler staple "$DMG_APFS"
xcrun stapler validate "$DMG_APFS"

MNT="$TMP_APFS/mnt"
mkdir -p "$MNT"
hdiutil attach "$DMG_APFS" -mountpoint "$MNT" -nobrowse -quiet
trap 'hdiutil detach "$MNT" -quiet || true; rm -rf "$TMP_APFS"' EXIT

echo "[notarize] Verifying Gatekeeper assessment on mounted .app..."
spctl --assess -vvv --type execute "$MNT/Nuthead AI for Pictures.app"
hdiutil detach "$MNT" -quiet

xattr -d com.apple.quarantine "$DMG_APFS" 2>/dev/null || true
cp -f "$DMG_APFS" "$DMG"
xattr -d com.apple.quarantine "$DMG" 2>/dev/null || true
shasum -a 256 "$DMG" | awk -v name="$(basename "$DMG")" '{print $1 "  " name}' > "${DMG}.sha256"

echo "[notarize] Completed & verified:"
cat "${DMG}.sha256"
