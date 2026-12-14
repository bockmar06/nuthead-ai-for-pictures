"""Multi-format RAW/image probing, EXIF reading, external camera DB overrides, and 3-layer decoding."""
from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

RAW_EXTENSIONS = {
    ".arw", ".cr2", ".cr3", ".nef", ".nrw", ".dng", ".raf", ".orf", ".rw2", ".pef",
    ".srw", ".sr2", ".srf", ".iiq", ".3fr", ".fff", ".rwl", ".x3f", ".erf", ".kdc",
    ".dcr", ".mrw", ".mos", ".raw",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".webp"}
SUPPORTED_EXTENSIONS = RAW_EXTENSIONS | IMAGE_EXTENSIONS


class UnreadableRawError(RuntimeError):
    def __init__(self, path: str, camera: str, ext: str, detail: str):
        super().__init__(detail)
        self.path = path
        self.camera = camera
        self.ext = ext
        self.detail = detail


def inject_override_site_packages(overrides_dir: str | Path | None = None) -> Path | None:
    """Prepends user-updated `raw-overrides/site-packages` before bundled packages."""
    od = Path(overrides_dir) if overrides_dir else (
        Path(os.environ["NUTHEAD_RAW_OVERRIDES_DIR"]) if os.environ.get("NUTHEAD_RAW_OVERRIDES_DIR") else None
    )
    if od is None:
        return None
    sp = od / "site-packages"
    if sp.is_dir():
        sp_str = str(sp.resolve())
        if sp_str not in sys.path:
            sys.path.insert(0, sp_str)
    return od


def find_raw_decode_bin(explicit: str | Path | None = None) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("NUTHEAD_RAW_DECODE_BIN"):
        candidates.append(Path(os.environ["NUTHEAD_RAW_DECODE_BIN"]))
    here = Path(__file__).resolve()
    candidates.extend([
        here.parents[1] / "runtime/bin/nuthead-raw-decode",
        here.parents[1] / "app/bundle-runtime/bin/nuthead-raw-decode",
        here.parents[2] / "Resources/runtime/bin/nuthead-raw-decode",
    ])
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def _parse_exif_timestamp(stamp: Any, subsec: Any = None) -> tuple[float | None, str | None]:
    if not stamp:
        return None, None
    txt = str(stamp).strip().rstrip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.datetime.strptime(txt[:19], fmt).replace(tzinfo=datetime.timezone.utc)
            ts = dt.timestamp()
            if subsec is not None:
                sub = str(subsec).strip().lstrip(".")
                if sub.isdigit():
                    ts += float("0." + sub)
            return ts, txt[:19]
        except ValueError:
            continue
    return None, txt or None


def read_exif_metadata(path: Path) -> dict[str, Any]:
    """Reads capture timestamp, camera make/model, ISO, and orientation without mutating source."""
    make = ""
    model = ""
    captured = None
    capture_text = None
    iso = 0
    orientation = 1
    width = 0
    height = 0

    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        try:
            with Image.open(path) as im:
                width, height = im.size
                exif = im.getexif()
                make = str(exif.get(271, "") or "").strip()
                model = str(exif.get(272, "") or "").strip()
                orientation = int(exif.get(274, 1) or 1)
                iso = int(exif.get(34855, 0) or 0)
                stamp = exif.get(36867) or exif.get(306)
                sub = exif.get(37521)
                captured, capture_text = _parse_exif_timestamp(stamp, sub)
                if exif:
                    exif_ifd = exif.get_ifd(0x8769)
                    if exif_ifd:
                        if not captured:
                            captured, capture_text = _parse_exif_timestamp(
                                exif_ifd.get(36867), exif_ifd.get(37521)
                            )
                        if not iso and exif_ifd.get(34855):
                            iso = int(exif_ifd.get(34855) or 0)
        except Exception:
            pass
    else:
        try:
            import tifffile
            with tifffile.TiffFile(path) as tif:
                tags = tif.pages[0].tags
                make = str(tags["Make"].value).strip() if "Make" in tags else ""
                model = str(tags["Model"].value).strip() if "Model" in tags else ""
                orientation = int(tags["Orientation"].value) if "Orientation" in tags else 1
                if "ImageWidth" in tags and "ImageLength" in tags:
                    width = int(tags["ImageWidth"].value)
                    height = int(tags["ImageLength"].value)
                exif = tags["ExifTag"].value if "ExifTag" in tags and isinstance(tags["ExifTag"].value, dict) else {}
                stamp = exif.get("DateTimeOriginal") or (tags["DateTime"].value if "DateTime" in tags else None)
                captured, capture_text = _parse_exif_timestamp(stamp, exif.get("SubsecTimeOriginal"))
                iso_val = exif.get("ISOSpeedRatings", 0)
                if isinstance(iso_val, (list, tuple)) and iso_val:
                    iso = int(iso_val[0])
                elif iso_val:
                    iso = int(iso_val)
        except Exception:
            pass

    if not captured:
        # macOS Spotlight / ImageIO metadata fallback (handles CR3/RAF/RW2 containers well without full decode)
        try:
            res = subprocess.run(
                [
                    "/usr/bin/mdls",
                    "-name", "kMDItemContentCreationDate",
                    "-name", "kMDItemAcquisitionMake",
                    "-name", "kMDItemAcquisitionModel",
                    "-name", "kMDItemISOSpeed",
                    "-name", "kMDItemPixelWidth",
                    "-name", "kMDItemPixelHeight",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    if "=" not in line:
                        continue
                    k, v = [p.strip() for p in line.split("=", 1)]
                    v = v.strip('"')
                    if v == "(null)":
                        continue
                    if k == "kMDItemAcquisitionMake" and not make:
                        make = v
                    elif k == "kMDItemAcquisitionModel" and not model:
                        model = v
                    elif k == "kMDItemISOSpeed" and not iso:
                        try:
                            iso = int(float(v))
                        except ValueError:
                            pass
                    elif k == "kMDItemPixelWidth" and not width:
                        try:
                            width = int(float(v))
                        except ValueError:
                            pass
                    elif k == "kMDItemPixelHeight" and not height:
                        try:
                            height = int(float(v))
                        except ValueError:
                            pass
                    elif k == "kMDItemContentCreationDate" and not captured:
                        # Format: 2026-11-21 14:23:00 +0000
                        m = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", v)
                        if m:
                            captured, capture_text = _parse_exif_timestamp(m.group(1))
        except Exception:
            pass

    camera = f"{make} {model}".strip() if make and model and not model.lower().startswith(make.lower()) else (model or make or "unknown")
    return dict(
        make=make,
        model=model,
        camera=camera,
        captured=captured,
        capture_text=capture_text,
        iso=iso,
        orientation=orientation,
        width=width,
        height=height,
    )


def _match_camera_key(make: str, model: str, candidates: list[str]) -> bool:
    norm = f"{make} {model}".lower().strip()
    m_low = model.lower().strip()
    for c in candidates:
        cl = c.lower().strip()
        if not cl:
            continue
        if cl == m_low or cl == norm or (m_low and cl in norm):
            return True
    return False


def lookup_external_camera_profile(make: str, model: str, overrides_dir: Path | None) -> dict[str, Any] | None:
    """Searches downloaded/uploaded RawSpeed cameras.xml, RawTherapee camconst.json, and custom XMLs."""
    if overrides_dir is None or not overrides_dir.is_dir():
        return None
    xml_files = []
    custom_dir = overrides_dir / "custom"
    if custom_dir.is_dir():
        xml_files.extend(sorted(custom_dir.glob("*.xml")))
    if (overrides_dir / "cameras.xml").is_file():
        xml_files.append(overrides_dir / "cameras.xml")

    for xf in xml_files:
        try:
            tree = ET.parse(xf)
            for cam in tree.getroot().findall(".//Camera"):
                c_make = cam.attrib.get("make", "")
                c_model = cam.attrib.get("model", "")
                aliases = [c_model] + [a.text or "" for a in cam.findall("./Aliases/Alias")]
                if not _match_camera_key(make, model, aliases):
                    continue
                sensor = cam.find("./Sensor")
                black = int(sensor.attrib.get("black", "0")) if sensor is not None and sensor.attrib.get("black", "").isdigit() else 0
                white = int(sensor.attrib.get("white", "16383")) if sensor is not None and sensor.attrib.get("white", "").isdigit() else 16383
                cfa_el = cam.find("./CFA")
                cfa = "".join(
                    ((c.attrib.get("color") or c.text or " ")[0].upper())
                    for c in (cfa_el.findall("./Color") if cfa_el is not None else [])
                ).strip()
                crop_el = cam.find("./Crop")
                crop = None
                if crop_el is not None:
                    try:
                        crop = [int(crop_el.attrib.get(k, 0)) for k in ("x", "y", "width", "height")]
                    except Exception:
                        crop = None
                return dict(source=xf.name, black=black, white=white, cfa=cfa or "RGGB", crop=crop)
        except Exception:
            continue

    cc = overrides_dir / "camconst.json"
    json_files = list(sorted(custom_dir.glob("*.json"))) if custom_dir.is_dir() else []
    if cc.is_file():
        json_files.append(cc)
    for jf in json_files:
        try:
            raw_text = re.sub(r"//.*", "", jf.read_text(encoding="utf-8", errors="ignore"))
            data = json.loads(raw_text)
            for entry in data.get("camera_constants", []):
                mm = entry.get("make_model")
                cands = mm if isinstance(mm, list) else ([mm] if mm else [])
                if not _match_camera_key(make, model, cands):
                    continue
                ranges = entry.get("ranges", {})
                black = ranges.get("black", 0)
                if isinstance(black, list):
                    black = int(np.mean(black))
                elif isinstance(black, dict):
                    black = int(next(iter(black.values()), 0))
                white = ranges.get("white", 16383)
                if isinstance(white, list):
                    white = int(white[0])
                elif isinstance(white, dict):
                    white = int(next(iter(white.values()), 16383))
                return dict(
                    source=jf.name,
                    black=int(black or 0),
                    white=int(white or 16383),
                    cfa="RGGB",
                    dcraw_matrix=entry.get("dcraw_matrix"),
                )
        except Exception:
            continue
    return None


def _decode_bayer_with_profile(path: Path, profile: dict[str, Any] | None, exposure: float, half: bool) -> np.ndarray:
    import tifffile
    with tifffile.TiffFile(path) as tif:
        arr = None
        for page in tif.pages:
            if page.ndim >= 2 and min(page.shape[:2]) >= 512:
                candidate = page.asarray()
                if candidate.ndim == 2 or (candidate.ndim == 3 and candidate.shape[2] == 3 and candidate.shape[0] > 512):
                    arr = candidate
                    break
        if arr is None:
            raise ValueError("No full sensor image page in TIFF/RAW container")
    if arr.ndim == 3:
        out = arr.astype(np.float32)
        scale = 65535.0 if arr.dtype == np.uint16 else 255.0
        lin = np.clip(out / scale * exposure, 0.0, 1.0)
        rgb16 = np.uint16(np.round(np.power(lin, 1.0 / 2.2) * 65535.0))
    else:
        black = float(profile.get("black", 0) if profile else 0)
        white = float(profile.get("white", 16383 if arr.max() <= 16383 else 65535) if profile else (16383 if arr.max() <= 16383 else 65535))
        norm = np.clip((arr.astype(np.float32) - black) / max(white - black, 1.0), 0.0, 1.0)
        raw16 = np.uint16(np.round(norm * 65535.0))
        cfa = (profile or {}).get("cfa", "RGGB").upper()
        bayer_map = {
            "RGGB": cv2.COLOR_BAYER_BG2RGB,
            "BGGR": cv2.COLOR_BAYER_RG2RGB,
            "GRBG": cv2.COLOR_BAYER_GB2RGB,
            "GBRG": cv2.COLOR_BAYER_GR2RGB,
        }
        rgb = cv2.cvtColor(raw16, bayer_map.get(cfa, cv2.COLOR_BAYER_BG2RGB)).astype(np.float32) / 65535.0
        # Simple grey-world balance + display gamma fallback
        means = np.maximum(rgb.mean(axis=(0, 1)), 1e-5)
        gains = np.clip(means[1] / means, 0.5, 2.5)
        rgb = np.clip(rgb * gains * exposure, 0.0, 1.0)
        rgb16 = np.uint16(np.round(np.power(rgb, 1.0 / 2.2) * 65535.0))
    if half:
        rgb16 = cv2.resize(rgb16, (max(1, rgb16.shape[1] // 2), max(1, rgb16.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    return rgb16


def _apply_exif_orientation(rgb: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 3:
        return np.rot90(rgb, 2)
    if orientation == 6:
        return np.rot90(rgb, 3)
    if orientation == 8:
        return np.rot90(rgb, 1)
    return rgb


def decode_image_16bit(
    path: Path,
    half: bool = False,
    exposure: float = 1.0,
    gamma: tuple[float, float] = (2.222, 4.5),
    raw_decode_bin: Path | None = None,
    overrides_dir: Path | None = None,
) -> tuple[np.ndarray, str]:
    """Decodes ANY supported RAW or image into a uint16 sRGB/linear RGB array. Returns `(rgb16, decoder_used)`."""
    inject_override_site_packages(overrides_dir)
    suffix = path.suffix.lower()

    if suffix in IMAGE_EXTENSIONS:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            arr = np.asarray(im)
        if arr.dtype == np.uint8:
            rgb16 = arr.astype(np.uint16) * 257
        else:
            rgb16 = arr.astype(np.uint16)
        if exposure != 1.0:
            s = rgb16.astype(np.float32) / 65535.0
            lin = np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4))
            lin = lin * float(exposure)
            mx = lin.max(axis=-1)
            knee = 0.85
            room = 0.995 - knee
            mapped = knee + room * (1.0 - np.exp(-np.maximum(mx - knee, 0.0) / room))
            scale = np.where(mx > knee, mapped / np.maximum(mx, 1e-9), 1.0)
            lin = np.clip(lin * scale[..., None], 0.0, 1.0)
            out_s = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
            rgb16 = np.uint16(np.round(np.clip(out_s, 0.0, 1.0) * 65535.0))
        if half:
            rgb16 = cv2.resize(rgb16, (max(1, rgb16.shape[1] // 2), max(1, rgb16.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        return rgb16, "pillow"

    errors: list[str] = []

    # Layer 1: LibRaw / rawpy (with runtime-updatable override site-packages if installed)
    try:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            arr = raw.postprocess(
                use_camera_wb=True,
                use_auto_wb=False,
                no_auto_bright=True,
                output_bps=16,
                gamma=gamma,
                output_color=rawpy.ColorSpace.sRGB,
                half_size=half,
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                highlight_mode=rawpy.HighlightMode.Blend,
                bright=1.0,
                exp_shift=exposure,
                exp_preserve_highlights=0.0 if (gamma == (1, 1) or gamma == (1.0, 1.0) or exposure <= 1.05) else 1.0,
                median_filter_passes=0,
            )
        return arr, f"rawpy-{rawpy.__version__}"
    except Exception as exc:
        errors.append(f"rawpy: {exc}")

    # Layer 2: Apple macOS CoreImage CIRAWFilter helper
    decoder = find_raw_decode_bin(raw_decode_bin)
    if decoder is not None:
        try:
            with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tf:
                tmp_tif = Path(tf.name)
            try:
                cmd = [str(decoder), str(path), str(tmp_tif), "--exposure", f"{exposure:.4f}"]
                if half:
                    cmd.append("--half")
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if res.returncode == 0 and tmp_tif.is_file():
                    import tifffile
                    img = tifffile.imread(tmp_tif)
                    if img.ndim == 3 and img.shape[2] >= 3:
                        rgb = img[..., :3].astype(np.uint16)
                        if gamma == (1, 1):
                            # CIRAWFilter outputs sRGB-encoded uint16; convert back to linear
                            s = rgb.astype(np.float32) / 65535.0
                            lin = np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4))
                            rgb = np.uint16(np.round(np.clip(lin, 0.0, 1.0) * 65535.0))
                        return rgb, "apple-ciraw"
                errors.append(f"CIRAWFilter: {res.stderr.strip() or res.stdout.strip() or res.returncode}")
            finally:
                tmp_tif.unlink(missing_ok=True)
        except Exception as exc:
            errors.append(f"CIRAWFilter: {exc}")

    # Layer 3: External cameras.xml / camconst.json / custom XML profile + TIFF-EP sensor unpack
    meta = read_exif_metadata(path)
    profile = lookup_external_camera_profile(meta["make"], meta["model"], overrides_dir)
    if profile is not None:
        try:
            rgb16 = _decode_bayer_with_profile(path, profile, exposure, half)
            rgb16 = _apply_exif_orientation(rgb16, meta["orientation"])
            return rgb16, f"external-profile:{profile['source']}"
        except Exception as exc:
            errors.append(f"external-profile: {exc}")

    raise UnreadableRawError(
        str(path),
        meta["camera"],
        suffix,
        "; ".join(errors) or "Unbekanntes RAW-Format",
    )


def probe_file(
    path: Path,
    raw_decode_bin: Path | None = None,
    overrides_dir: Path | None = None,
) -> dict[str, Any]:
    """Quickly checks whether a RAW or standard image can be opened & decoded."""
    inject_override_site_packages(overrides_dir)
    meta = read_exif_metadata(path)
    suffix = path.suffix.lower()
    is_raw = suffix in RAW_EXTENSIONS
    size = path.stat().st_size if path.is_file() else 0
    readable = False
    decoder = ""
    err = None
    width, height = meta["width"], meta["height"]

    if not is_raw:
        try:
            with Image.open(path) as im:
                width, height = ImageOps.exif_transpose(im).size
            readable = width > 0 and height > 0
            decoder = "pillow"
        except Exception as exc:
            err = str(exc)
    else:
        try:
            import rawpy
            with rawpy.imread(str(path)) as raw:
                width = int(raw.sizes.width)
                height = int(raw.sizes.height)
            readable = width > 0 and height > 0
            decoder = f"rawpy-{rawpy.__version__}"
        except Exception as exc_rawpy:
            decoder_bin = find_raw_decode_bin(raw_decode_bin)
            if decoder_bin is not None:
                try:
                    res = subprocess.run([str(decoder_bin), str(path), "--probe"], capture_output=True, text=True, timeout=15)
                    if res.returncode == 0:
                        info = json.loads(res.stdout.strip().splitlines()[-1])
                        if info.get("readable"):
                            readable = True
                            decoder = "apple-ciraw"
                            width = width or int(info.get("width", 0))
                            height = height or int(info.get("height", 0))
                except Exception:
                    pass
            if not readable:
                profile = lookup_external_camera_profile(meta["make"], meta["model"], overrides_dir)
                if profile is not None:
                    try:
                        _decode_bayer_with_profile(path, profile, 1.0, True)
                        readable = True
                        decoder = f"external-profile:{profile['source']}"
                    except Exception:
                        pass
            if not readable:
                err = str(exc_rawpy)

    orient = "square" if width == height and width > 0 else ("landscape" if width > height else ("portrait" if height > width else "unknown"))
    return dict(
        path=str(path),
        name=path.name,
        ext=suffix,
        isRaw=is_raw,
        readable=readable,
        decoder=decoder,
        camera=meta["camera"],
        make=meta["make"],
        model=meta["model"],
        width=width,
        height=height,
        orientation=orient,
        captured=meta["captured"],
        captureText=meta["capture_text"],
        iso=meta["iso"],
        size=size,
        error=err,
    )
