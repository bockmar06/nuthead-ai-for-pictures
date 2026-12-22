"""RAW -> prepared basis -> LUTs straight from the bundled AutoLUT model -> finished picture.

Everything before the LUT is the existing pipeline (LibRaw decode, linear precondition/WB, upright, 80/20 exposure, skin WB,
per-layer highlight curves, toe, Vision matte). The basis parameters are measured on a 1000 px preview and the SAME function is
applied to the preview and to the full resolution, so the LUT sees exactly the state it is applied to.
Foreground and background get their own LUT: LUT_fg from alpha FG 1.0 / BG 0.20, LUT_bg from alpha BG 1.0 / FG 0.45,
out = m*LUT_fg + (1-m)*LUT_bg. If there is only one layer (no subject, or nothing but subject) one LUT of the whole image is used.
Denoise: SCUNet at full strength before the LUT if the noise VISIBLE in the finished picture reaches NOISE_LIMIT; after the LUT
real luminance grain is given back. No face ellipses/blobs anywhere."""
from __future__ import annotations

import subprocess
import tempfile
import time
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageCms

import reference_grade as rg
import rgb_matting as rm
from autolut_model import apply_cube, get_model
from raw_compat import RAW_EXTENSIONS

BG_IN_FG, FG_IN_BG = 0.20, 0.45          # context weight of the other layer in each LUT pass (user, 2026-12-22)
FG_MIN, FG_MAX = 0.015, 0.985            # outside: only one layer exists -> single LUT
# Visible luminance noise (mean L* sigma) of the finished picture; limits set by the user 2026-12-22
NOISE_LIMIT = 0.55                       # from here: SCUNet
GRAIN_DROP, GRAIN_MAX = 0.30, 0.50       # grain given back: at least 0.30 below the original noise, never above 0.50
# Sensor noise of the LibRaw decode, variance = a*ISO*signal + b*ISO^2, per channel (aR, bR, aG, bG, aB, bB).
# Measured 2026-12-21 as the lower envelope of 16 px blocks: 86 pictures ILCE-7M4, 10 pictures ILCE-7C.
SENSOR = {"ILCE-7M4": (9.71e-9, 3.58e-15, 1.070e-8, 2.15e-15, 1.613e-8, 1.77e-15),
          "ILCE-7C": (2.062e-8, 1.547e-14, 1.671e-8, 1.75e-15, 2.096e-8, 1.20e-15)}
ENVELOPE_REF = 5.0                       # _envelope_ratio of the measured cameras (median of 22 pictures, range 3.1 .. 8.2)
WORKERS = min(8, os.cpu_count() or 2)


def fit_basis(src: np.ndarray, fg: np.ndarray | None) -> dict[str, Any]:
    """Measures the version-b basis parameters step by step on the preview (same rules as rg._basis_b)."""
    u8 = np.uint8(np.round(src * 255.0)); out = src; lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    regs = rg._face_regions_a(u8, lab)
    ar = [r["box"][2] * r["box"][3] for r in regs]
    main = [r for r, a in zip(regs, ar) if a >= 0.25 * max(ar)]; areas = [a for a in ar if a >= 0.25 * max(ar)]
    P: dict[str, Any] = {"faces": len(main), "ops": []}
    l = lab[..., 0]
    if main:
        vals = np.array([np.median(l[r["ell"]]) for r in main]); o = np.argsort(vals); cw = np.cumsum(np.asarray(areas, float)[o])
        ev_fg = rg._ev_to_band(float(vals[o][int(np.searchsorted(cw, 0.5 * cw[-1]))]), rg.FACE_B_FG_FACE_T)
    elif fg is not None and float((fg > 0.65).mean()) > 0.02:
        ev_fg = rg._ev_to_band(float(np.median(l[fg > 0.65])), rg.FACE_B_FG_L_T)
    else:
        ev_fg = None
    bgm = (fg < 0.2) if fg is not None else np.ones(l.shape, bool)
    ev_bg = rg._ev_to_band(float(np.median(l[bgm])) if np.count_nonzero(bgm) > 500 else float(np.median(l)), rg.FACE_B_BG_L_T)
    ev = float(np.clip(ev_bg if ev_fg is None else 0.8 * ev_fg + 0.2 * ev_bg, *rg.FACE_B_BASIS_EV))
    P["ev"] = ev

    def add(op):
        nonlocal out, lab
        P["ops"].append(op); out = _apply_op(out, fg, op); lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    if abs(ev) > 0.03: add(("ev", ev, ev))
    if main:
        _, _, m = rg._skin_white_balance_b(out, lab, main)
        if m.get("wb") == 1: add(("wb", np.array(m["gains"], np.float32)))
    if fg is not None and ev_fg is not None:
        k, mx = rg.FACE_B_LAYER_RES, rg.FACE_B_LAYER_RES_MAX
        a, b = float(np.clip(k * (ev_fg - ev), -mx, mx)), float(np.clip(k * (ev_bg - ev), -mx, mx))
        if max(abs(a), abs(b)) > 0.03: add(("ev", a, b))
    _, _, m = rg._fgbg_highlight_curves_b(out, lab, main, fg)
    cur = {q: rg._pchip_lut([0.0, m[q]["knee"], m[q]["from"], 100.0], [0.0, m[q]["knee"], m[q]["to"], 99.0]) for q in ("fg", "bg") if q in m}
    if cur:
        if fg is None: c = cur.get("fg") or cur["bg"]; cur = {"fg": c, "bg": c}
        add(("hl", cur.get("fg"), cur.get("bg")))
    _, _, m = rg._basis_toe_b(out, lab)
    if m["toe"] >= 0.4: add(("toe", m["toe"]))
    P["preview"] = out
    return P


def _apply_op(x: np.ndarray, m: np.ndarray | None, op: tuple) -> np.ndarray:
    k = op[0]
    if k == "ev":
        return rg._gain_with_shoulder(x, op[1] if m is None or op[1] == op[2] else (m * op[1] + (1.0 - m) * op[2]).astype(np.float32))
    if k == "wb":
        return rg._linear_to_srgb(np.clip(rg._srgb_to_linear(np.clip(x, 0.0, 1.0)) * op[1][None, None, :], 0.0, 1.0)).astype(np.float32)
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB); l = lab[..., 0]
    if k == "hl":
        f = l if op[1] is None else np.interp(l, *op[1]).astype(np.float32)
        b = l if op[2] is None else np.interp(l, *op[2]).astype(np.float32)
        lab[..., 0] = f if m is None else m * f + (1.0 - m) * b
    else:
        l2 = l + op[1] * (l / (l + 1.5)) * np.clip(1.0 - l / 34.0, 0.0, 1.0) ** 2
        cg = np.clip(l2 / np.maximum(l, 0.5), 1.0, 1.35)
        lab[..., 0] = l2; lab[..., 1:] *= cg[..., None]
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)


def visible_noise(lin: np.ndarray, pp: dict[str, Any], ops: list, m: np.ndarray | None, cubes: list[np.ndarray], k: tuple, iso: float) -> float:
    """Mean L* noise the sensor leaves in the FINISHED picture, over the whole frame: camera noise model pushed through the same
    precondition, basis and LUT(s). Texture cannot be mistaken for noise, because nothing is measured from the picture detail."""
    mm = None if m is None else m[..., None]
    def L(x):
        y = rg.apply_linear_precondition(np.clip(x, 0.0, 1.0), pp)
        for op in ops: y = _apply_op(y, m, op)
        z = apply_cube(y, cubes[0]) if len(cubes) == 1 or mm is None else mm * apply_cube(y, cubes[0]) + (1.0 - mm) * apply_cube(y, cubes[1])
        return cv2.cvtColor(np.clip(z, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0]
    var = np.zeros(lin.shape[:2], np.float32)
    for c in range(3):
        sg = np.sqrt(k[2 * c] * iso * np.maximum(lin[..., c], 0.0) + k[2 * c + 1] * iso * iso).astype(np.float32)
        a, b = lin.copy(), lin.copy(); a[..., c] += sg; b[..., c] -= sg
        var += ((L(a) - L(b)) * 0.5) ** 2
    return float(np.sqrt(var).mean())


def network_denoise(img: np.ndarray, binary, model) -> np.ndarray:
    """SCUNet at full strength, no texture mixed back inside the tool."""
    h, w = img.shape[:2]
    with tempfile.TemporaryDirectory(prefix="nh_cden_") as t:
        a, b = Path(t) / "i", Path(t) / "o"
        np.ascontiguousarray(img, dtype="<u2").tofile(a)
        subprocess.run([str(binary), "--input", str(a), "--output", str(b), "--width", str(w), "--height", str(h), "--model", str(model),
                        "--strength", "1.0", "--texture-keep", "0.0"], check=True, capture_output=True, timeout=600)
        return np.fromfile(b, dtype="<u2").reshape(h, w, 3)


def _bands(h: int, fn, bh: int = 256) -> None:
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(lambda r0: fn(r0, min(h, r0 + bh)), range(0, h, bh)))


def _band_mask(m: np.ndarray, r0: int, r1: int, h: int, w: int) -> np.ndarray:
    mh, mw = m.shape
    gx, gy = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) / w * mw - 0.5, (np.arange(r0, r1, dtype=np.float32) + 0.5) / h * mh - 0.5)
    return cv2.remap(m, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _develop(lin: np.ndarray, pp: dict[str, Any] | None) -> np.ndarray:
    """Linear RAW -> toned sRGB. A JPEG/TIFF is already toned by the camera: the RAW stage would overcook it, so it is only encoded."""
    return rg._linear_to_srgb(np.clip(lin, 0.0, 1.0)).astype(np.float32) if pp is None else rg.apply_linear_precondition(lin, pp)


def grain_target(ni: float) -> float:
    return min(GRAIN_MAX, ni - GRAIN_DROP)


def _envelope_ratio(full: np.ndarray, k: tuple, iso: float) -> float:
    """Measured noise variance / model variance in the flattest blocks of the green channel (for cameras without a measured model)."""
    g = full[..., 1]; h, w = (g.shape[0] // 16) * 16, (g.shape[1] // 16) * 16
    b = g[:h, :w].reshape(h // 16, 16, w // 16, 16).transpose(0, 2, 1, 3).reshape(-1, 256)[::3].astype(np.float32) / 65535.0
    m = b.mean(1); ok = (m > 0.002) & (m < 0.6) & (b.max(1) < 0.98)
    if ok.sum() < 200:
        return ENVELOPE_REF
    return float(np.percentile(b[ok].var(1) / (k[2] * iso * m[ok] + k[3] * iso * iso), 5.0))


def sensor_model(camera: str, full: np.ndarray, iso: float) -> tuple:
    if camera in SENSOR or iso <= 0:
        return SENSOR.get(camera, SENSOR["ILCE-7M4"])
    s = float(np.clip(_envelope_ratio(full, SENSOR["ILCE-7M4"], iso) / ENVELOPE_REF, 0.15, 6.0))
    return tuple(v * s for v in SENSOR["ILCE-7M4"])


def save_jpg(path: Path, rgb_u8: np.ndarray, exif: dict[str, Any], quality: int = 96) -> None:
    ex = Image.Exif(); ex[274] = 1
    for tag, key in ((271, "make"), (272, "model"), (306, "capture_text"), (36867, "capture_text")):
        if exif.get(key): ex[tag] = exif[key]
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".jpg.tmp")
    Image.fromarray(rgb_u8).save(tmp, format="JPEG", quality=quality, subsampling=0, exif=ex,
                                 icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    tmp.replace(path)


def prepare(raw: Path, straighten: bool = True, raw_decode_bin=None, overrides_dir=None, vision_masks_bin=None) -> dict[str, Any]:
    """Decode, mask, basis and LUTs. Everything except denoising and the final render; may run ahead for the next picture."""
    T = time.perf_counter; t0 = T(); tm: dict[str, float] = {}
    raw = Path(raw); ex = rg.read_exif_metadata(raw)
    full = rg.develop_raw_linear_u16(raw, half=False, raw_decode_bin=raw_decode_bin, overrides_dir=overrides_dir)
    # a camera JPEG is already denoised by the camera, the sensor model does not apply to it
    is_raw = raw.suffix.lower() in RAW_EXTENSIONS; iso = float(ex.get("iso") or 0.0) if is_raw else 0.0
    sensor = sensor_model(str(ex.get("model")), full, iso)
    sc = min(1.0, 1000.0 / max(full.shape[:2]))
    small = lambda a: cv2.resize(a, (max(1, round(a.shape[1] * sc)), max(1, round(a.shape[0] * sc))), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535.0
    sl = small(full); pp = rg.fit_linear_precondition_params(sl) if is_raw else None; src = _develop(sl, pp)
    roll = rg.estimate_geocalib_roll_deg(np.uint8(np.round(src * 255.0))) if straighten else 0.0
    if abs(roll) >= 0.40:
        full = rg._rotate_and_inscribe_crop(full, roll); sl = small(full); src = _develop(sl, pp)
    h, w = full.shape[:2]; tm["decode"] = T() - t0; t = T()
    vl = cv2.cvtColor(src, cv2.COLOR_RGB2LAB); vl[..., 0] = np.power(np.clip(vl[..., 0] / 100.0, 0, 1), 0.78) * 100.0
    vis = np.uint8(np.clip(cv2.cvtColor(vl, cv2.COLOR_LAB2RGB) * 255.0, 0, 255))
    mb = rm.build_highres_masks(vis, vision_bin=vision_masks_bin)
    fg = np.clip(rg._color_tighten_matte(vis, mb["fg_matte"].astype(np.float32)), 0.0, 1.0)
    if fg.shape != src.shape[:2]: fg = cv2.resize(fg, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)
    share = float(fg.mean()); mask = fg if share > FG_MIN else None; dual = FG_MIN < share < FG_MAX
    tm["mask"] = T() - t; t = T()
    P = fit_basis(src, mask); prev = P["preview"]
    alphas = [fg + BG_IN_FG * (1.0 - fg), (1.0 - fg) + FG_IN_BG * fg] if dual else [None]
    cubes, lut_ms = get_model().predict(prev, alphas); tm["basis+lut"] = T() - t; t = T()
    base = np.empty((h, w, 3), np.uint16)

    def fb(r0, r1):
        x = _develop(full[r0:r1].astype(np.float32) / 65535.0, pp)
        m = None if mask is None else _band_mask(mask, r0, r1, h, w)
        for op in P["ops"]: x = _apply_op(x, m, op)
        base[r0:r1] = np.uint16(np.round(np.clip(x, 0, 1) * 65535.0))
    _bands(h, fb); del full
    # noise visible in the finished picture, not an ISO threshold
    ni = visible_noise(sl, pp, P["ops"], mask, cubes, sensor, iso) if iso > 0 else 0.0
    tm["basisFull"] = T() - t; tm["prepare"] = T() - t0
    return {"raw": raw, "exif": ex, "base": base, "fg": fg, "dual": dual, "cubes": cubes, "noise": ni, "sec": tm, "info": {
        "fgShare": round(share, 3), "dual": dual, "faces": P["faces"], "ev": round(P["ev"], 2), "iso": iso, "rollDeg": round(float(roll), 2),
        "exposure": round(float(pp["gain_e"]), 3) if pp else 1.0, "sceneMode": pp.get("scene_mode", "normal") if pp else "raster", "lutMs": round(lut_ms),
        "maskFallback": (str((mb.get("meta") or {}).get("fallback"))[:160] if (mb.get("meta") or {}).get("fallback") else None)}}


def finish(st: dict[str, Any], output_jpg: Path, output_tiff: Path | None = None, strength: float = 1.0, denoise_bin=None,
           denoise_model=None, progress_cb: Callable[[str], None] | None = None) -> dict[str, Any]:
    T = time.perf_counter; t0 = T(); tm = st["sec"]; base = st["base"]; ni = st["noise"]; h, w = base.shape[:2]
    noisy = None; keep = 0.0; s = float(np.clip(strength, 0.0, 1.0)); cubes, dual, fg = st["cubes"], st["dual"], st["fg"]
    if ni >= NOISE_LIMIT:
        if progress_cb: progress_cb("denoise")
        noisy, keep = base, grain_target(ni) / ni
        base = network_denoise(noisy, rg.find_photo_denoise_bin(denoise_bin), rg.find_photo_denoise_model(denoise_model))
    tm["denoise"] = T() - t0; t = T()
    if progress_cb: progress_cb("grade")
    out = np.empty((h, w, 3), np.uint8); out16 = None
    if output_tiff is not None:
        output_tiff.parent.mkdir(parents=True, exist_ok=True)
        out16 = tifffile.memmap(output_tiff, shape=(h, w, 3), dtype=np.uint16, photometric="rgb")
    lab = lambda y: cv2.cvtColor(np.clip(y, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)

    def fin(r0, r1):
        m = _band_mask(fg, r0, r1, h, w)[..., None] if dual else None

        def look(a):
            x = a[r0:r1].astype(np.float32) / 65535.0
            y = apply_cube(x, cubes[0]) if m is None else m * apply_cube(x, cubes[0]) + (1.0 - m) * apply_cube(x, cubes[1])
            return x + (y - x) * s if s < 1.0 else y
        y = look(base)
        if noisy is not None:                           # real grain comes back after the LUT, luminance only (no colour noise)
            q = lab(y); q[..., 0] = np.clip(q[..., 0] + keep * (lab(look(noisy))[..., 0] - q[..., 0]), 0.0, 100.0)
            y = cv2.cvtColor(q, cv2.COLOR_LAB2RGB)
        y = np.clip(y, 0.0, 1.0)
        out[r0:r1] = np.uint8(np.round(y * 255.0))
        if out16 is not None: out16[r0:r1] = np.uint16(np.round(y * 65535.0))
    _bands(h, fin)
    if out16 is not None: out16.flush()
    save_jpg(output_jpg, out, st["exif"]); tm["render"] = T() - t
    tm["total"] = tm["prepare"] + T() - t0
    return {"outputJpg": str(output_jpg), "outputTiff": str(output_tiff) if output_tiff else None, "pixels": [w, h], **st["info"],
            "visibleNoise": round(ni, 2), "denoised": noisy is not None, "grainLevel": round(keep * ni, 2),
            "elapsedSec": round(tm["total"], 2), "sec": {k: round(v, 2) for k, v in tm.items()}}


def grade(raw: Path, output_jpg: Path, output_tiff: Path | None = None, strength: float = 1.0, straighten: bool = True, raw_decode_bin=None,
          overrides_dir=None, vision_masks_bin=None, denoise_bin=None, denoise_model=None, progress_cb=None) -> dict[str, Any]:
    st = prepare(raw, straighten, raw_decode_bin, overrides_dir, vision_masks_bin)
    return finish(st, output_jpg, output_tiff, strength, denoise_bin, denoise_model, progress_cb)
