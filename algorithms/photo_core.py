"""Pure local photo scoring and tone functions. No source mutation or network I/O."""
import cv2
import numpy as np

VERSION = "photo-1.0.0"


def srgb(linear):
    x = np.maximum(linear, 0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def luminance(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def preview(rgb, edge=1600):
    h, w = rgb.shape[:2]
    scale = min(1.0, edge / max(h, w, 1))
    small = cv2.resize(
        rgb,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return np.uint8(np.clip(srgb(small), 0, 1) * 255 + 0.5)


def focus(rgb):
    """Noise-corrected multiscale detail proxy, NOT a calibrated probability."""
    if min(rgb.shape[:2]) < 12:
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    sm = cv2.GaussianBlur(gray, (0, 0), 0.7)
    high = gray - sm
    noise = float(np.median(np.abs(high - np.median(high))) * 1.4826)
    contrast = float(np.percentile(gray, 99) - np.percentile(gray, 1))
    if contrast < 0.025:
        return 0.0
    dx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt(dx * dx + dy * dy)
    detail = max(0.0, float(np.percentile(grad, 98)) - noise * 0.5)
    return float(detail / (contrast + 0.05))


def edge_steepness(rgb, is_face=True):
    """Scale- and contrast-invariant noise-cleaned edge steepness ratio (grad(0.5)/grad(2.8))."""
    if min(rgb.shape[:2]) < 16:
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 0.7)
    sigma_n = float(np.median(np.abs(hp - np.median(hp))) * 1.4826)
    g_u8 = np.clip(gray * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h_nlm = max(2.0, min(14.0, sigma_n * 255.0 * 1.15))
    clean = cv2.fastNlMeansDenoising(
        g_u8, None, h=h_nlm, templateWindowSize=5, searchWindowSize=11
    ).astype(np.float32) / 255.0

    def _gmag(img, sig):
        b = cv2.GaussianBlur(img, (0, 0), sig) if sig > 0 else img
        dx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        dy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        return np.sqrt(dx * dx + dy * dy)

    g0 = _gmag(clean, 0.5)
    g2 = _gmag(clean, 2.8)
    if is_face:
        thr = max(0.008, float(np.percentile(g2, 95)))
        m = g2 >= thr
        if int(m.sum()) < 8:
            return 0.0
    else:
        thr0 = max(0.015, float(np.percentile(g0, 98.5)))
        m = (g0 >= thr0) & (g2 >= 0.006)
        if int(m.sum()) < 25:
            return 0.0
    return float(np.median(g0[m] / (g2[m] + 1e-4)))


def fingerprint(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dct = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].ravel()[1:]
    bits = (dct > np.median(dct)).astype(int)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    hist /= max(1.0, float(hist.sum()))
    scale = min(1.0, 640.0 / max(gray.shape))
    g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    kp, desc = cv2.ORB_create(nfeatures=400).detectAndCompute(g, None)
    return dict(
        hash="".join(str(b) for b in bits),
        hist=hist.tolist(),
        keypoints=[[k.pt[0] / g.shape[1], k.pt[1] / g.shape[0]] for k in kp],
        descriptors=desc.tobytes().hex() if desc is not None else "",
    )


def similar(a, b, seconds=35):
    # Missing capture time never silently substitutes filesystem copy time.
    if a.get("captured") is None or b.get("captured") is None:
        return False
    if a.get("camera") != b.get("camera"):
        return False
    dt = abs(a["captured"] - b["captured"])
    if dt > seconds:
        return False
    if a.get("orientation") != b.get("orientation"):
        return False
    h = sum(x != y for x, y in zip(a["fingerprint"]["hash"], b["fingerprint"]["hash"]))
    dist = np.abs(np.array(a["fingerprint"]["hist"]) - np.array(b["fingerprint"]["hist"])).sum() / 2.0
    if h <= 14 and dist < 0.26:
        return True
    if dt <= 6.0 and h <= 36 and dist < 0.28:
        return True
    if dt <= 12.0 and h <= 26 and dist < 0.34:
        return True
    if h > 30:
        return False
    fa, fb = a["fingerprint"], b["fingerprint"]
    if not fa.get("descriptors") or not fb.get("descriptors"):
        return False
    da = np.frombuffer(bytes.fromhex(fa["descriptors"]), np.uint8).reshape(-1, 32)
    db = np.frombuffer(bytes.fromhex(fb["descriptors"]), np.uint8).reshape(-1, 32)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(matches) < 18:
        return False
    pa = np.array([fa["keypoints"][m.queryIdx] for m in matches], np.float32)
    pb = np.array([fb["keypoints"][m.trainIdx] for m in matches], np.float32)
    matrix, inliers = cv2.estimateAffinePartial2D(
        pa, pb, method=cv2.RANSAC, ransacReprojThreshold=0.018, maxIters=1000
    )
    if matrix is None or inliers.mean() < 0.45:
        return False
    scale = float(np.sqrt(matrix[0, 0] ** 2 + matrix[0, 1] ** 2))
    rotation = abs(float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))))
    selected = pa[inliers.ravel().astype(bool)]
    coverage = float(cv2.contourArea(cv2.convexHull(selected)))
    return 0.82 < scale < 1.22 and rotation < 10.0 and np.linalg.norm(matrix[:, 2]) < 0.32 and coverage > 0.05


def group_and_select(
    records,
    group_bursts=True,
    min_focus=0.0,
    drop_blinks=True,
    lang="de",
    min_steepness_face=0.0,
    min_steepness_scene=0.0,
    burst_keep_count=1,
):
    """Groups similar burst shots and applies sharpness/blink culling rules."""
    en = str(lang or "de").lower().startswith("en")
    msg_blurry = "Dropped (blurry)" if en else "Aussortiert (unscharf)"
    msg_blink = "Dropped (eyes closed)" if en else "Aussortiert (Augen geschlossen)"
    msg_single = "Kept single shot" if en else "Einzelbild behalten"
    msg_best = "Best rated in burst" if en else "Beste Bewertung der ähnlichen Serie"
    msg_alt = "Burst alternative" if en else "Alternative derselben Serie"

    def _is_blurry(r):
        if min_focus <= 0.0 and min_steepness_face <= 0.0 and min_steepness_scene <= 0.0:
            return False
        has_faces = (r.get("main_faces") or 0) > 0
        eff_min = min_focus if has_faces else (min_focus * 0.85)
        if min_focus > 0.0 and (r.get("focus") or 0.0) < eff_min:
            return True
        stp = r.get("edge_steepness")
        if stp is not None:
            eff_stp = min_steepness_face if has_faces else min_steepness_scene
            if eff_stp > 0.0 and float(stp) < eff_stp:
                return True
        return False

    def _is_blink(r):
        if not drop_blinks or (r.get("main_faces") or 0) <= 0:
            return False
        bmx = float(r.get("blink") or 0.0)
        bmn = r.get("blink_min")
        if bmn is None:
            return bmx > 0.78
        bmn_f = float(bmn)
        emn_f = float(r.get("ear_min") if r.get("ear_min") is not None else 0.25)
        lkd_f = float(r.get("look_down") or 0.0)
        return (
            (bmn_f > 0.45 and emn_f < 0.16 and lkd_f < 0.50)
            or (bmn_f > 0.76)
            or (bmx > 0.82 and bmn_f > 0.55 and lkd_f < 0.65)
            or (bmx > 0.78 and bmn_f > 0.45 and emn_f < 0.045)
        )

    if not group_bursts:
        for i, r in enumerate(sorted(records, key=lambda a: (a.get("captured") if a.get("captured") is not None else float("inf"), a["id"]))):
            r["group"] = i + 1
            r["group_size"] = 1
            blurry = _is_blurry(r)
            blink_bad = _is_blink(r)
            r["selected"] = not blurry and not blink_bad
            if blurry:
                r["cullTag"] = "blurry"
                r["reason"] = msg_blurry
            elif blink_bad:
                r["cullTag"] = "blink"
                r["reason"] = msg_blink
            else:
                r["cullTag"] = "kept_single"
                r["reason"] = msg_single
            r["review"] = bool(r.get("review"))
        return records

    keep_n = max(1, int(burst_keep_count or 1))
    groups = []
    for r in sorted(records, key=lambda a: (a.get("captured") if a.get("captured") is not None else float("inf"), a["id"])):
        match = None
        for g in reversed(groups[-20:]):
            if similar(r, g[-1]) or similar(r, g[0]):
                match = g
                break
        if match is None:
            groups.append([r])
        else:
            match.append(r)

    for i, g in enumerate(groups):
        ordered = sorted(g, key=lambda r: (r["score"], r["id"]), reverse=True)
        viable = [r for r in ordered if not _is_blurry(r) and not _is_blink(r)]
        if len(viable) >= 2 and any(float(r.get("blink") or 0.0) <= 0.35 for r in viable):
            open_eye = [r for r in viable if float(r.get("blink") or 0.0) <= 0.42]
            closed_or_half = [r for r in viable if float(r.get("blink") or 0.0) > 0.42]
            ranked = open_eye + closed_or_half
        else:
            ranked = viable
        winners = set(id(r) for r in ranked[:keep_n])
        for r in g:
            r["group"] = i + 1
            r["group_size"] = len(g)
            if id(r) in winners:
                r["selected"] = True
                r["cullTag"] = "kept_single" if len(g) == 1 else "kept_best"
                r["reason"] = msg_single if len(g) == 1 else msg_best
            elif _is_blurry(r):
                r["selected"] = False
                r["cullTag"] = "blurry"
                r["reason"] = msg_blurry
            elif _is_blink(r):
                r["selected"] = False
                r["cullTag"] = "blink"
                r["reason"] = msg_blink
            else:
                r["selected"] = False
                r["cullTag"] = "burst_dup"
                r["reason"] = msg_alt
            r["review"] = bool(r.get("review")) or (len(viable) > 1 and abs(viable[0]["score"] - viable[1]["score"]) < 0.04)
    return records


def wb_correction(linear, blend=0.35):
    p = linear.reshape(-1, 3)[:: max(1, linear.size // 3 // 100000)]
    y = luminance(p)
    mx = p.max(axis=1)
    mn = p.min(axis=1)
    mask = (y > 0.08) & (y < 0.65) & ((mx - mn) / (mx + 1e-6) < 0.12)
    if mask.sum() < max(100, len(p) * 0.01):
        return [1.0, 1.0, 1.0]
    neutral = np.median(p[mask], axis=0)
    gain = neutral.mean() / np.maximum(neutral, 1e-5)
    return np.power(np.clip(gain, 0.82, 1.22), blend).tolist()


def choose_edit(linear, faces, wb_mix=0.35):
    gains = wb_correction(linear, wb_mix)
    y = luminance(linear * np.array(gains, dtype=np.float32))
    values = []
    h, w = y.shape
    for f in faces:
        if not f.get("primary"):
            continue
        x0, y0, x1, y1 = f["box"]
        crop = y[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]
        if crop.size:
            values.append(float(np.percentile(crop, 55)))
    base = float(np.median(values)) if values else float(np.percentile(y, 60))
    target = 0.30 if values else 0.22
    ev = float(np.clip(np.log2(target / max(0.002, base)), -1.5, 5.0))
    return dict(
        exposure_ev=ev,
        wb_gains=gains,
        wb_mix=wb_mix,
        shoulder=0.65,
        shadow_lock=0.0,
        shadow_transition=0.0,
        face_target=target,
        denoise="off",
    )


def tone(linear, edit):
    rgb = np.maximum(linear, 0).astype(np.float32) * np.array(edit["wb_gains"], np.float32)
    rgb *= 2.0 ** edit["exposure_ev"]
    mx = rgb.max(axis=-1)
    knee = edit["shoulder"]
    room = 0.995 - knee
    mapped = knee + room * (1.0 - np.exp(-np.maximum(mx - knee, 0.0) / room))
    scale = np.where(mx > knee, mapped / np.maximum(mx, 1e-9), 1.0)
    rgb *= scale[..., None]
    return np.uint8(np.clip(srgb(rgb), 0, 1) * 255 + 0.5)


def denoise_rgb(rgb, edit):
    """Conservative, non-neural chroma cleanup + mild luminance NLM."""
    if edit.get("denoise") != "chroma-guided-nlm":
        return rgb
    result = np.empty_like(rgb)
    height, width = rgb.shape[:2]
    halo = 24
    has_guided = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter")
    for y in range(0, height, 768):
        for x in range(0, width, 768):
            y0 = max(0, y - halo)
            x0 = max(0, x - halo)
            y1 = min(height, y + 768 + halo)
            x1 = min(width, x + 768 + halo)
            lab = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            if has_guided:
                guide = cv2.GaussianBlur(l, (0, 0), 1).astype(np.float32)
                a = cv2.ximgproc.guidedFilter(guide, cv2.medianBlur(a, 5), 4, 50)
                b = cv2.ximgproc.guidedFilter(guide, cv2.medianBlur(b, 5), 4, 50)
            else:
                a = cv2.bilateralFilter(cv2.medianBlur(a, 3), 5, 25, 25)
                b = cv2.bilateralFilter(cv2.medianBlur(b, 3), 5, 25, 25)
            l = cv2.fastNlMeansDenoising(l, None, float(edit.get("denoise_luma", 3)), 7, 21)
            clean = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
            h = min(768, height - y)
            w = min(768, width - x)
            result[y : y + h, x : x + w] = clean[y - y0 : y - y0 + h, x - x0 : x - x0 + w]
    return result
