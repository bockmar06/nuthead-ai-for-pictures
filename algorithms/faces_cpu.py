"""YuNet plus CPU-only MediaPipe model inference on aligned RAW or JPEG face crops."""
from pathlib import Path
import os
import tempfile
import threading
import zipfile
import cv2
import numpy as np
from lite_cpu import LiteCPU
from photo_core import focus, edge_steepness, choose_edit, tone

_EXTRACT_LOCK = threading.Lock()

# Landmark subset defined by MediaPipe's Apache-2.0 FaceBlendshapesGraph.
SUBSET = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66,
    67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144,
    145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173,
    176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284,
    285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332,
    334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386,
    387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473,
    474, 475, 476, 477,
]


def _extract_tflite_models(models_dir: Path, work_dir: Path | None = None):
    """Extracts `.tflite` files from `face_landmarker.task` into a writable user cache dir."""
    lm = models_dir / "face_landmarks_detector.tflite"
    bl = models_dir / "face_blendshapes.tflite"
    if lm.is_file() and bl.is_file():
        return lm, bl
    default_cache = Path.home() / "Library/Caches/Nuthead AI/photo-models"
    cache_dir = Path(work_dir) if work_dir else default_cache
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir()) / "nuthead-photo-models"
        cache_dir.mkdir(parents=True, exist_ok=True)
    lm_out = cache_dir / "face_landmarks_detector.tflite"
    bl_out = cache_dir / "face_blendshapes.tflite"
    with _EXTRACT_LOCK:
        if not (lm_out.is_file() and bl_out.is_file()):
            with zipfile.ZipFile(models_dir / "face_landmarker.task") as z:
                for name, dest in (
                    ("face_landmarks_detector.tflite", lm_out),
                    ("face_blendshapes.tflite", bl_out),
                ):
                    if dest.is_file():
                        continue
                    tmp = dest.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                    tmp.write_bytes(z.read(name))
                    tmp.replace(dest)
    return lm_out, bl_out


class FacesCPU:
    def __init__(self, models=None, work_dir=None):
        models = Path(models) if models else Path(__file__).resolve().parent / "models"
        lm_path, bl_path = _extract_tflite_models(models, Path(work_dir) if work_dir else None)
        self.landmarks = LiteCPU(lm_path)
        self.blends = LiteCPU(bl_path)
        self.detector = cv2.FaceDetectorYN.create(
            str(models / "face_detection_yunet_2023mar.onnx"), "", (1600, 1200), 0.82, 0.3, 100
        )

    def analyze(self, linear, camera_jpeg=False):
        H, W = linear.shape[:2]
        if camera_jpeg and max(H, W) > 7600:
            sc_u = 7600.0 / max(H, W)
            linear = cv2.resize(
                linear,
                (max(1, round(W * sc_u)), max(1, round(H * sc_u))),
                interpolation=cv2.INTER_AREA,
            )
            H, W = linear.shape[:2]
        ratio = min(1.0, 1600.0 / max(H, W, 1))
        w, h = max(1, round(W * ratio)), max(1, round(H * ratio))
        overview = cv2.resize(linear, (w, h), interpolation=cv2.INTER_AREA)
        edit = None if camera_jpeg else choose_edit(overview, [])
        small = overview if camera_jpeg else tone(overview, edit)
        self.detector.setInputSize((w, h))
        _, detected = self.detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        found = []
        candidates = [] if detected is None else sorted(detected, key=lambda d: float(d[-1]), reverse=True)
        candidates = [d for d in candidates if min(float(d[2]), float(d[3])) >= 25][:20]
        for det in candidates:
            x, y, bw, bh = map(float, det[:4])
            sx, sy = W / w, H / h
            x0 = max(0, int(x * sx))
            x1 = min(W, int((x + bw) * sx))
            y0 = max(0, int(y * sy))
            y1 = min(H, int((y + bh) * sy))
            if min(x1 - x0, y1 - y0) < 24:
                continue
            pad = int(max(bw * sx, bh * sy) * 0.5)
            px0 = max(0, x0 - pad)
            py0 = max(0, y0 - pad)
            px1 = min(W, x1 + pad)
            py1 = min(H, y1 + pad)
            region = linear[py0:py1, px0:px1] if camera_jpeg else tone(linear[py0:py1, px0:px1], edit)
            cx = (x + bw / 2.0) * sx - px0
            cy = (y + bh / 2.0) * sy - py0
            eyes = sorted(
                [np.array(det[4:6]) * [sx, sy], np.array(det[6:8]) * [sx, sy]],
                key=lambda e: e[0],
            )
            angle = float(np.degrees(np.arctan2(*(eyes[1] - eyes[0])[::-1])))
            side = max(bw * sx, bh * sy) * 1.5
            transform = cv2.getRotationMatrix2D((cx, cy), angle, 256.0 / max(side, 1.0))
            transform[:, 2] += [128.0 - cx, 128.0 - cy]
            aligned = cv2.warpAffine(
                region, transform, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            outputs = self.landmarks.run([aligned[None].astype(np.float32) / 255.0])
            confidence = float(outputs[1].ravel()[0])
            confidence = float(1.0 / (1.0 + np.exp(-np.clip(confidence, -60.0, 60.0))))
            face_crop = region[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
            if max(face_crop.shape[:2]) > 360:
                _sf = 360.0 / max(face_crop.shape[:2])
                face_crop = cv2.resize(face_crop, (max(16, round(face_crop.shape[1] * _sf)), max(16, round(face_crop.shape[0] * _sf))), interpolation=cv2.INTER_AREA)
            f = dict(
                box=[x0 / W, y0 / H, x1 / W, y1 / H],
                area=bw * bh / (w * h),
                confidence=float(det[-1]),
                landmark_confidence=confidence,
                focus=focus(face_crop),
                edge_steepness=edge_steepness(face_crop, is_face=True),
                eye_focus=None,
                blink=None,
                blink_min=None,
                look_down=None,
                ear_min=None,
                smile=None,
                frontal=None,
                landmarks=False,
            )
            if confidence >= 0.7:
                pts = outputs[0].reshape(-1, 3)[:, :2]
                inv = cv2.invertAffineTransform(transform)
                original = cv2.transform(pts[None], inv)[0]
                eye_scores = []
                eye_boxes = []
                for ids in ([33, 133, 159, 145], [362, 263, 386, 374]):
                    xy = original[list(ids)]
                    margin = max(4.0, float(np.ptp(xy[:, 0])) * 0.18)
                    lo = np.floor(xy.min(axis=0) - margin).astype(int)
                    hi = np.ceil(xy.max(axis=0) + margin).astype(int)
                    ey = region[
                        max(0, lo[1]) : min(len(region), hi[1]),
                        max(0, lo[0]) : min(region.shape[1], hi[0]),
                    ]
                    if min(ey.shape[:2]) >= 12:
                        eye_scores.append(focus(ey))
                    eye_boxes.append([
                        (int(lo[0]) + px0) / W,
                        (int(lo[1]) + py0) / H,
                        (int(hi[0]) + px0) / W,
                        (int(hi[1]) + py0) / H,
                    ])
                blend = self.blends.run([pts[SUBSET][None]])[0]
                left, right, nose = pts[33], pts[263], pts[1]
                mid = (left + right) / 2.0
                frontal = float(np.clip(1.0 - abs(nose[0] - mid[0]) / (abs(right[0] - left[0]) * 0.5 + 1e-6), 0.0, 1.0))
                ears = []
                for i0, i1, u0, d0, u1, d1 in ([33, 133, 159, 145, 158, 153], [263, 362, 386, 374, 385, 380]):
                    hor = float(np.linalg.norm(pts[i0] - pts[i1]))
                    ver = float(np.linalg.norm(pts[u0] - pts[d0]) + np.linalg.norm(pts[u1] - pts[d1]))
                    ears.append(ver / (2.0 * hor) if hor >= 1e-4 else 0.30)
                f.update(
                    landmarks=True,
                    eye_focus=min(eye_scores) if eye_scores else None,
                    eye_boxes=eye_boxes,
                    blink=float(max(blend[9], blend[10])),
                    blink_min=float(min(blend[9], blend[10])),
                    look_down=float(max(blend[11], blend[12])),
                    ear_min=float(min(ears)) if ears else None,
                    smile=float((blend[44] + blend[45]) / 2.0),
                    frontal=frontal,
                )
            found.append(f)
        largest = max((f["area"] for f in found), default=0.0)
        best_detail = max(
            (f["eye_focus"] if f["eye_focus"] is not None else f["focus"] for f in found if f["area"] >= largest * 0.18),
            default=0.0,
        )
        for f in found:
            detail = f["eye_focus"] if f["eye_focus"] is not None else f["focus"]
            f["primary"] = f["area"] >= largest * 0.18 and detail >= best_detail * 0.55
            f["subject_reason"] = (
                "Gesicht in der vergleichsweise scharfen Ebene"
                if f["primary"]
                else "klein oder deutlich außerhalb der scharfen Ebene"
            )
        return found
