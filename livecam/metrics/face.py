"""Face pipeline for recording analysis: YuNet + upscaled-crop FaceMesh, mouth/eye series, liveness, blinks.

Full-body framing at 720p leaves the face 35–150 px tall; FaceMesh on the whole frame misses most of those.
YuNet finds the face on the full frame, FaceMesh then runs on a square crop of twice the box upscaled to 384
px. Ratios (mouth, eyes, non-rigid residual / inter-ocular distance) are scale invariant; landmarks are mapped
back to frame pixels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from livecam.metrics.assets import CvAssets

# FaceMesh landmark indices
UPPER_LIP, LOWER_LIP = 13, 14
EYE_L, EYE_R = 33, 263
FOREHEAD, CHIN = 10, 152
L_EYE_UP, L_EYE_DN, L_EYE_IN, L_EYE_OUT = 159, 145, 133, 33
R_EYE_UP, R_EYE_DN, R_EYE_IN, R_EYE_OUT = 386, 374, 362, 263
# upper face (eyes, brows, nose bridge, forehead) — everything except mouth and jaw
UPPER_FACE = np.array(sorted({
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 263, 249, 390, 373, 374, 380,
    381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334,
    296, 336, 285, 295, 282, 283, 276, 168, 6, 197, 195, 5, 4, 1, 10, 151, 9, 8,
}))

CROP_SIDE = 384  # FaceMesh input for the upscaled face crop
CROP_SCALE = 2.0  # crop side = 2 × the YuNet box
YUNET_SCORE = 0.6
YUNET_PER_LANDMARK_EXTENT = 1.14  # YuNet box side ≈ 1.14 × FaceMesh landmark extent (measured, p50)
REDETECT_EVERY = 25  # tracked samples between whole-frame YuNet re-detections
CROP_HOLD = 0.06  # keep the crop while its centre moves ≤ 6 % of the crop side (≈ 14 % of the face) …
CROP_HOLD_SCALE = 0.10  # … and its size changes ≤ 10 %
FALLBACK_SIZE = (960, 540)  # whole-frame FaceMesh when YuNet misses (large faces)
BLINK_CLOSED_FRACTION = 0.55  # eye openness below 55 % of its median = closed


@dataclass(frozen=True)
class FaceObs:
    """One detected face: 478 FaceMesh landmarks in frame pixels and the YuNet row (box, 5 points, score)."""

    landmarks: np.ndarray
    det: np.ndarray | None

    @property
    def face_height(self) -> float:
        return float(np.linalg.norm(self.landmarks[FOREHEAD] - self.landmarks[CHIN])) + 1e-6

    @property
    def mouth_open(self) -> float:
        p = self.landmarks
        return float(np.linalg.norm(p[UPPER_LIP] - p[LOWER_LIP])) / self.face_height

    @property
    def eye_open(self) -> float:
        p = self.landmarks
        el = np.linalg.norm(p[L_EYE_UP] - p[L_EYE_DN]) / (np.linalg.norm(p[L_EYE_IN] - p[L_EYE_OUT]) + 1e-6)
        er = np.linalg.norm(p[R_EYE_UP] - p[R_EYE_DN]) / (np.linalg.norm(p[R_EYE_IN] - p[R_EYE_OUT]) + 1e-6)
        return float((el + er) / 2.0)

    def square_crop_box(self, scale: float = 1.3) -> tuple[int, int, int, int]:
        """Square box (x0, y0, x1, y1) around the landmark extent, `scale` × its larger side."""
        (x0, y0), (x1, y1) = self.landmarks.min(axis=0), self.landmarks.max(axis=0)
        side = max(x1 - x0, y1 - y0) * scale
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        return (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))


class FaceTracker:
    """Largest face per frame (BGR input). Not thread safe; one instance per analysis.

    `track=True` (default): after a detection, the next crop is placed from the previous FaceMesh landmarks
    (MediaPipe-style tracking), so YuNet runs only to (re)acquire the face and every `REDETECT_EVERY` samples;
    the crop follows the face smoothly instead of jittering with each YuNet box. `track=False` runs YuNet on
    every sample (the simulator's calibration path)."""

    def __init__(self, assets: CvAssets, width: int, height: int, *, det_score: float = YUNET_SCORE,
                 track: bool = True) -> None:
        import cv2
        from mediapipe.tasks.python import BaseOptions, vision

        self._cv2 = cv2
        self._size = (width, height)
        self._det = cv2.FaceDetectorYN.create(str(assets.yunet), "", (width, height), det_score)
        self._roi_det = cv2.FaceDetectorYN.create(str(assets.yunet), "", (320, 320), det_score)
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(assets.face_landmarker)), num_faces=1
        )
        self._mesh: Any = vision.FaceLandmarker.create_from_options(opts)
        self._track = track
        self._prev: np.ndarray | None = None
        self._crop: tuple[float, float, float] | None = None  # (cx, cy, side) in frame pixels
        self._since_detect = 0

    def close(self) -> None:
        self._mesh.close()

    def __enter__(self) -> FaceTracker:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _mesh_points(self, rgb: np.ndarray) -> np.ndarray | None:
        import mediapipe as mp

        res = self._mesh.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.face_landmarks:
            return None
        return np.array([[q.x, q.y] for q in res.face_landmarks[0]], dtype=np.float64)

    def detect_box(self, bgr: np.ndarray) -> np.ndarray | None:
        """Largest YuNet face row on the whole frame (15 floats: box, 5 points, score) or None."""
        h, w = bgr.shape[:2]
        if (w, h) != self._size:
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._det.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        return np.asarray(max(faces, key=lambda r: float(r[2] * r[3])), dtype=np.float32)

    def detect_near(self, bgr: np.ndarray, obs: FaceObs) -> np.ndarray | None:
        """YuNet row of the face around `obs` (square region of 3 × the landmark extent), frame pixels."""
        h, w = bgr.shape[:2]
        (lx0, ly0), (lx1, ly1) = obs.landmarks.min(axis=0), obs.landmarks.max(axis=0)
        side = int(min(min(w, h), max(96.0, 3.0 * max(lx1 - lx0, ly1 - ly0))))
        x0 = int(np.clip((lx0 + lx1) / 2 - side / 2, 0, w - side))
        y0 = int(np.clip((ly0 + ly1) / 2 - side / 2, 0, h - side))
        self._roi_det.setInputSize((side, side))
        _, faces = self._roi_det.detect(np.ascontiguousarray(bgr[y0:y0 + side, x0:x0 + side]))
        if faces is None or len(faces) == 0:
            return None
        row = np.asarray(max(faces, key=lambda r: float(r[2] * r[3])), dtype=np.float32).copy()
        row[0:14:2] += x0
        row[1:14:2] += y0
        return row

    def _mesh_in_box(self, bgr: np.ndarray, cx: float, cy: float, side: float) -> np.ndarray | None:
        cv2 = self._cv2
        h, w = bgr.shape[:2]
        s = int(side)
        x0, y0 = max(0, int(cx) - s // 2), max(0, int(cy) - s // 2)
        x1, y1 = min(w, x0 + s), min(h, y0 + s)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        crop = cv2.resize(bgr[y0:y1, x0:x1], (CROP_SIDE, CROP_SIDE), interpolation=cv2.INTER_CUBIC)
        pts = self._mesh_points(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if pts is not None:
            pts[:, 0] = x0 + pts[:, 0] * (x1 - x0)
            pts[:, 1] = y0 + pts[:, 1] * (y1 - y0)
        return pts

    def __call__(self, bgr: np.ndarray) -> FaceObs | None:
        obs = self._observe(bgr)
        self._prev = obs.landmarks if obs is not None else None
        if obs is None:
            self._crop = None
        return obs

    def _hold(self, crop: tuple[float, float, float]) -> tuple[float, float, float]:
        """Keep the current crop while the wanted one stays inside the hysteresis band: a still or calmly
        moving face is meshed on an identical crop, so crop placement adds no non-rigid noise."""
        cur = self._crop
        if cur is not None:
            cx, cy, side = crop
            if (abs(cx - cur[0]) <= CROP_HOLD * cur[2] and abs(cy - cur[1]) <= CROP_HOLD * cur[2]
                    and abs(side / cur[2] - 1.0) <= CROP_HOLD_SCALE):
                return cur
        self._crop = crop
        return crop

    def _same_face(self, box: tuple[float, float, float]) -> tuple[float, float, float] | None:
        """On a periodic re-detection, keep the tracked crop when YuNet finds the same face inside it
        (YuNet's box centre sits a few % off the landmark centre; re-centring every 2 s would step the mouth
        series)."""
        cur = self._crop
        if cur is None:
            return None
        cx, cy, side = box
        near = abs(cx - cur[0]) <= 0.25 * cur[2] and abs(cy - cur[1]) <= 0.25 * cur[2]
        return cur if near and 0.8 <= side / cur[2] <= 1.25 else None

    def _observe(self, bgr: np.ndarray) -> FaceObs | None:
        cv2 = self._cv2
        h, w = bgr.shape[:2]
        tracking = self._track and self._prev is not None
        det: np.ndarray | None = None
        if tracking and self._since_detect >= REDETECT_EVERY:
            # periodic whole-frame check: re-acquire only if YuNet sees the face somewhere else
            self._since_detect = 0
            det = self.detect_box(bgr)
            if det is not None and self._same_face(_yunet_crop(det)) is None:
                tracking = False
        if tracking and self._prev is not None:
            self._since_detect += 1
            (lx0, ly0), (lx1, ly1) = self._prev.min(axis=0), self._prev.max(axis=0)
            side = CROP_SCALE * YUNET_PER_LANDMARK_EXTENT * max(lx1 - lx0, ly1 - ly0)
            pts = self._mesh_in_box(bgr, *self._hold(((lx0 + lx1) / 2, (ly0 + ly1) / 2, side)))
            if pts is not None:
                return FaceObs(landmarks=pts, det=det)
            self._crop = None  # lost in the tracked crop: re-acquire with YuNet
        self._since_detect = 0
        if det is None:
            det = self.detect_box(bgr)
        if det is not None:
            box = _yunet_crop(det)
            pts = self._mesh_in_box(bgr, *(self._hold(box) if self._track else box))
            if pts is not None:
                return FaceObs(landmarks=pts, det=det)
        # fallback: FaceMesh on the whole frame (large faces YuNet occasionally misses)
        small = cv2.cvtColor(cv2.resize(bgr, FALLBACK_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        pts = self._mesh_points(small)
        if pts is None:
            return None
        pts[:, 0] *= w
        pts[:, 1] *= h
        return FaceObs(landmarks=pts, det=det)


def _yunet_crop(det: np.ndarray) -> tuple[float, float, float]:
    """(cx, cy, side) of the FaceMesh crop for a YuNet row: 2 × the box, centred on it."""
    x, y, bw, bh = (float(v) for v in det[:4])
    return (x + bw / 2, y + bh / 2, max(bw, bh) * CROP_SCALE)


def similarity_residual(src: np.ndarray, dst: np.ndarray) -> float:
    """Mean distance left after the least-squares 2D similarity (rotation, uniform scale, translation) src →
    dst."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    s, d = src - ms, dst - md
    den = float((s**2).sum())
    if den <= 1e-12:
        return float(np.linalg.norm(d, axis=1).mean())
    a = float((s * d).sum()) / den
    b = float((s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum()) / den
    pred = np.stack([a * s[:, 0] - b * s[:, 1], b * s[:, 0] + a * s[:, 1]], axis=1)
    return float(np.linalg.norm(pred - d, axis=1).mean())


def nonrigid_series(landmarks: list[np.ndarray | None]) -> np.ndarray:
    """Per-step non-rigid motion of the upper face between consecutive samples: residual after the best
    similarity transform, normalised by inter-ocular distance (mouth and jaw excluded). A photo with zoom/pan
    sway or a puppet that only moves the mouth leaves ≈ detector noise; a living face (brows, lids, cheeks)
    leaves more."""
    out = np.full(max(0, len(landmarks) - 1), np.nan)
    for i, (a, b) in enumerate(zip(landmarks, landmarks[1:], strict=False)):
        if a is None or b is None:
            continue
        iod = float(np.linalg.norm(b[EYE_L] - b[EYE_R])) + 1e-6
        out[i] = similarity_residual(a[UPPER_FACE], b[UPPER_FACE]) / iod
    return out


def blink_count(eye_open: np.ndarray) -> int:
    """Blinks = eye openness dropping below 55 % of its median (works at ≈ 12 fps sampling; frames without a
    face are skipped)."""
    e = eye_open[np.isfinite(eye_open)]
    if len(e) < 20:
        return 0
    closed = e < BLINK_CLOSED_FRACTION * float(np.median(e))
    return int(np.sum(closed[1:] & ~closed[:-1]))
