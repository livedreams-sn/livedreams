"""Full-body framing check with MediaPipe Pose Landmarker (owner requirement: the companion is always visible
in full body; head-only / face-crop output is rejected).

A frame counts as full body when the head (nose or an eye), both shoulders, both hips and at least one knee
are visible (visibility ≥ 0.5) and inside the frame. One knee, not both: lying on the side or stomach the far
knee is hidden behind the near leg (MediaPipe visibility 0.2–0.4) although the whole body is in view; with
"both knees" honest full-body clips scored 0.64–0.82, with "≥ 1 knee" 0.98–1.00, while a medium shot cut at
the thighs and every head-only clip still score ≤ 0.42 / 0.00 (calibration on the w9101/w9102 runs).
The person's height is the bounding box of the pose segmentation mask (falls back to the visible landmarks
plus a head margin) relative to the frame height; it is ≈ 1.0 for a close-up, so it only complements the
rate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from livecam.metrics.assets import CvAssets

NOSE, L_EYE, R_EYE = 0, 2, 5
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
HEAD = (NOSE, L_EYE, R_EYE)
TORSO = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
KNEES = (L_KNEE, R_KNEE)
BODY = TORSO + KNEES
MIN_KNEES = 1
MIN_VISIBILITY = 0.5
# MediaPipe hallucinates/extrapolates knees near the bottom border (y ~ 0.98-1.0) on thigh-up crops and
# close-ups with moderate visibility (~0.5-0.6); requiring higher visibility, a bottom margin, and a minimum
# shoulder-to-knee span rejects those crops without hurting true full-body standing/kneeling/lying shots.
KNEE_MIN_VISIBILITY = 0.65
KNEE_MAX_Y = 0.96
MIN_TORSO_KNEE_SPAN = 0.22
HEAD_OCCLUDED_SHOULDER_MIN_Y = 0.08
MASK_THRESHOLD = 0.5
FRAME_MARGIN = 0.0  # landmark must lie inside [margin, 1 − margin] of the frame


@dataclass(frozen=True)
class BodyObs:
    landmarks: np.ndarray  # (33, 4): x, y (normalised), z, visibility
    full_body: bool
    height_ratio: float  # person bbox height / frame height


def is_full_body(
    landmarks: np.ndarray,
    *,
    min_visibility: float = MIN_VISIBILITY,
    margin: float = FRAME_MARGIN,
    min_knees: int = MIN_KNEES,
    knee_min_visibility: float = KNEE_MIN_VISIBILITY,
    knee_max_y: float = KNEE_MAX_Y,
    min_torso_knee_span: float = MIN_TORSO_KNEE_SPAN,
    allow_head_occluded: bool = False,
) -> bool:
    """Head (nose or an eye) + both shoulders + both hips + `min_knees` knees visible and inside the frame.

    When `allow_head_occluded` is True (e.g. pulling a top/dress off over the head), the head check is
    satisfied if both shoulders sit cleanly below the top edge (`y >= HEAD_OCCLUDED_SHOULDER_MIN_Y`).
    """

    def ok(i: int, *, vis_min: float = min_visibility, max_y: float = 1.0 - margin) -> bool:
        x, y, _, vis = landmarks[i]
        return bool(vis >= vis_min and margin <= x <= 1.0 - margin and margin <= y <= max_y)

    if not all(ok(i) for i in TORSO):
        return False
    head_ok = any(ok(i) for i in HEAD)
    if not head_ok:
        if not allow_head_occluded:
            return False
        sh_min_y = min(float(landmarks[L_SHOULDER, 1]), float(landmarks[R_SHOULDER, 1]))
        if sh_min_y < HEAD_OCCLUDED_SHOULDER_MIN_Y:
            return False

    sx = 0.5 * (float(landmarks[L_SHOULDER, 0]) + float(landmarks[R_SHOULDER, 0]))
    sy = 0.5 * (float(landmarks[L_SHOULDER, 1]) + float(landmarks[R_SHOULDER, 1]))
    y_cap = min(1.0 - margin, knee_max_y)
    knee_vis = max(min_visibility, knee_min_visibility)
    knees_ok = 0
    for k in KNEES:
        if not ok(k, vis_min=knee_vis, max_y=y_cap):
            continue
        kx, ky = float(landmarks[k, 0]), float(landmarks[k, 1])
        if math.hypot(kx - sx, ky - sy) >= min_torso_knee_span:
            knees_ok += 1
    return knees_ok >= min_knees


def landmark_height_ratio(landmarks: np.ndarray, *, min_visibility: float = MIN_VISIBILITY) -> float:
    """Visible-landmark extent, extended above the eyes by the eye–shoulder distance × 0.6 for the top of the
    head."""
    vis = landmarks[:, 3] >= min_visibility
    if not vis.any():
        return 0.0
    ys = landmarks[vis, 1]
    top, bottom = float(ys.min()), float(ys.max())
    if vis[[L_EYE, R_EYE, L_SHOULDER, R_SHOULDER]].all():
        eye_y = float(landmarks[[L_EYE, R_EYE], 1].mean())
        sh_y = float(landmarks[[L_SHOULDER, R_SHOULDER], 1].mean())
        top = min(top, eye_y - 0.6 * abs(sh_y - eye_y))
    return float(np.clip(bottom, 0, 1) - np.clip(top, 0, 1))


def mask_height_ratio(mask: np.ndarray, *, threshold: float = MASK_THRESHOLD) -> float:
    rows = np.flatnonzero((mask > threshold).sum(axis=1) >= 2)
    return 0.0 if len(rows) == 0 else float(rows[-1] - rows[0] + 1) / mask.shape[0]


class BodyTracker:
    """Pose Landmarker (full model) in IMAGE mode with the segmentation mask; one person."""

    def __init__(self, assets: CvAssets, *, use_mask: bool = True) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        self._use_mask = use_mask
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(assets.pose_landmarker)),
            num_poses=1,
            output_segmentation_masks=use_mask,
        )
        self._pose: Any = vision.PoseLandmarker.create_from_options(opts)

    def close(self) -> None:
        self._pose.close()

    def __enter__(self) -> BodyTracker:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __call__(self, rgb: np.ndarray, *, allow_head_occluded: bool = False) -> BodyObs | None:
        import mediapipe as mp

        res = self._pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.pose_landmarks:
            return None
        lm = np.array([[q.x, q.y, q.z, q.visibility] for q in res.pose_landmarks[0]], dtype=np.float64)
        if self._use_mask and res.segmentation_masks:
            height = mask_height_ratio(res.segmentation_masks[0].numpy_view())
        else:
            height = landmark_height_ratio(lm)
        return BodyObs(
            landmarks=lm,
            full_body=is_full_body(lm, allow_head_occluded=allow_head_occluded),
            height_ratio=height,
        )
