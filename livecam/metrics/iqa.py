"""Learned no-reference image quality (pyiqa): TOPIQ-NR (KonIQ) on face crops, MUSIQ (KonIQ) on frames.

Weights are loaded from the CV asset cache (no network at run time). Device: CUDA, else Apple MPS, else CPU;
override with `device=`. If torch/pyiqa or the weights are unavailable the IQA fields are None (the analysis
does not fail; the technical-floor gate then fails closed on a missing value)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from livecam.metrics.assets import CvAssets

FACE_CROP_SIDE = 384
FRAME_IQA_SIZE = (640, 360)
FACE_CROP_SCALE = 1.3  # square crop = 1.3 × the larger side of the FaceMesh landmark extent
IQA_BATCH = 8

_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str], IqaModels] = {}


@dataclass
class IqaModels:
    device: Any
    face: Any  # pyiqa topiq_nr
    frame: Any  # pyiqa musiq

    def _scores(self, metric: Any, images: list[np.ndarray]) -> list[float]:
        import torch

        out: list[float] = []
        for k in range(0, len(images), IQA_BATCH):
            batch = np.stack([np.ascontiguousarray(im) for im in images[k: k + IQA_BATCH]])
            t = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div(255.0).to(self.device)
            with torch.inference_mode():
                out.extend(float(v) for v in metric(t).reshape(-1).cpu())
        return out

    def face_scores(self, crops_rgb: list[np.ndarray]) -> list[float]:
        """TOPIQ-NR of face crops (any size; resized to 384² bicubic)."""
        return self._scores(self.face, [prepare_face(c) for c in crops_rgb])

    def frame_scores(self, frames_rgb: list[np.ndarray]) -> list[float]:
        """MUSIQ of frames (resized to 640×360)."""
        return self._scores(self.frame, [prepare_frame(f) for f in frames_rgb])

    def face_score(self, crop_rgb: np.ndarray) -> float:
        return self.face_scores([crop_rgb])[0]

    def frame_score(self, rgb: np.ndarray) -> float:
        return self.frame_scores([rgb])[0]


def prepare_face(crop_rgb: np.ndarray) -> np.ndarray:
    import cv2

    if crop_rgb.shape[:2] == (FACE_CROP_SIDE, FACE_CROP_SIDE):
        return crop_rgb
    return cv2.resize(crop_rgb, (FACE_CROP_SIDE, FACE_CROP_SIDE), interpolation=cv2.INTER_CUBIC)


def prepare_frame(rgb: np.ndarray) -> np.ndarray:
    import cv2

    if rgb.shape[1::-1] == FRAME_IQA_SIZE:
        return rgb
    return cv2.resize(rgb, FRAME_IQA_SIZE, interpolation=cv2.INTER_AREA)


def pick_device(device: str | None = None) -> str:
    """fp32 on CPU, as the manifest pins it (`cv_models.precision`): validators must measure the same numbers.
    `LIVECAM_IQA_DEVICE` (cuda/mps) is for development speed only, never for scoring."""
    if device:
        return device
    import os

    return os.environ.get("LIVECAM_IQA_DEVICE", "cpu")


def load_iqa(assets: CvAssets, device: str | None = None) -> IqaModels | None:
    """Process-wide cached TOPIQ-NR + MUSIQ; None when pyiqa/torch or the weights are missing."""
    if assets.missing(("topiq_nr", "musiq")):
        return None
    try:
        import pyiqa
        import torch
    except ImportError:
        return None
    dev = pick_device(device)
    key = (str(assets.root), dev)
    with _LOCK:
        if key not in _CACHE:
            tdev = torch.device(dev)
            face = pyiqa.create_metric("topiq_nr", device=tdev, backbone_pretrain=False,
                                       pretrained_model_path=str(assets.topiq_nr))
            frame = pyiqa.create_metric("musiq", device=tdev, pretrained_model_path=str(assets.musiq))
            _CACHE[key] = IqaModels(device=tdev, face=face, frame=frame)
        return _CACHE[key]


def square_crop(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = rgb.shape[:2]
    return rgb[max(0, y0): min(h, y1), max(0, x0): min(w, x1)]
