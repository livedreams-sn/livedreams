"""Identity vs the persona portrait: SFace (OpenCV Zoo) cosine similarity of aligned face crops."""

from __future__ import annotations

from typing import Any

import numpy as np

from livecam.metrics.assets import CvAssets

ID_DET_SCORE = 0.8  # YuNet score required for an identity sample (blurry / profile faces are skipped)


class FaceIdentity:
    def __init__(self, assets: CvAssets) -> None:
        import cv2

        self._cv2 = cv2
        self._rec: Any = cv2.FaceRecognizerSF.create(str(assets.sface), "")
        self._det: Any = cv2.FaceDetectorYN.create(str(assets.yunet), "", (320, 320), ID_DET_SCORE)

    def embed(self, bgr: np.ndarray, det: np.ndarray) -> np.ndarray:
        """Unit-norm SFace embedding of the face described by a YuNet row (frame pixels of `bgr`)."""
        feat = np.asarray(self._rec.feature(self._rec.alignCrop(bgr, det)), dtype=np.float64).ravel()
        return feat / (np.linalg.norm(feat) + 1e-12)

    def embed_largest(self, bgr: np.ndarray) -> np.ndarray | None:
        """Detect the largest face (score ≥ 0.8) and embed it; None when there is no face."""
        h, w = bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        return self.embed(bgr, max(faces, key=lambda r: float(r[2] * r[3])))
