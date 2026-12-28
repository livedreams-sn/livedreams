"""CV model files for recording analysis.

Downloaded by `scripts/fetch-cv-assets.sh` into the `cv_assets_dir` setting (env `LIVECAM_CV_ASSETS_DIR`),
pinned by SHA-256 there. The analysis fails loudly when a file is missing: a validator without its models must
not silently score every miner as "no face"."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ASSET_FILES: dict[str, str] = {
    "face_landmarker": "face_landmarker.task",
    "pose_landmarker": "pose_landmarker_full.task",
    "yunet": "face_detection_yunet_2023mar.onnx",
    "sface": "face_recognition_sface_2021dec.onnx",
    "topiq_nr": "pyiqa/cfanet_nr_koniq_res50-9a73138b.pth",
    "musiq": "pyiqa/musiq_koniq_ckpt-e95806b9.pth",
    "mms_fa": "aligner/model.pt",
}
REQUIRED_ASSETS = ("face_landmarker", "pose_landmarker", "yunet", "sface")


class CvAssetsMissingError(RuntimeError):
    """Raised when a required CV model file is absent (run scripts/fetch-cv-assets.sh)."""


@dataclass(frozen=True)
class CvAssets:
    root: Path

    def path(self, name: str) -> Path:
        return self.root / ASSET_FILES[name]

    @property
    def face_landmarker(self) -> Path:
        return self.path("face_landmarker")

    @property
    def pose_landmarker(self) -> Path:
        return self.path("pose_landmarker")

    @property
    def yunet(self) -> Path:
        return self.path("yunet")

    @property
    def sface(self) -> Path:
        return self.path("sface")

    @property
    def topiq_nr(self) -> Path:
        return self.path("topiq_nr")

    @property
    def musiq(self) -> Path:
        return self.path("musiq")

    def missing(self, names: tuple[str, ...] = REQUIRED_ASSETS) -> list[str]:
        return [ASSET_FILES[n] for n in names if not self.path(n).is_file()]

    def require(self, names: tuple[str, ...] = REQUIRED_ASSETS) -> CvAssets:
        miss = self.missing(names)
        if miss:
            raise CvAssetsMissingError(
                f"CV model files missing in {self.root}: {', '.join(miss)} — run scripts/fetch-cv-assets.sh"
            )
        return self


def resolve_cv_assets(root: Path | None = None) -> CvAssets:
    """Asset directory from the argument, else from settings (`LIVECAM_CV_ASSETS_DIR`)."""
    if root is None:
        from livecam.common.config import load_settings

        root = load_settings().cv_assets_dir
    return CvAssets(Path(root).expanduser())
