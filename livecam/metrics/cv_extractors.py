"""S7 Real CV anti-cheating metrics: non-rigid face motion, visemes, pose, dHash (TZ §9 #13-#15)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.common.schemas import GateOutcome, PixelFormat
from livecam.metrics.extractors import cross_correlation_lag_ms, extract_audio_envelope
from livecam.storage.store import ObjectStore

PoseClass = Literal[
    "standing",
    "sitting",
    "kneeling",
    "all_fours",
    "lying_back",
    "lying_side",
    "unknown",
]

Point2D = tuple[float, float]

MIN_NON_RIGID_ENERGY = 0.0025  # normalized landmark units residual after rigid head compensation
MIN_BILABIAL_CLOSURE_RATE = 0.80  # >= 80% of p/b/m phonemes must show lip closure
DEFAULT_BILABIAL_APERTURE_MAX = 0.06  # normalized mouth opening threshold for closed lips
MAX_OPEN_METRIC_WEIGHT = 0.50  # open arena-lite metrics <= 50% of any learnable axis (TZ §9 #15)


@dataclass(frozen=True)
class FaceLandmarksFrame:
    """Normalized [0..1] 2D facial landmarks per frame (compatible with MediaPipe FaceMesh)."""

    # Rigid head anchors: e.g. nose tip, nose bridge, left temple, right temple
    rigid_anchors: tuple[Point2D, ...]
    # Non-rigid upper-face points (eyes, eyebrows, cheeks — EXCLUDING mouth!)
    non_rigid_points: tuple[Point2D, ...]
    mouth_aperture: float = 0.0  # vertical inner-lip distance normalized by inter-ocular distance
    mouth_width: float = 0.0  # horizontal mouth corner distance normalized by inter-ocular distance
    eye_aspect_ratio: float = 0.28


@dataclass(frozen=True)
class PhonemeEvent:
    """TTS forced-alignment phoneme timing span."""

    phoneme: str
    start_frame: int
    end_frame: int


@dataclass(frozen=True)
class PoseLandmarks:
    """Normalized [0..1] 2D body landmarks (origin top-left, y increases downward)."""

    shoulder: Point2D
    hip: Point2D
    knee: Point2D
    ankle: Point2D
    shoulder_width: float = 0.20  # horizontal separation |L_shoulder.x - R_shoulder.x|


def _fit_similarity_2d(src: Sequence[Point2D], dst: Sequence[Point2D]) -> tuple[float, float, float, float]:
    """Fit 2D similarity transform (a, b, tx, ty) mapping src -> dst:
        x' = a*x - b*y + tx
        y' = b*x + a*y + ty
    Captures translation + rotation + uniform scale (covers static photo sway/zoom, TZ §9 #13).
    """
    n = min(len(src), len(dst))
    if n < 2:
        return 1.0, 0.0, 0.0, 0.0
    mx_s = sum(p[0] for p in src[:n]) / n
    my_s = sum(p[1] for p in src[:n]) / n
    mx_d = sum(p[0] for p in dst[:n]) / n
    my_d = sum(p[1] for p in dst[:n]) / n

    denom = 0.0
    num_a = 0.0
    num_b = 0.0
    for (sx, sy), (dx, dy) in zip(src[:n], dst[:n], strict=True):
        ux, uy = sx - mx_s, sy - my_s
        vx, vy = dx - mx_d, dy - my_d
        denom += ux * ux + uy * uy
        num_a += ux * vx + uy * vy
        num_b += ux * vy - uy * vx

    if denom <= 1e-12:
        return 1.0, 0.0, mx_d - mx_s, my_d - my_s
    a = num_a / denom
    b = num_b / denom
    tx = mx_d - (a * mx_s - b * my_s)
    ty = my_d - (b * mx_s + a * my_s)
    return a, b, tx, ty


def evaluate_live_face_non_rigid(
    frames: Sequence[FaceLandmarksFrame],
    *,
    min_energy: float = MIN_NON_RIGID_ENERGY,
) -> GateOutcome:
    """Gate `live_face_non_rigid` (TZ §9 #13): catches static photo + rigid sway/zoom.

    Compensates global rigid head motion (translation, rotation, scale) using nose/temple
    anchors and measures residual non-rigid deformation on eyes/brows/cheeks (outside mouth).
    """
    if len(frames) < 3:
        return GateOutcome(
            name="live_face_non_rigid",
            passed=False,
            value=0.0,
            threshold=min_energy,
            reason="insufficient facial landmark frames to verify non-rigid motion",
        )

    residuals: list[float] = []
    for prev, cur in zip(frames, frames[1:], strict=False):
        if len(prev.rigid_anchors) < 2 or len(cur.rigid_anchors) < 2:
            continue
        if not prev.non_rigid_points or len(prev.non_rigid_points) != len(cur.non_rigid_points):
            continue
        a, b, tx, ty = _fit_similarity_2d(prev.rigid_anchors, cur.rigid_anchors)
        dists: list[float] = []
        for (px, py), (cx, cy) in zip(prev.non_rigid_points, cur.non_rigid_points, strict=True):
            pred_x = a * px - b * py + tx
            pred_y = b * px + a * py + ty
            dists.append(math.hypot(cx - pred_x, cy - pred_y))
        residuals.append(sum(dists) / len(dists))

    if not residuals:
        return GateOutcome(
            name="live_face_non_rigid",
            passed=False,
            value=0.0,
            threshold=min_energy,
            reason="no valid anchor/non-rigid landmark pairs found",
        )

    mean_res = round(sum(residuals) / len(residuals), 6)
    passed = mean_res >= min_energy
    return GateOutcome(
        name="live_face_non_rigid",
        passed=passed,
        value=mean_res,
        threshold=min_energy,
        reason=(
            f"residual non-rigid upper-face motion {mean_res:.5f} >= {min_energy}"
            if passed
            else f"static/rigid face suspected: residual non-rigid motion {mean_res:.5f} < {min_energy}"
        ),
    )


def evaluate_viseme_lip_sync(
    mouth_apertures: Sequence[float],
    mouth_widths: Sequence[float],
    phonemes: Sequence[PhonemeEvent],
    *,
    closure_max_aperture: float = DEFAULT_BILABIAL_APERTURE_MAX,
    min_bilabial_closure_rate: float = MIN_BILABIAL_CLOSURE_RATE,
) -> tuple[GateOutcome, float]:
    """Gate `viseme_bilabial_closure` + Axis B viseme score (TZ §9 #14).

    Verifies that bilabial phonemes (`p`, `b`, `m`) actually close the lips
    instead of opening the mouth proportional to audio RMS energy, and checks
    lip rounding on `o`/`u`/`w` vs wide open vowels (`a`/`e`).
    """
    bilabials = {"p", "b", "m"}
    rounded = {"o", "u", "w", "ow", "uw"}
    wide_vowels = {"a", "e", "aa", "ae", "eh"}

    bilabial_total = 0
    bilabial_closed = 0
    rounded_widths: list[float] = []
    wide_widths: list[float] = []

    n = len(mouth_apertures)
    nw = len(mouth_widths)

    for ev in phonemes:
        ph = ev.phoneme.strip().lower()
        lo = max(0, ev.start_frame)
        hi = min(n, max(lo + 1, ev.end_frame + 1))
        if lo >= n:
            continue
        window_ap = mouth_apertures[lo:hi]
        if not window_ap:
            continue

        if ph in bilabials:
            bilabial_total += 1
            if min(window_ap) <= closure_max_aperture:
                bilabial_closed += 1
        elif ph in rounded and lo < nw:
            hi_w = min(nw, max(lo + 1, ev.end_frame + 1))
            rounded_widths.append(sum(mouth_widths[lo:hi_w]) / max(1, hi_w - lo))
        elif ph in wide_vowels and lo < nw:
            hi_w = min(nw, max(lo + 1, ev.end_frame + 1))
            wide_widths.append(sum(mouth_widths[lo:hi_w]) / max(1, hi_w - lo))

    if bilabial_total == 0:
        return (
            GateOutcome(
                name="viseme_bilabial_closure",
                passed=True,
                value=1.0,
                threshold=min_bilabial_closure_rate,
                reason="no bilabial phonemes in span",
            ),
            1.0,
        )

    closure_rate = round(bilabial_closed / bilabial_total, 4)
    rounding_bonus = 1.0
    if rounded_widths and wide_widths:
        mean_r = sum(rounded_widths) / len(rounded_widths)
        mean_w = sum(wide_widths) / len(wide_widths)
        # Rounded vowels should be narrower than wide vowels
        rounding_bonus = 1.0 if mean_r < mean_w * 0.95 else 0.5

    viseme_score = round(0.75 * closure_rate + 0.25 * rounding_bonus, 4)
    passed = closure_rate >= min_bilabial_closure_rate
    return (
        GateOutcome(
            name="viseme_bilabial_closure",
            passed=passed,
            value=closure_rate,
            threshold=min_bilabial_closure_rate,
            reason=(
                f"bilabial p/b/m lip closure {closure_rate:.2%} >= {min_bilabial_closure_rate:.0%}"
                if passed
                else (
                    f"RMS mouth-flapping suspected: p/b/m closure "
                    f"{closure_rate:.2%} < {min_bilabial_closure_rate:.0%}"
                )
            ),
        ),
        viseme_score,
    )


def classify_skeleton_pose(pose: PoseLandmarks) -> PoseClass:
    """Classify coarse body pose from MediaPipe skeleton coordinates (closes Axis A VLM pose miss)."""
    sx, sy = pose.shoulder
    hx, hy = pose.hip
    kx, ky = pose.knee
    ax, ay = pose.ankle

    torso_dx = abs(hx - sx)
    torso_dy = hy - sy  # positive when shoulder is above hip (upright)
    thigh_dy = ky - hy
    shin_dy = ay - ky

    # Horizontal torso -> lying or all-fours
    if torso_dx > abs(torso_dy) * 1.4:
        # Knees significantly below hips -> all_fours
        if thigh_dy > 0.10:
            return "all_fours"
        return "lying_side" if pose.shoulder_width < 0.11 else "lying_back"

    # Upright torso
    if torso_dy > 0.05:
        if thigh_dy > 0.12 and shin_dy > 0.12:
            return "standing"
        if thigh_dy > 0.10 and shin_dy <= 0.06:
            return "kneeling"
        if abs(thigh_dy) <= 0.10 and shin_dy > 0.08:
            return "sitting"

    return "unknown"


def blend_open_and_private_metric(
    open_score: float,
    private_score: float,
    *,
    open_weight: float = MAX_OPEN_METRIC_WEIGHT,
) -> float:
    """Combine open arena-lite metric (<= 50%) with private rotated metric (>= 50%) (TZ §9 #15)."""
    if not (0.0 <= open_weight <= MAX_OPEN_METRIC_WEIGHT):
        raise ValueError(f"open_weight must be in [0.0, {MAX_OPEN_METRIC_WEIGHT}], got {open_weight}")
    return round(open_weight * open_score + (1.0 - open_weight) * private_score, 4)


def compute_dhash_64(frame: bytes, width: int, height: int, pixfmt: PixelFormat = "RGB24") -> int:
    """Compute a 64-bit perceptual difference hash (9x8 luma grid) for anti-canned clip detection."""
    if not frame or width < 9 or height < 8:
        return 0
    bits = 0
    for row in range(8):
        y = min(height - 1, int((row + 0.5) * height / 8))
        luma_row: list[int] = []
        for col in range(9):
            x = min(width - 1, int((col + 0.5) * width / 9))
            if pixfmt == "NV12":
                idx = y * width + x
                luma = frame[idx] if idx < len(frame) else 0
            else:
                idx = (y * width + x) * 3
                if idx + 2 < len(frame):
                    luma = (frame[idx] * 77 + frame[idx + 1] * 150 + frame[idx + 2] * 29) >> 8
                else:
                    luma = 0
            luma_row.append(luma)
        for col in range(8):
            bits = (bits << 1) | (1 if luma_row[col] < luma_row[col + 1] else 0)
    return bits


def hamming_distance_64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def detect_canned_clips(
    chunk_hashes: Sequence[int],
    historical_hashes: Sequence[int],
    *,
    max_hamming: int = 10,
    min_consecutive: int = 3,
) -> GateOutcome:
    """Gate `no_canned_clips`: rejects sessions reusing >= 3 consecutive 1-s chunks from prior runs."""
    if not chunk_hashes or not historical_hashes:
        return GateOutcome(
            name="no_canned_clips",
            passed=True,
            value=0.0,
            threshold=float(min_consecutive),
            reason="no historical collisions",
        )
    run = 0
    best_run = 0
    for h in chunk_hashes:
        matched = any(hamming_distance_64(h, ref) <= max_hamming for ref in historical_hashes)
        if matched:
            run += 1
            best_run = max(best_run, run)
        else:
            run = 0

    passed = best_run < min_consecutive
    return GateOutcome(
        name="no_canned_clips",
        passed=passed,
        value=float(best_run),
        threshold=float(min_consecutive - 1),
        reason=(
            f"max consecutive historical chunk match={best_run} < {min_consecutive}"
            if passed
            else f"canned/pre-recorded clip reuse detected: {best_run} consecutive 1-s chunks matched history"
        ),
    )


@dataclass(frozen=True)
class PrivateMetricCalibration:
    """Private rotated metric calibration loaded from validator private ObjectStore (TZ §9 #15).

    Ensures open arena-lite metrics never exceed 50% weight (`open_weight <= 0.50`) and allows
    rotating private thresholds/weights per window without publishing them to miners.
    """

    version: str
    window_id: int
    open_weight: float = MAX_OPEN_METRIC_WEIGHT
    non_rigid_min_energy: float = MIN_NON_RIGID_ENERGY
    bilabial_closure_min: float = MIN_BILABIAL_CLOSURE_RATE
    canned_max_hamming: int = 10
    axis_private_bias: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if not (0.0 <= self.open_weight <= MAX_OPEN_METRIC_WEIGHT):
            raise ValueError(
                f"PrivateMetricCalibration.open_weight must be in [0.0, {MAX_OPEN_METRIC_WEIGHT}], "
                f"got {self.open_weight}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "window_id": self.window_id,
            "open_weight": self.open_weight,
            "non_rigid_min_energy": self.non_rigid_min_energy,
            "bilabial_closure_min": self.bilabial_closure_min,
            "canned_max_hamming": self.canned_max_hamming,
            "axis_private_bias": dict(self.axis_private_bias),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PrivateMetricCalibration:
        raw_bias = data.get("axis_private_bias") or {}
        bias_items = tuple(sorted((str(k), float(v)) for k, v in raw_bias.items()))
        return cls(
            version=str(data.get("version", "v1")),
            window_id=int(data.get("window_id", 0)),
            open_weight=float(data.get("open_weight", MAX_OPEN_METRIC_WEIGHT)),
            non_rigid_min_energy=float(data.get("non_rigid_min_energy", MIN_NON_RIGID_ENERGY)),
            bilabial_closure_min=float(data.get("bilabial_closure_min", MIN_BILABIAL_CLOSURE_RATE)),
            canned_max_hamming=int(data.get("canned_max_hamming", 10)),
            axis_private_bias=bias_items,
        )


def private_calibration_key(window_id: int) -> str:
    return f"private_metrics/window_{window_id}_calibration.json"


def save_private_metric_calibration(
    private_store: ObjectStore,
    calibration: PrivateMetricCalibration,
) -> tuple[str, str]:
    """Persist rotated private metric calibration to private ObjectStore; returns (key, sha256)."""
    key = private_calibration_key(calibration.window_id)
    payload = canonical_json(calibration.to_dict())
    private_store.put_bytes(key, payload, content_type="application/json")
    return key, sha256_bytes(payload)


def load_private_metric_calibration(
    private_store: ObjectStore,
    window_id: int,
    *,
    expected_sha256: str | None = None,
) -> PrivateMetricCalibration:
    """Load private metric calibration from private ObjectStore (falls back to latest default)."""
    key = private_calibration_key(window_id)
    if not private_store.exists(key):
        return PrivateMetricCalibration(version="default-v1", window_id=window_id)
    raw = private_store.get_bytes(key)
    actual_sha = sha256_bytes(raw)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"Private calibration hash mismatch for {key}: got {actual_sha}, expected {expected_sha256}"
        )
    return PrivateMetricCalibration.from_dict(json.loads(raw.decode("utf-8")))


def extract_video_dhashes(
    video_path: Path,
    *,
    sample_fps: float = 1.0,
    max_frames: int = 180,
) -> list[int]:
    """Extract 1-fps 64-bit perceptual dHashes from an MP4 clip (OpenCV if installed, else ffmpeg)."""
    if not video_path.is_file():
        return []

    # Fast path: OpenCV (`pip install -e ".[metrics]"`)
    try:
        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            try:
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                step = max(1, int(round(src_fps / max(0.1, sample_fps))))
                hashes: list[int] = []
                idx = 0
                while len(hashes) < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % step == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        h, w = rgb.shape[:2]
                        hashes.append(compute_dhash_64(rgb.tobytes(), int(w), int(h), "RGB24"))
                    idx += 1
                return hashes
            finally:
                cap.release()
    except ImportError:
        pass

    # Fallback path: ffmpeg raw RGB24 downscaled to 9x8 directly (zero Python imaging deps)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return []
    proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={max(0.1, sample_fps)},scale=9:8",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-frames:v",
            str(max_frames),
            "pipe:1",
        ],
        capture_output=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout:
        return []
    frame_size = 9 * 8 * 3
    raw = proc.stdout
    out: list[int] = []
    for offset in range(0, len(raw) - frame_size + 1, frame_size):
        chunk = raw[offset : offset + frame_size]
        out.append(compute_dhash_64(chunk, 9, 8, "RGB24"))
    return out


def ocr_frame_size(video_path: Path) -> tuple[int, int]:
    """Half-size frames for the OCR / QR scan in the recording's own orientation: 360x640 for a 9:16 call,
    640x360 for a landscape recording (a fixed 640x360 squashed vertical video)."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    finally:
        cap.release()
    return (360, 640) if h > w else (640, 360)


def extract_video_rgb_frames(
    video_path: Path,
    *,
    width: int = 320,
    height: int = 180,
    sample_fps: float = 2.0,
    max_frames: int = 30,
) -> list[bytes]:
    """Extract sampled RGB24 frames from an MP4 clip for OCR/QR/face gates (cv2 or ffmpeg)."""
    if not video_path.is_file():
        return []
    try:
        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            try:
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                step = max(1, int(round(src_fps / max(0.1, sample_fps))))
                frames: list[bytes] = []
                idx = 0
                while len(frames) < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % step == 0:
                        resized = cv2.resize(frame, (width, height))
                        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                        frames.append(rgb.tobytes())
                    idx += 1
                return frames
            finally:
                cap.release()
    except ImportError:
        pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return []
    proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={max(0.1, sample_fps)},scale={width}:{height}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-frames:v",
            str(max_frames),
            "pipe:1",
        ],
        capture_output=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout:
        return []
    frame_size = width * height * 3
    raw = proc.stdout
    return [
        raw[offset : offset + frame_size]
        for offset in range(0, len(raw) - frame_size + 1, frame_size)
    ]


@dataclass(frozen=True)
class FacePresenceReport:
    frames_checked: int
    frames_with_face: int
    face_ratio: float
    backend: str
    backend_available: bool


def check_video_face_presence(
    video_path: Path,
    *,
    sample_fps: float = 2.0,
    max_frames: int = 24,
) -> FacePresenceReport:
    """Detect human faces in an MP4 clip (OpenCV Haar cascade; fail-closed if unavailable).

    Color bars, pure noise, or non-human frames yield `frames_with_face == 0`.
    """
    if not video_path.is_file():
        return FacePresenceReport(0, 0, 0.0, "none", False)

    try:
        import cv2  # type: ignore[import-not-found]

        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"  # type: ignore[attr-defined]
        cascade = cv2.CascadeClassifier(str(cascade_path))
        if cascade.empty():
            return FacePresenceReport(0, 0, 0.0, "opencv-haar-missing", False)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return FacePresenceReport(0, 0, 0.0, "opencv-open-failed", False)
        try:
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            step = max(1, int(round(src_fps / max(0.1, sample_fps))))
            checked = 0
            hits = 0
            idx = 0
            while checked < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=5,
                        minSize=(40, 40),
                    )
                    checked += 1
                    if len(faces) > 0:
                        hits += 1
                idx += 1
            ratio = round(hits / checked, 4) if checked > 0 else 0.0
            return FacePresenceReport(checked, hits, ratio, "opencv-haar", True)
        finally:
            cap.release()
    except ImportError:
        return FacePresenceReport(0, 0, 0.0, "unavailable", False)


def evaluate_face_present_gate(
    video_path: Path,
    *,
    min_face_ratio: float = 0.50,
) -> GateOutcome:
    """Hard gate `face_present`: rejects color bars, noise, and missing-avatar videos (fail-closed)."""
    rep = check_video_face_presence(video_path)
    if not rep.backend_available:
        return GateOutcome(
            name="face_present",
            passed=False,
            value=0.0,
            threshold=min_face_ratio,
            reason=f"face detector backend unavailable ({rep.backend}) — failing closed",
        )
    if rep.frames_checked == 0:
        return GateOutcome(
            name="face_present",
            passed=False,
            value=0.0,
            threshold=min_face_ratio,
            reason="no video frames available for face detection (fail-closed)",
        )
    passed = rep.face_ratio >= min_face_ratio
    return GateOutcome(
        name="face_present",
        passed=passed,
        value=rep.face_ratio,
        threshold=min_face_ratio,
        reason=(
            f"face detected in {rep.frames_with_face}/{rep.frames_checked} frames ({rep.face_ratio:.0%})"
            if passed
            else (
                f"no human avatar face detected: {rep.frames_with_face}/{rep.frames_checked} "
                f"frames ({rep.face_ratio:.0%} < {min_face_ratio:.0%})"
            )
        ),
    )


MIN_VIDEO_NON_RIGID_MAD = 1.15  # affine-compensated upper-face non-rigid MAD (0..255 scale)
MIN_VIDEO_LIPSYNC_CORR = 0.25  # minimum audio-envelope <-> mouth-opening correlation


@dataclass(frozen=True)
class VideoCvAnalysis:
    """Real frame-level CV signals extracted from an MP4 recording + companion PCM audio."""

    backend_available: bool
    frames_checked: int
    frames_with_face: int
    face_ratio: float
    upper_face_non_rigid_mad: float
    lipsync_lag_ms: float | None
    lipsync_corr: float
    face_present_gate: GateOutcome
    non_rigid_gate: GateOutcome
    mouth_open_series: tuple[float, ...] = ()


def analyze_video_face_and_lipsync(
    video_path: Path,
    *,
    companion_pcm: bytes = b"",
    sample_rate: int = 24_000,
    min_face_ratio: float = 0.50,
    min_non_rigid_mad: float = MIN_VIDEO_NON_RIGID_MAD,
    min_lipsync_corr: float = MIN_VIDEO_LIPSYNC_CORR,
    max_frames: int = 120,
) -> VideoCvAnalysis:
    """Extract real face presence, rigid-compensated upper-face motion, and audio-to-lip sync.

    Fail-closed on color bars, noise, static-photo sway, missing CV backend, or unaligned lips.

    Superseded for validator scoring by `livecam.metrics.recording.analyze_recording`: this quick check reads
    only the first `max_frames` (≈ 5 s), searches lip lag only ±0.45 s (real engines trail speech by 2–8 s),
    and its pixel-MAD liveness lets full-body photo-sway / RMS-mouth cheats pass (MAD 15–19 ≫ 1.15) while
    rejecting an honest low-res model (0.55–1.11); on 9:16 full-body video its lag aliases by ±117–235 ms.
    Legacy: arena-lite and the local evaluator use the production analysis since 2026-12-21
    (`livecam.scheduler.local_eval`); no scoring path calls this any more.
    """
    if not video_path.is_file():
        fp = GateOutcome(
            name="face_present",
            passed=False,
            value=0.0,
            threshold=min_face_ratio,
            reason="video file missing for CV analysis (fail-closed)",
        )
        nr = GateOutcome(
            name="live_face_non_rigid",
            passed=False,
            value=0.0,
            threshold=min_non_rigid_mad,
            reason="video file missing for non-rigid face analysis (fail-closed)",
        )
        return VideoCvAnalysis(False, 0, 0, 0.0, 0.0, None, 0.0, fp, nr)

    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        fp = GateOutcome(
            name="face_present",
            passed=False,
            value=0.0,
            threshold=min_face_ratio,
            reason="OpenCV/numpy unavailable — failing closed",
        )
        nr = GateOutcome(
            name="live_face_non_rigid",
            passed=False,
            value=0.0,
            threshold=min_non_rigid_mad,
            reason="OpenCV/numpy unavailable — failing closed",
        )
        return VideoCvAnalysis(False, 0, 0, 0.0, 0.0, None, 0.0, fp, nr)

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"  # type: ignore[attr-defined]
    cascade = cv2.CascadeClassifier(str(cascade_path))
    alt_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"  # type: ignore[attr-defined]
    alt_cascade = cv2.CascadeClassifier(str(alt_path))
    if cascade.empty():
        fp = GateOutcome(
            name="face_present",
            passed=False,
            value=0.0,
            threshold=min_face_ratio,
            reason="OpenCV Haar face cascade unavailable — failing closed",
        )
        nr = GateOutcome(
            name="live_face_non_rigid",
            passed=False,
            value=0.0,
            threshold=min_non_rigid_mad,
            reason="OpenCV Haar face cascade unavailable — failing closed",
        )
        return VideoCvAnalysis(False, 0, 0, 0.0, 0.0, None, 0.0, fp, nr)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        fp = GateOutcome(
            name="face_present",
            passed=False,
            value=0.0,
            threshold=min_face_ratio,
            reason="could not open recorded MP4 (fail-closed)",
        )
        nr = GateOutcome(
            name="live_face_non_rigid",
            passed=False,
            value=0.0,
            threshold=min_non_rigid_mad,
            reason="could not open recorded MP4 (fail-closed)",
        )
        return VideoCvAnalysis(False, 0, 0, 0.0, 0.0, None, 0.0, fp, nr)

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 24.0
        checked = 0
        hits = 0
        aligned_upper: list[Any] = []
        mouth_series: list[float] = []
        last_box: tuple[int, int, int, int] | None = None
        last_box_age = 0

        while checked < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            checked += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Detect face on downscaled frame for speed and robustness
            h_img, w_img = gray.shape[:2]
            scale = 640.0 / max(1, w_img) if w_img > 640 else 1.0
            small = (
                cv2.resize(gray, (int(round(w_img * scale)), int(round(h_img * scale))))
                if scale < 1.0
                else gray
            )
            faces = cascade.detectMultiScale(
                small, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36)
            )
            if len(faces) == 0 and not alt_cascade.empty():
                faces = alt_cascade.detectMultiScale(
                    small, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36)
                )

            box: tuple[int, int, int, int] | None = None
            if len(faces) > 0:
                # Choose largest detected face
                fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                inv = 1.0 / scale
                box = (
                    max(0, int(round(fx * inv))),
                    max(0, int(round(fy * inv))),
                    max(16, int(round(fw * inv))),
                    max(16, int(round(fh * inv))),
                )
                last_box = box
                last_box_age = 0
                hits += 1
            elif last_box is not None and last_box_age < 2:
                # Short 1-2 frame persistence for momentary blink/occlusion only
                box = last_box
                last_box_age += 1

            if box is None:
                mouth_series.append(0.0)
                continue

            bx, by, bw, bh = box
            x2 = min(w_img, bx + bw)
            y2 = min(h_img, by + bh)
            crop = gray[by:y2, bx:x2]
            if crop.size == 0:
                mouth_series.append(0.0)
                continue
            canon = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)

            # Upper-face region (eyes + brows: y 18%..52%, x 15%..85% — strictly excludes mouth!)
            # Light Gaussian smoothing cancels pixel-level sensor grain so static-photo+noise fails
            upper = cv2.GaussianBlur(canon[23:67, 19:109], (5, 5), 1.2)
            u_mean = float(upper.mean())
            u_centered = upper - u_mean
            aligned_upper.append(u_centered)

            # Mouth ROI (y 62%..90%, x 25%..75%): open mouth creates a dark cavity + vertical contrast
            mouth_roi = canon[79:115, 32:96]
            cheek_ref = float(np.median(canon[48:70, 22:106]))
            dark_cavity = np.maximum(0.0, cheek_ref - mouth_roi)
            # Fraction & intensity of dark interior pixels (open mouth signal)
            dark_frac = float(np.mean(dark_cavity > 38.0))
            dark_mean = float(np.mean(dark_cavity)) / 255.0
            mouth_score = float(dark_frac * 0.7 + dark_mean * 0.3)
            mouth_series.append(round(mouth_score, 6))
    finally:
        cap.release()

    face_ratio = round(hits / checked, 4) if checked > 0 else 0.0
    face_passed = checked > 0 and face_ratio >= min_face_ratio
    face_gate = GateOutcome(
        name="face_present",
        passed=face_passed,
        value=face_ratio,
        threshold=min_face_ratio,
        reason=(
            f"face detected in {hits}/{checked} frames ({face_ratio:.0%})"
            if face_passed
            else (
                f"no human avatar face detected: {hits}/{checked} frames "
                f"({face_ratio:.0%} < {min_face_ratio:.0%})"
            )
        ),
    )

    # Affine-compensated upper-face non-rigid residual energy (cancels translation, rotation, scale/zoom)
    upper_diffs: list[float] = []
    ecc_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1e-3)
    for prev_u, cur_u in zip(aligned_upper, aligned_upper[1:], strict=False):
        try:
            warp = np.eye(2, 3, dtype=np.float32)
            _, warp = cv2.findTransformECC(  # type: ignore[call-overload]
                prev_u,
                cur_u,
                warp,
                cv2.MOTION_AFFINE,
                ecc_criteria,
                None,
                5,
            )
            aligned = cv2.warpAffine(
                cur_u,
                warp,
                (cur_u.shape[1], cur_u.shape[0]),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            # Compare inner crop to exclude border interpolation artifacts from rigid sway/zoom
            inner_prev = prev_u[6:-6, 8:-8]
            inner_cur = aligned[6:-6, 8:-8]
            upper_diffs.append(float(np.mean(np.abs(inner_cur - inner_prev))))
        except Exception:
            upper_diffs.append(float(np.mean(np.abs(cur_u[6:-6, 8:-8] - prev_u[6:-6, 8:-8]))))

    # Peak-weighted residual (95th percentile + mean captures genuine periodic blinks & brow deformation)
    if upper_diffs:
        sorted_diffs = sorted(upper_diffs)
        p95 = sorted_diffs[min(len(sorted_diffs) - 1, int(len(sorted_diffs) * 0.95))]
        mean_u = sum(upper_diffs) / len(upper_diffs)
        non_rigid_val = round(0.4 * mean_u + 0.6 * p95, 4)
    else:
        non_rigid_val = 0.0

    non_rigid_passed = face_passed and len(aligned_upper) >= 5 and non_rigid_val >= min_non_rigid_mad
    non_rigid_gate = GateOutcome(
        name="live_face_non_rigid",
        passed=non_rigid_passed,
        value=non_rigid_val,
        threshold=min_non_rigid_mad,
        reason=(
            f"upper-face non-rigid energy {non_rigid_val:.3f} >= {min_non_rigid_mad}"
            if non_rigid_passed
            else (
                f"static/rigid face suspected: upper-face non-rigid energy "
                f"{non_rigid_val:.3f} < {min_non_rigid_mad}"
            )
        ),
    )

    # Real audio-to-mouth lag & correlation
    lipsync_lag_ms: float | None = None
    lipsync_corr = 0.0
    if face_passed and companion_pcm and len(mouth_series) >= 8:
        audio_env = extract_audio_envelope(companion_pcm, sample_rate=sample_rate, frame_hz=fps)
        if len(audio_env) >= 8:
            # Remove baseline closed-mouth offset so correlation captures speech modulation
            m_min = min(mouth_series)
            m_norm = [max(0.0, v - m_min) for v in mouth_series]
            if max(m_norm) > 1e-4 and max(audio_env) > 1e-4:
                lag_ms, corr = cross_correlation_lag_ms(
                    audio_env, m_norm, frame_hz=fps, max_lag_frames=max(8, int(round(fps * 0.45)))
                )
                lipsync_corr = corr
                if corr >= min_lipsync_corr:
                    lipsync_lag_ms = lag_ms

    return VideoCvAnalysis(
        backend_available=True,
        frames_checked=checked,
        frames_with_face=hits,
        face_ratio=face_ratio,
        upper_face_non_rigid_mad=non_rigid_val,
        lipsync_lag_ms=lipsync_lag_ms,
        lipsync_corr=lipsync_corr,
        face_present_gate=face_gate,
        non_rigid_gate=non_rigid_gate,
        mouth_open_series=tuple(mouth_series),
    )
