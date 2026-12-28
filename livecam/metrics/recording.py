"""Validator-side CV analysis of one recorded session (CPU-friendly, no paid APIs).

`analyze_recording` decodes the harness recording once, on the real session timeline, and measures: liveness
of the face, the time to the first live frame, mouth-vs-speech sync and latency (robust per-window lag),
blinks, encoded duplicates, identity vs the persona portrait, full-body framing, and learned image quality
(face crop relative to the persona portrait pushed through the same H.264 path, which anchors the technical
floor). Calibration and rationale: sim/FINDINGS.md.

Timeline: recordings written by `livecam.harness.recorder` carry harness receive times as frame PTS (tagged in
the MP4 `comment`); older recordings (fixed `-r 24`) are mapped frame k → k · duration / n_frames."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from livecam.common.schemas import STREAM_HEIGHT, STREAM_WIDTH
from livecam.metrics.align import load_tape_letters
from livecam.metrics.assets import CvAssets, resolve_cv_assets
from livecam.metrics.body import BodyTracker
from livecam.metrics.face import FaceObs, FaceTracker, blink_count, nonrigid_series
from livecam.metrics.identity import ID_DET_SCORE, FaceIdentity
from livecam.metrics.iqa import (
    FACE_CROP_SCALE,
    FRAME_IQA_SIZE,
    IqaModels,
    load_iqa,
    prepare_face,
    square_crop,
)
from livecam.metrics.liveness import MotionMeter, live_start, pose_box
from livecam.metrics.sync import (
    LIVE_LAG_TOLERANCE_S,
    MAX_LAG_S,
    MIN_LAG_S,
    MOUTH_STATIC_STD,
    LagWindow,
    best_lag,
    lip_closure,
    lip_sync,
    mask_envelope,
    read_wav_mono,
    speech_envelope,
    speech_start_from_envelope,
)
from livecam.metrics.video_io import (
    DUP_THRESHOLD,
    DuplicateMeter,
    FrameTimes,
    h264_roundtrip,
    iter_yuv_frames,
    probe_frame_times,
)

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


@dataclass(frozen=True)
class RecordingAnalysis:
    frames_sampled: int
    face_rate: float  # share of sampled frames with a face (YuNet + upscaled crop FaceMesh)
    full_body_rate: float  # share of frames with head+shoulders+hips+(≥1) knee visible (MediaPipe Pose)
    body_height_ratio: float | None  # median person bbox height / frame height
    dup_ratio: float  # decoded-recording duplicates (160×90 grey, mean abs diff < 0.02)
    unique_fps: float  # frames_received / duration × (1 − dup_ratio)
    av_lag_ms: float  # median per-window mouth-vs-speech correlation peak lag (≥ time to live frame), ≤ 12 s
    lip_sync_corr: float  # correlation at that lag
    lip_sync_score: float  # 0..1 (0 if the mouth never moves)
    nonrigid_p90: float  # upper-face non-rigid motion p90 (similarity residual / inter-ocular)
    blinks_per_min: float
    identity_cos: float | None  # SFace cosine vs persona portrait, 1 frame/s
    face_iqa: float | None  # TOPIQ-NR on the face crop (pyiqa)
    portrait_face_iqa: float | None  # same metric on the persona portrait through the H.264 path
    face_quality_rel: float | None  # face_iqa / portrait_face_iqa
    frame_iqa: float | None  # MUSIQ on the frame
    segment_lip: tuple[float, ...]  # per-segment lip-sync multipliers (n_segments)
    # end of the lag search window: a peak within 250 ms of it means "lag not measured" (scoring policy)
    av_lag_search_max_ms: float = MAX_LAG_S * 1000.0
    # first live (moving) frame − first companion word, ≥ 0 ms; never live → the rest of the call
    live_start_ms: float | None = None
    av_lag_drift_ms: float | None = None  # lag of the last − the first significant speech window
    av_lag_sig_share: float | None = None  # share of speech windows with a significant correlation peak
    # like `face_quality_rel`, but the 25th percentile of the face samples instead of their median: a clean
    # portrait shown for a part of the call does not hide the faces of the rest
    face_quality_rel_p25: float | None = None
    # Bilabial lip-closure sync (`p/b/m` < vowels) over forced-aligned companion letters (audit/b, 2026-12-24)
    lip_closure_score: float | None = None
    lip_closure_lag_ms: float | None = None
    lip_closure_pbm_count: int | None = None
    lip_closure_segments: tuple[float, ...] = ()
    # Longest consecutive duplicate/frozen span on the decoded recording timeline after the first live frame
    # (seconds; the whole recording when the picture never came alive)
    longest_freeze_s: float | None = None


# Guard against excessive face-exempt intervals hiding a no-face stream on long recordings.
MIN_NON_EXEMPT_FACE_S = 10.0


@dataclass(frozen=True)
class AnalysisConfig:
    sample_fps: float = 12.5  # face / mouth / blink sampling rate on the real timeline
    pose_fps: float = 1.0
    identity_fps: float = 1.0
    face_iqa_samples: int = 12
    frame_iqa_samples: int = 6
    width: int = STREAM_WIDTH  # swapped to the recording's orientation when it differs
    height: int = STREAM_HEIGHT
    dup_threshold: float = DUP_THRESHOLD
    face_tracking: bool = True  # place the face crop from the previous landmarks (see FaceTracker)
    iqa: bool = True
    iqa_device: str | None = None  # None: CUDA, else MPS, else CPU
    torch_threads: int | None = None  # set torch intra-op threads (process-wide) when given


@dataclass(frozen=True)
class RecordingReport:
    """`RecordingAnalysis` plus diagnostics for report cards and calibration (not used by gates)."""

    analysis: RecordingAnalysis
    timing: str  # "harness-recv" (PTS = receive time) or "legacy-cfr"
    frames_decoded: int
    longest_freeze_frames: int
    mouth_std: float
    identity_cos_p10: float | None
    face_size_ratio: float | None  # median face-crop side / frame height (full-body ≈ 0.1–0.2)
    portrait_face_iqa_raw: float | None  # portrait face IQA without the codec path
    timings_s: Mapping[str, float] = field(default_factory=dict)
    live_at_s: float | None = None  # first live frame on the session clock (None: never moved)
    speech_start_s: float | None = None  # first companion word (tape clock) used for live_start_ms
    person_region: tuple[float, float, float, float] | None = None  # where the motion was measured
    lag_windows: tuple[LagWindow, ...] = ()  # per-window lag estimates
    # the estimate used before 2026-12-20: one whole-call correlation peak over −0.12…12 s, mouth not blanked
    # before the first live frame (calibration / report cards only)
    av_lag_global_ms: float | None = None
    lip_sync_corr_global: float | None = None


def analyze_recording(
    mp4: Path,
    *,
    companion_wav: Path,
    duration_s: float,
    portrait: Path | None,
    n_segments: int = 4,
    config: AnalysisConfig | None = None,
    assets: CvAssets | None = None,
    exclude_intervals: Sequence[tuple[float, float]] = (),
    speech_start_s: float | None = None,
    face_exempt_intervals: Sequence[tuple[float, float]] = (),
    head_occluded_intervals: Sequence[tuple[float, float]] = (),
    letters: Sequence[Sequence[object]] = (),
) -> RecordingAnalysis:
    """Analyse one session recording against its tape (companion audio, duration) and persona portrait.

    Missing signals fail closed (no face → face_rate 0, lip-sync 0, liveness 0; no portrait → identity and
    the portrait IQA anchor None). Raises `CvAssetsMissingError` when the CV model files are not cached and
    `FileNotFoundError` for a missing recording or audio file. A 45 s recording takes ≈ 25 s on the 4-vCPU
    validator VPS (+ ≈ 10 s once per process for model loading and the portrait anchor).

    `exclude_intervals` (seconds on the tape timeline, e.g. the tape's `nonverbal_labels`) are left out of
    the mouth-vs-speech correlation, lag search and per-segment multipliers: a moan is loud audio, not
    speech the lips must follow.

    `speech_start_s` is the start of the companion's first word on the tape clock (the tape's
    `companion_alignment`, `livecam.metrics.liveness.companion_speech_start_s`); without it the first speech
    window of the nonverbal-masked companion audio is used. `live_start_ms` is measured from it."""
    return analyze_recording_report(
        mp4, companion_wav=companion_wav, duration_s=duration_s, portrait=portrait, n_segments=n_segments,
        config=config, assets=assets, exclude_intervals=exclude_intervals, speech_start_s=speech_start_s,
        face_exempt_intervals=face_exempt_intervals, head_occluded_intervals=head_occluded_intervals,
        letters=letters,
    ).analysis


@dataclass(frozen=True)
class _Plan:
    """Which decoded frame feeds which sample."""

    face: dict[int, list[int]]  # frame index → face sample indices
    pose: set[int]
    frame_iqa: set[int]
    identity_samples: set[int]
    face_iqa_times: list[float]
    sample_t: np.ndarray


def face_sample_times(mp4: Path, duration_s: float, n: int) -> list[float]:
    """`n` moments, one per equal part of the call, at a place inside the part drawn from the hash of the
    recording. A model cannot know them during the call (fixed moments could be served a clean face), and
    everybody who measures the same file gets the same ones."""
    h = hashlib.sha256()
    with mp4.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    rng = np.random.default_rng(int.from_bytes(h.digest()[:8], "big"))
    return [float(t) for t in (np.arange(n) + rng.uniform(0.1, 0.9, n)) * duration_s / n]


def _plan(ft: FrameTimes, duration_s: float, cfg: AnalysisConfig, face_iqa_times: list[float]) -> _Plan:
    def frame_at(t: np.ndarray) -> np.ndarray:
        if ft.n_frames == 0:
            return np.zeros(len(t), dtype=int)
        idx = np.searchsorted(ft.pts_s, t + 1e-6, side="right") - 1
        return np.asarray(np.clip(idx, 0, ft.n_frames - 1), dtype=np.int64)

    n = max(0, int(duration_s * cfg.sample_fps))
    sample_t = np.arange(n) / cfg.sample_fps
    face: dict[int, list[int]] = defaultdict(list)
    for j, i in enumerate(frame_at(sample_t)):
        face[int(i)].append(j)
    n_pose = max(1, int(duration_s * cfg.pose_fps))
    pose = {int(i) for i in frame_at((np.arange(n_pose) + 0.5) / cfg.pose_fps)}
    n_fi = max(1, cfg.frame_iqa_samples)
    frame_iqa = {int(i) for i in frame_at((np.arange(n_fi) + 0.5) * duration_s / n_fi)} if cfg.iqa else set()
    step = max(1, int(round(cfg.sample_fps / cfg.identity_fps)))
    return _Plan(face=dict(face), pose=pose, frame_iqa=frame_iqa, identity_samples=set(range(0, n, step)),
                 face_iqa_times=face_iqa_times, sample_t=sample_t)


_PORTRAIT_CACHE: dict[tuple[str, int, int, str], tuple[float | None, float | None, np.ndarray | None]] = {}
_PORTRAIT_LOCK = threading.Lock()


def _oriented(cfg: AnalysisConfig, mp4: Path) -> AnalysisConfig:
    """The analysis size in the recording's orientation (a 9:16 call is analysed at 720x1280, an older
    landscape recording at 1280x720), so frames and the portrait are never stretched."""
    import cv2

    cap = cv2.VideoCapture(str(mp4))
    try:
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    finally:
        cap.release()
    if w <= 0 or h <= 0 or (h > w) == (cfg.height > cfg.width):
        return cfg
    return replace(cfg, width=cfg.height, height=cfg.width)


def _portrait_refs(portrait: Path, cfg: AnalysisConfig, assets: CvAssets, iqa: IqaModels | None,
                   ident: FaceIdentity) -> tuple[float | None, float | None, np.ndarray | None]:
    """(face IQA through the H.264 path, raw face IQA, SFace embedding) of the persona portrait, cached by
    hash."""
    import cv2

    digest = hashlib.sha256(portrait.read_bytes()).hexdigest()
    key = (digest, cfg.width, cfg.height, str(iqa.device) if iqa else "")
    with _PORTRAIT_LOCK:
        if key in _PORTRAIT_CACHE:
            return _PORTRAIT_CACHE[key]
    bgr_native = cv2.imread(str(portrait), cv2.IMREAD_COLOR)
    if bgr_native is None:
        return None, None, None
    emb = ident.embed_largest(bgr_native)
    coded_iqa = raw_iqa = None
    if iqa is not None:
        rgb = cv2.cvtColor(
            cv2.resize(bgr_native, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        )
        with FaceTracker(assets, cfg.width, cfg.height, track=False) as tracker:
            for img, slot in ((h264_roundtrip(rgb), "coded"), (rgb, "raw")):
                obs = tracker(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                if obs is None:
                    continue
                crop = square_crop(img, obs.square_crop_box(FACE_CROP_SCALE))
                if crop.size:
                    score = iqa.face_score(crop)
                    if slot == "coded":
                        coded_iqa = score
                    else:
                        raw_iqa = score
    out = (coded_iqa, raw_iqa, emb)
    with _PORTRAIT_LOCK:
        _PORTRAIT_CACHE[key] = out
    return out


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


def longest_freeze(
    dup_flags: Sequence[bool] | np.ndarray, pts_s: Sequence[float] | np.ndarray, *, from_s: float = 0.0
) -> float:
    """Longest run of duplicate frames in seconds, counted from `from_s` on (`dup_flags[i]`: frame i + 1
    repeats frame i)."""
    last = len(pts_s) - 1
    out = 0.0
    run_start: float | None = None
    for i, is_dup in enumerate(dup_flags):
        t_prev, t_cur = float(pts_s[min(i, last)]), float(pts_s[min(i + 1, last)])
        if is_dup and t_cur > from_s:
            if run_start is None:
                run_start = max(t_prev, from_s)
            out = max(out, t_cur - run_start)
        else:
            run_start = None
    return out


def analyze_recording_report(
    mp4: Path,
    *,
    companion_wav: Path,
    duration_s: float,
    portrait: Path | None,
    n_segments: int = 4,
    config: AnalysisConfig | None = None,
    assets: CvAssets | None = None,
    exclude_intervals: Sequence[tuple[float, float]] = (),
    speech_start_s: float | None = None,
    face_exempt_intervals: Sequence[tuple[float, float]] = (),
    head_occluded_intervals: Sequence[tuple[float, float]] = (),
    letters: Sequence[Sequence[object]] = (),
) -> RecordingReport:
    import cv2

    cfg = config or AnalysisConfig()
    assets = (assets or resolve_cv_assets()).require()
    for path in (mp4, companion_wav):
        if not path.is_file():
            raise FileNotFoundError(path)
    cfg = _oriented(cfg, mp4)
    if cfg.torch_threads:
        import torch

        torch.set_num_threads(cfg.torch_threads)
    timings: dict[str, float] = defaultdict(float)
    t_start = time.perf_counter()

    ft = probe_frame_times(mp4, duration_s)
    face_times = face_sample_times(mp4, duration_s, max(1, cfg.face_iqa_samples)) if cfg.iqa else []
    plan = _plan(ft, duration_s, cfg, face_times)
    n = len(plan.sample_t)
    W, H = cfg.width, cfg.height

    t = time.perf_counter()
    iqa = load_iqa(assets, cfg.iqa_device) if cfg.iqa else None
    ident = FaceIdentity(assets)
    timings["load_models"] += time.perf_counter() - t

    t = time.perf_counter()
    por_iqa = por_iqa_raw = None
    por_emb: np.ndarray | None = None
    if portrait is not None and portrait.is_file():
        por_iqa, por_iqa_raw, por_emb = _portrait_refs(portrait, cfg, assets, iqa, ident)
    timings["portrait"] += time.perf_counter() - t

    mouth = np.full(n, np.nan)
    eye = np.full(n, np.nan)
    lms: list[np.ndarray | None] = [None] * n
    face_sizes: list[float] = []
    id_cos: list[float] = []
    face_crops: list[np.ndarray] = []
    iqa_frames: list[np.ndarray] = []
    body_full: list[bool] = []
    body_h: list[float] = []
    dups = DuplicateMeter(cfg.dup_threshold)
    motion = MotionMeter()
    person_boxes: list[tuple[float, float, float, float]] = []
    face_boxes: list[tuple[float, float, float, float]] = []
    last_pts = float(ft.pts_s[-1]) if ft.n_frames else 0.0
    next_qi = 0
    frames_decoded = 0

    with FaceTracker(assets, W, H, track=cfg.face_tracking) as tracker, BodyTracker(assets) as body:
        t_dec = time.perf_counter()
        for i, yuv in enumerate(iter_yuv_frames(mp4, W, H)):
            frames_decoded += 1
            t0 = time.perf_counter()
            thumb = dups.update(yuv[:H])
            motion.update(thumb, float(ft.pts_s[i]) if i < ft.n_frames else last_pts)
            timings["dup"] += time.perf_counter() - t0
            samples = plan.face.get(i)
            if samples is None and i not in plan.pose and i not in plan.frame_iqa:
                continue
            t0 = time.perf_counter()
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
            timings["convert"] += time.perf_counter() - t0
            if samples:
                t0 = time.perf_counter()
                obs: FaceObs | None = tracker(bgr)
                timings["face"] += time.perf_counter() - t0
                if obs is not None:
                    m, e = obs.mouth_open, obs.eye_open
                    for j in samples:
                        mouth[j], eye[j], lms[j] = m, e, obs.landmarks
                    box = obs.square_crop_box(FACE_CROP_SCALE)
                    face_sizes.append((box[2] - box[0]) / H)
                    face_boxes.append((box[0] / W, box[1] / H, box[2] / W, box[3] / H))
                    if por_emb is not None and any(j in plan.identity_samples for j in samples):
                        t0 = time.perf_counter()
                        det = obs.det if obs.det is not None else tracker.detect_near(bgr, obs)
                        if det is not None and float(det[14]) >= ID_DET_SCORE:
                            id_cos.append(float(np.dot(por_emb, ident.embed(bgr, det))))
                        timings["identity"] += time.perf_counter() - t0
                    if (iqa is not None and next_qi < len(plan.face_iqa_times)
                            and plan.sample_t[samples[0]] >= plan.face_iqa_times[next_qi]):
                        crop = square_crop(bgr, box)
                        if crop.size:
                            face_crops.append(prepare_face(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                        next_qi += 1
            if i in plan.pose:
                t0 = time.perf_counter()
                pts_i = float(ft.pts_s[i]) if i < ft.n_frames else last_pts
                head_occ = any(a <= pts_i < b for a, b in head_occluded_intervals)
                bo = body(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), allow_head_occluded=head_occ)
                body_full.append(bool(bo is not None and bo.full_body))
                if bo is not None:
                    body_h.append(bo.height_ratio)
                    pbox = pose_box(bo.landmarks)
                    if pbox is not None:
                        person_boxes.append(pbox)
                timings["pose"] += time.perf_counter() - t0
            if iqa is not None and i in plan.frame_iqa:
                small = cv2.resize(bgr, FRAME_IQA_SIZE, interpolation=cv2.INTER_AREA)
                iqa_frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        timings["decode_loop"] = time.perf_counter() - t_dec

    face_iqa: list[float] = []
    frame_iqa: list[float] = []
    if iqa is not None:
        t0 = time.perf_counter()
        face_iqa = iqa.face_scores(face_crops)
        timings["face_iqa"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        frame_iqa = iqa.frame_scores(iqa_frames)
        timings["frame_iqa"] += time.perf_counter() - t0

    t = time.perf_counter()
    found = np.isfinite(mouth)
    # face_rate ignores the spans where the tape asks for a pose or over-head undress that may hide the face;
    # guard against abuse if exemptions cover nearly the entire call on a >= 20 s recording
    keep = np.ones(n, dtype=bool)
    if face_exempt_intervals and n:
        ts = np.arange(n) / cfg.sample_fps
        for a, b in face_exempt_intervals:
            keep &= ~((ts >= a) & (ts < b))
    non_exempt_s = float(keep.sum()) / cfg.sample_fps if cfg.sample_fps > 0 else 0.0
    if keep.any() and (duration_s < 20.0 or non_exempt_s >= MIN_NON_EXEMPT_FACE_S):
        face_rate = float(found[keep].mean())
    else:
        face_rate = float(found.mean()) if n else 0.0
    pcm, sr = read_wav_mono(companion_wav)
    env = speech_envelope(pcm, sr, cfg.sample_fps, n)
    if exclude_intervals:
        env = mask_envelope(env, exclude_intervals, cfg.sample_fps)
    # time to live frame: motion in the person region (pose, else face boxes, else the whole frame)
    t_speech = (
        speech_start_s if speech_start_s is not None else speech_start_from_envelope(env, cfg.sample_fps)
    )
    live = live_start(motion, speech_start_s=max(0.0, t_speech or 0.0), duration_s=duration_s,
                      person_boxes=person_boxes or face_boxes)
    # lips cannot follow speech before the picture moves: blank the mouth before the first live frame and
    # start the lag search at the time to live frame (minus a tolerance)
    lip_mouth = mouth.copy()
    if live.live_at_s is None:
        lip_mouth[:] = np.nan
    else:
        lip_mouth[plan.sample_t < live.live_at_s] = np.nan
    min_lag = max(MIN_LAG_S, live.live_start_ms / 1000.0 - LIVE_LAG_TOLERANCE_S)
    lip = lip_sync(env, lip_mouth, cfg.sample_fps, n_segments, min_lag_s=min_lag)
    active_letters: Sequence[Sequence[object]] = letters or load_tape_letters(companion_wav.parent)
    cl = (
        lip_closure(
            lip_mouth,
            cfg.sample_fps,
            active_letters,
            n_segments,
            exclude_intervals=exclude_intervals,
            min_lag_s=min_lag,
        )
        if active_letters
        else None
    )
    fin_mouth = mouth[np.isfinite(mouth)]
    old = (best_lag(env, mouth, cfg.sample_fps)
           if len(fin_mouth) and float(np.std(fin_mouth)) >= MOUTH_STATIC_STD else None)
    nr = nonrigid_series(lms)
    nr90 = float(np.nanpercentile(nr, 90)) if np.isfinite(nr).any() else 0.0
    blinks = blink_count(eye) * 60.0 / max(1.0, duration_s)
    dup_ratio, longest = dups.ratio, dups.longest_run
    # Measure the longest consecutive duplicate run in seconds on the frame PTS timeline, from the first live
    # frame on: the still picture before it is the start-up time, which the live_start gate limits
    longest_freeze_s = 0.0
    if len(dups.flags) and ft.n_frames:
        longest_freeze_s = longest_freeze(dups.flags, ft.pts_s, from_s=live.live_at_s or 0.0)
    elif longest > 0:
        eff_fps = frames_decoded / max(1e-6, duration_s)
        longest_freeze_s = longest / max(1.0, eff_fps)
    unique_fps = frames_decoded / max(1e-6, duration_s) * (1.0 - dup_ratio)
    identity: float | None = None
    id_p10: float | None = None
    if por_emb is not None:
        identity = float(np.mean(id_cos)) if id_cos else 0.0
        id_p10 = float(np.percentile(id_cos, 10)) if id_cos else 0.0
    fiqa = float(np.median(face_iqa)) if face_iqa else None
    rel = fiqa / por_iqa if (fiqa is not None and por_iqa) else None
    rel_p25 = float(np.percentile(face_iqa, 25)) / por_iqa if (face_iqa and por_iqa) else None
    timings["post"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t_start

    analysis = RecordingAnalysis(
        frames_sampled=n,
        face_rate=round(face_rate, 4),
        full_body_rate=round(float(np.mean(body_full)) if body_full else 0.0, 4),
        body_height_ratio=_r(float(np.median(body_h))) if body_h else None,
        dup_ratio=round(dup_ratio, 4),
        unique_fps=round(unique_fps, 3),
        av_lag_ms=round(lip.lag_ms, 1),
        lip_sync_corr=round(lip.corr, 4),
        lip_sync_score=round(lip.score * face_rate, 4),
        nonrigid_p90=round(nr90, 6),
        blinks_per_min=round(blinks, 2),
        identity_cos=_r(identity),
        face_iqa=_r(fiqa),
        portrait_face_iqa=_r(por_iqa),
        face_quality_rel=_r(rel),
        frame_iqa=_r(float(np.median(frame_iqa)) if frame_iqa else None, 3),
        segment_lip=tuple(round(s, 4) for s in lip.segments),
        av_lag_search_max_ms=round(lip.search_max_ms, 1),
        live_start_ms=round(live.live_start_ms, 1),
        av_lag_drift_ms=round(lip.drift_ms, 1),
        av_lag_sig_share=round(lip.sig_share, 4),
        face_quality_rel_p25=_r(rel_p25),
        lip_closure_score=None if cl is None else round(cl.score, 4),
        lip_closure_lag_ms=None if cl is None else round(cl.lag_ms, 1),
        lip_closure_pbm_count=None if cl is None else int(cl.pbm_count),
        lip_closure_segments=() if cl is None else tuple(round(s, 4) for s in cl.segments),
        longest_freeze_s=round(longest_freeze_s, 3),
    )
    return RecordingReport(
        analysis=analysis,
        timing=ft.timing,
        frames_decoded=frames_decoded,
        longest_freeze_frames=longest,
        mouth_std=round(lip.mouth_std, 5),
        identity_cos_p10=_r(id_p10),
        face_size_ratio=_r(float(np.median(face_sizes))) if face_sizes else None,
        portrait_face_iqa_raw=_r(por_iqa_raw),
        timings_s={k: round(v, 3) for k, v in timings.items()},
        live_at_s=_r(live.live_at_s, 3),
        speech_start_s=round(live.speech_start_s, 3),
        person_region=live.region,
        lag_windows=lip.windows,
        av_lag_global_ms=None if old is None else round(old[1] * 1000.0 / cfg.sample_fps, 1),
        lip_sync_corr_global=None if old is None else round(old[0], 4),
    )
