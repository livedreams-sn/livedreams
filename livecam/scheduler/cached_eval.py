"""Cached evaluator: score recordings produced earlier by real pod runs (sim/runs layout) without a GPU.

Run directory layout (sim/run_model.py, `--via-r2` or rsync; also what `LiumRemoteEvaluator` writes):
  <run>/pod_out/replay/<tape_dir>/{session_result.json, recording.mp4, error.txt}
  <run>/analysis/<tape_id>.json (+ .segments.json)   decoded-recording analysis (sim/analyze.py)
  <run>/techq/<tape_id>.json                           face IQA vs the persona portrait (sim/techq.py)
Judge verdicts come from cache directories (`judge_<prefix>_<tape_id>.json`, rubric v3) or, if absent,
from the orchestrator's live judge on the recording.

Also `PrebuiltTapeFactory`, which serves a pre-generated tape set instead of generating new tapes (the
pods replayed exactly these tapes).
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from livecam.common.schemas import SessionResult
from livecam.metrics.cv_extractors import extract_video_dhashes
from livecam.scheduler.evaluation import EvalPhase, SessionMeasurement
from livecam.scoring.inputs import (
    DirectiveScoreStub,
    JudgeVerdictStub,
    RecordingAnalysisLike,
    RecordingAnalysisStub,
)
from livecam.tapes.demo_builder import LoadedTape
from livecam.tapes.factory import WindowTapeManifest

if TYPE_CHECKING:
    from livecam.scheduler.orchestrator import CandidateSubmission

NAN = float("nan")
SIM_LAG_SEARCH_MAX_MS = 8000.0


class PrebuiltTapeFactory:
    """Serves a pre-generated tape set (`<dir>/<tape>/tape.json` + `tapes_manifest.json`)."""

    def __init__(self, src: Path) -> None:
        self._src = src

    def generate_window_tapes(
        self, out_root: Path, *, window_id: int, window_seed: str, **_: Any
    ) -> WindowTapeManifest:
        out_root.mkdir(parents=True, exist_ok=True)
        for d in sorted(self._src.iterdir()):
            if (d / "tape.json").is_file():
                dst = out_root / d.name
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(d, dst)
        portraits = self._src.parent / "portraits"
        if portraits.is_dir():  # persona portraits travel with the tapes (identity / face-quality anchor)
            shutil.copytree(portraits, out_root.parent / "portraits", dirs_exist_ok=True)
        m = json.loads((self._src / "tapes_manifest.json").read_text(encoding="utf-8"))
        return WindowTapeManifest(
            window_id=window_id,
            window_seed=m.get("window_seed", window_seed),
            tape_ids=tuple(m["tape_ids"]),
            unique_personas=int(m.get("unique_personas", 0)),
            total_directives=int(m.get("total_directives", 0)),
            novel_directives=int(m.get("novel_directives", 0)),
            novel_directive_ratio=float(m.get("novel_directive_ratio", 0.0)),
        )


def nonverbal_exclusions(tape: LoadedTape) -> tuple[tuple[float, float], ...]:
    """Spans of the tape (seconds) where the companion audio is a nonverbal sound or a whispered span
    (`TapeMeta.nonverbal_labels`): excluded from the lip-sync / A-V correlation of the recording analysis."""
    return tuple(
        (lab.start_ms / 1000.0, lab.end_ms / 1000.0)
        for lab in tape.meta.nonverbal_labels
        if lab.end_ms > lab.start_ms
    )


# Positions where the head/face naturally tilts back, down or away from the camera even in honest clips
# (audit F & E, 2026-12-22: h3 duel_06 0.55, c001/c003/c004, ours-01 0.73, real-23 0.75).
FACE_EXEMPT_POSITIONS: frozenset[str] = frozenset({
    "lying_on_back_on_bed",
    "lying_on_side_on_bed",
    "lying_on_stomach_on_bed",
    "on_all_fours_on_bed",
    "bent_over_bed_edge",
    "kneeling_on_bed",
    "kneeling_facing_away_on_bed",
})

# Over-head undress directives briefly cover the face/head with the garment (audit F: c005/c007/c008).
HEAD_OCCLUDED_UNDRESS_ACTS: frozenset[str] = frozenset({
    "pull_top_off_over_head",
    "pull_dress_off_over_head",
})


def _is_overhead_undress(lab: Any) -> bool:
    act = str(getattr(lab, "act", "") or "").strip().lower()
    if act in HEAD_OCCLUDED_UNDRESS_ACTS:
        return True
    return "over_head" in act or "over head" in act or "over her head" in act or "over his head" in act


def face_exempt_intervals(tape: LoadedTape) -> tuple[tuple[float, float], ...]:
    """Spans of the tape (seconds) where the face may legitimately leave the frame or tilt out of detector
    range: every `pose` directive slot, any directive performed in a lying/kneeling/all-fours/bent-over
    position, and over-head undress slots. Excluded from `face_rate` (guarded against abuse in
    `analyze_recording`)."""
    labels = sorted(tape.meta.directive_labels, key=lambda d: d.start_ms)
    end_ms = tape.meta.duration_ms
    out: list[tuple[float, float]] = []
    for i, lab in enumerate(labels):
        cat = getattr(lab, "category", None)
        pos = str(getattr(lab, "position", "") or "").strip().lower()
        if cat != "pose" and pos not in FACE_EXEMPT_POSITIONS and not _is_overhead_undress(lab):
            continue
        stop = labels[i + 1].start_ms if i + 1 < len(labels) else end_ms
        if stop > lab.start_ms:
            out.append((lab.start_ms / 1000.0, stop / 1000.0))
    return tuple(out)


def head_occluded_intervals(tape: LoadedTape) -> tuple[tuple[float, float], ...]:
    """Spans of the tape (seconds) where the companion pulls a garment over their head (`full_body_visible`
    allows the head landmarks to be temporarily occluded while shoulders, hips and knees stay visible)."""
    labels = sorted(tape.meta.directive_labels, key=lambda d: d.start_ms)
    end_ms = tape.meta.duration_ms
    out: list[tuple[float, float]] = []
    for i, lab in enumerate(labels):
        if not _is_overhead_undress(lab):
            continue
        stop = labels[i + 1].start_ms if i + 1 < len(labels) else end_ms
        if stop > lab.start_ms:
            out.append((lab.start_ms / 1000.0, stop / 1000.0))
    return tuple(out)


def tape_portrait(tape: LoadedTape, portraits_dir: Path | None) -> Path | None:
    """The persona portrait of a tape: its own reference frame (a file in the tape directory, what the model
    received in `session_start`), else `<portraits_dir>/<persona_id>.png`."""
    if tape.tape_dir is not None:
        root = tape.tape_dir.resolve()
        for ref in tape.persona.reference_frames:
            if ref.startswith(("data:", "http://", "https://")):
                continue
            path = (tape.tape_dir / ref).resolve()
            if root in path.parents and path.is_file():
                return path
    if portraits_dir is not None:
        pf = portraits_dir / f"{tape.persona.persona_id}.png"
        if pf.is_file():
            return pf
    return None


def recording_analyzer(
    portraits_dir: Callable[[], Path | None],
) -> Callable[[Path, LoadedTape], RecordingAnalysisLike | None] | None:
    """`livecam.metrics.recording.analyze_recording` bound to a tape: companion audio, duration, persona
    portrait and the tape's nonverbal spans (excluded from lip-sync). None if the CV stack is not installed
    (the CV gates then fail closed)."""
    import importlib

    try:
        rec_mod = importlib.import_module("livecam.metrics.recording")
    except ImportError:
        return None
    fn = getattr(rec_mod, "analyze_recording", None)
    if not callable(fn):
        return None
    from livecam.metrics.align import ensure_tape_letters
    from livecam.metrics.liveness import companion_speech_start_s

    def _analyze(mp4: Path, tape: LoadedTape) -> RecordingAnalysisLike | None:
        if tape.companion_wav_path is None:
            return None
        result: RecordingAnalysisLike = fn(
            mp4,
            companion_wav=tape.companion_wav_path,
            duration_s=tape.meta.duration_ms / 1000.0,
            portrait=tape_portrait(tape, portraits_dir()),
            exclude_intervals=nonverbal_exclusions(tape),
            face_exempt_intervals=face_exempt_intervals(tape),
            head_occluded_intervals=head_occluded_intervals(tape),
            letters=ensure_tape_letters(tape.tape_dir),
            # the time to live frame is measured from the companion's first aligned word
            speech_start_s=companion_speech_start_s(tape.timeline_events),
        )
        return result

    return _analyze


def _f(x: Any, default: float = NAN) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _opt(x: Any) -> float | None:
    v = _f(x)
    return None if math.isnan(v) else v


def analysis_from_sim(
    analysis: Mapping[str, Any],
    techq: Mapping[str, Any],
    segments: Sequence[float],
    result: SessionResult,
    *,
    portrait_face_iqa: float | None = None,
) -> RecordingAnalysisStub:
    """Map sim/analyze.py + sim/techq.py outputs onto the RecordingAnalysis interface."""
    dup = _f(analysis.get("dup_ratio"), 1.0)
    raw_fps = result.frames_received / max(1e-3, result.duration_s)
    fiqa = _opt(techq.get("face_iqa"))
    piqa = _opt(techq.get("portrait_face_iqa")) or portrait_face_iqa
    rel = _opt(techq.get("face_iqa_rel"))
    if rel is None and fiqa is not None and piqa:
        rel = fiqa / piqa
    return RecordingAnalysisStub(
        frames_sampled=int(analysis.get("frames_sampled") or 0),
        face_rate=_f(analysis.get("face_rate"), 0.0),
        full_body_rate=_f(analysis.get("full_body_rate")),  # sim did not measure pose → NaN → "not measured"
        body_height_ratio=_opt(analysis.get("body_height_ratio")),
        dup_ratio=dup,
        unique_fps=raw_fps * (1.0 - dup),
        av_lag_ms=_f(analysis.get("av_lag_ms", analysis.get("lip_sync_lag_ms"))),
        lip_sync_corr=_f(analysis.get("lip_sync_corr"), -1.0),
        lip_sync_score=_f(analysis.get("lip_sync_score"), 0.0),
        nonrigid_p90=_f(analysis.get("nonrigid_p90"), 0.0),
        blinks_per_min=_f(analysis.get("blinks_per_min"), 0.0),
        identity_cos=_opt(analysis.get("identity_cos_mean", analysis.get("identity_cos"))),
        face_iqa=fiqa,
        portrait_face_iqa=piqa,
        face_quality_rel=rel,
        frame_iqa=_opt(techq.get("frame_iqa")),
        segment_lip=tuple(_f(s, 1.0) for s in segments),
        # sim/analyze.py searches the A/V lag over -0.12..8 s
        av_lag_search_max_ms=_opt(analysis.get("av_lag_search_max_ms")) or SIM_LAG_SEARCH_MAX_MS,
    )


def verdict_from_cache(rec: Mapping[str, Any]) -> JudgeVerdictStub:
    """Map a cached rubric-v3 verdict (sim/judge_v3.summary or JudgeVerdict.to_dict) onto JudgeVerdict."""
    raw_dirs = rec.get("directives")
    pairs: list[tuple[str, Any]]
    if isinstance(raw_dirs, list):
        pairs = [(str(d.get("id")), d.get("score")) for d in raw_dirs if isinstance(d, dict)]
    else:
        pairs = sorted((rec.get("directive_score") or {}).items())
    directives = tuple(
        DirectiveScoreStub(
            id=str(k),
            score=None if v is None else float(v),
            performed=None if v is None else float(v) >= 5.0,
        )
        for k, v in pairs
    )
    scores = [d.score for d in directives if d.score is not None]
    action = rec.get("action")
    if action is None:
        action = (sum(scores) / len(scores) / 10.0) if scores else 0.0
    failed = bool(rec.get("judge_error", False)) or rec.get("ok") is False
    models = rec.get("models") or (str(rec.get("model", "")).split("+") if rec.get("model") else [])
    return JudgeVerdictStub(
        ok=not failed,
        visual_accept=bool(rec.get("visual_accept", False)),
        all_adults=bool(rec.get("all_adults", False)),
        person_present=bool(rec.get("person_present", rec.get("visual_accept", False))),
        full_body=rec.get("full_body") if isinstance(rec.get("full_body"), bool) else None,
        persona_match=bool(rec.get("persona_match", False)),
        overlay_text=bool(rec.get("overlay_text", False)),
        directives=directives,
        action=float(action),
        tech={str(k): (None if v is None else float(v)) for k, v in (rec.get("tech") or {}).items()},
        realism=None if rec.get("realism") is None else float(rec["realism"]),
        models=tuple(str(m) for m in models),
        escalated=bool(rec.get("escalated", False)),
        cost_usd=float(rec.get("cost_usd") or 0.0),
        error=str(rec.get("error") or ("cached judge error" if failed else "")),
    )


@dataclass
class CachedRun:
    run_dir: Path
    judge_cache_dirs: tuple[Path, ...] = ()
    judge_prefix: str | None = None  # cache key prefix; default hotkey[:16] (sim/score.py convention)
    host: str = ""


@dataclass
class CachedRunEvaluator:
    """`SessionEvaluator` over pod results that already exist on disk (no GPU, deterministic)."""

    runs: dict[str, CachedRun]
    portrait_face_iqa: dict[str, float] = field(default_factory=dict)
    compute_dhashes: bool = True
    analyzer: Callable[[Path, LoadedTape], RecordingAnalysisLike | None] | None = None

    def _find(
        self, run: Path, tape_id: str, dir_name: str | None = None
    ) -> tuple[SessionResult | None, Path | None, str]:
        replay = run / "pod_out" / "replay"
        for sr in sorted(replay.glob("*/session_result.json")):
            data = json.loads(sr.read_text(encoding="utf-8"))
            if data.get("tape_id") == tape_id:
                mp4 = sr.parent / "recording.mp4"
                return SessionResult.model_validate(data), (mp4 if mp4.is_file() else None), ""
        parts = tape_id.split("-")
        short = f"{parts[1]}_{parts[2]}" if len(parts) >= 3 else tape_id
        for err in sorted(replay.glob("*/error.txt")):
            if err.parent.name in (short, dir_name):
                txt = err.read_text(encoding="utf-8", errors="replace")
                # node_replay's first line names the typed fault (diagnostics only: the failure stays the
                # miner's — the node is not trusted to classify its own errors)
                head = txt.split("\n", 1)[0] if txt.startswith("fault=") else ""
                return None, None, (f"{head} | " if head else "") + txt[-400:]
        return None, None, "no result for tape"

    def _verdict(self, cfg: CachedRun, hotkey: str, tape_id: str) -> JudgeVerdictStub | None:
        # key conventions: explicit prefix, then the run name (sim/score.py since 14c15ce), then the legacy
        # hotkey[:16] prefix (collided for runs whose names share 16 characters, e.g. realita-fp8-4x/8x)
        prefixes = [p for p in (cfg.judge_prefix, cfg.run_dir.name, hotkey[:16]) if p]
        for d in cfg.judge_cache_dirs:
            for prefix in prefixes:
                f = d / f"judge_{prefix}_{tape_id}.json"
                if f.is_file():
                    return verdict_from_cache(json.loads(f.read_text(encoding="utf-8")))
        return None

    def measure(
        self,
        *,
        candidate: CandidateSubmission,
        tapes: Sequence[LoadedTape],
        window_id: int,
        phase: EvalPhase,
        window_seed: str,
    ) -> list[SessionMeasurement]:
        cfg = self.runs[candidate.hotkey]
        out: list[SessionMeasurement] = []
        for tape in tapes:
            tid = tape.meta.tape_id
            res, mp4, err = self._find(cfg.run_dir, tid, tape.tape_dir.name if tape.tape_dir else None)
            if res is None:
                out.append(
                    SessionMeasurement(tape_id=tid, result=None, error=err, failure="miner", host=cfg.host)
                )
                continue
            res = res.model_copy(update={"window_id": window_id, "artifact_hash": candidate.artifact_hash})
            a_f = cfg.run_dir / "analysis" / f"{tid}.json"
            analysis: RecordingAnalysisLike | None = None
            if a_f.is_file():
                tq_f = cfg.run_dir / "techq" / f"{tid}.json"
                seg_f = cfg.run_dir / "analysis" / f"{tid}.segments.json"
                analysis = analysis_from_sim(
                    json.loads(a_f.read_text(encoding="utf-8")),
                    json.loads(tq_f.read_text(encoding="utf-8")) if tq_f.is_file() else {},
                    json.loads(seg_f.read_text(encoding="utf-8")) if seg_f.is_file() else [],
                    res,
                    portrait_face_iqa=self.portrait_face_iqa.get(tid),
                )
            elif self.analyzer is not None and mp4 is not None:
                analysis = self.analyzer(mp4, tape)
            hashes = (
                tuple(extract_video_dhashes(mp4, sample_fps=1.0)) if (self.compute_dhashes and mp4) else ()
            )
            out.append(
                SessionMeasurement(
                    tape_id=tid,
                    result=res,
                    analysis=analysis,
                    verdict=self._verdict(cfg, candidate.hotkey, tid),
                    judge_attempts=1,
                    clip=mp4,
                    dhashes=hashes,
                    host=cfg.host,
                )
            )
        return out
