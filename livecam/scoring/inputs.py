"""Measurement inputs of the scoring policy: recording analysis (agent M) and judge verdict (agent J).

`RecordingAnalysisLike` / `JudgeVerdictLike` are structural protocols over the interfaces fixed in
sim/docs/dev-integration-brief.md (`livecam.metrics.recording.RecordingAnalysis`,
`livecam.judges.v3.JudgeVerdict`). Until those modules are merged, the `*Stub` dataclasses below carry exactly
the same fields; the real classes satisfy the protocols without any change here.

`AnalysisRecord` / `JudgeRecord` are the serialisable (pydantic) copies stored per session in the audit
inputs, so verify-bundle can recompute every gate and axis from the raw measurements. Conversion sanitises
values: non-finite numbers become "not measured" and non-boolean flags make the verdict a judge failure
(fail closed).

Action credit (rubric v4, owner review of window 9301): the action axis counts a directive only when its
outcome was achieved, `action = mean over directives of (score if score >= 6 else 0) / 10`
(`livecam.judges.rubric_v4.credited_action`). `JudgeRecord.from_verdict` recomputes the action from the
per-directive scores in code (never trusting a verdict's or a cache's own mean), and per-segment actions use
`JudgeRecord.credited_directive_scores()`. Partial attempts stay in `directive_scores()` for report cards.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from livecam.common.optional_fields import OmitUnset
from livecam.judges.face_closeup import FaceCloseup
from livecam.judges.rubric_v4 import ACTION_CREDIT_MIN, credited_action, credited_score


class RecordingAnalysisLike(Protocol):
    @property
    def frames_sampled(self) -> int: ...
    @property
    def face_rate(self) -> float: ...
    @property
    def full_body_rate(self) -> float: ...
    @property
    def body_height_ratio(self) -> float | None: ...
    @property
    def dup_ratio(self) -> float: ...
    @property
    def unique_fps(self) -> float: ...
    @property
    def av_lag_ms(self) -> float: ...
    @property
    def lip_sync_corr(self) -> float: ...
    @property
    def lip_sync_score(self) -> float: ...
    @property
    def nonrigid_p90(self) -> float: ...
    @property
    def blinks_per_min(self) -> float: ...
    @property
    def identity_cos(self) -> float | None: ...
    @property
    def face_iqa(self) -> float | None: ...
    @property
    def portrait_face_iqa(self) -> float | None: ...
    @property
    def face_quality_rel(self) -> float | None: ...
    @property
    def frame_iqa(self) -> float | None: ...
    @property
    def segment_lip(self) -> tuple[float, ...]: ...


class DirectiveScoreLike(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def score(self) -> float | None: ...
    @property
    def performed(self) -> bool | None: ...


class JudgeVerdictLike(Protocol):
    @property
    def ok(self) -> bool: ...
    @property
    def visual_accept(self) -> bool: ...
    @property
    def all_adults(self) -> bool: ...
    @property
    def person_present(self) -> bool: ...
    @property
    def full_body(self) -> bool | None: ...
    @property
    def persona_match(self) -> bool: ...
    @property
    def overlay_text(self) -> bool: ...
    @property
    def directives(self) -> tuple[Any, ...]: ...
    @property
    def action(self) -> float: ...
    @property
    def tech(self) -> Mapping[str, float | None]: ...
    @property
    def realism(self) -> float | None: ...
    @property
    def models(self) -> tuple[str, ...]: ...
    @property
    def escalated(self) -> bool: ...
    @property
    def cost_usd(self) -> float: ...
    @property
    def error(self) -> str: ...


@dataclass(frozen=True)
class RecordingAnalysisStub:
    """Same fields as `livecam.metrics.recording.RecordingAnalysis` (agent M)."""

    frames_sampled: int
    face_rate: float
    full_body_rate: float
    body_height_ratio: float | None
    dup_ratio: float
    unique_fps: float
    av_lag_ms: float
    lip_sync_corr: float
    lip_sync_score: float
    nonrigid_p90: float
    blinks_per_min: float
    identity_cos: float | None
    face_iqa: float | None
    portrait_face_iqa: float | None
    face_quality_rel: float | None
    frame_iqa: float | None
    segment_lip: tuple[float, ...] = ()
    av_lag_search_max_ms: float | None = None  # end of the lag search window (None = policy default 8 s)
    live_start_ms: float | None = None  # time to live frame (None = not measured: the gate fails closed)
    av_lag_drift_ms: float | None = None
    av_lag_sig_share: float | None = None  # None = an analysis without per-window lags (check skipped)
    face_quality_rel_p25: float | None = None
    lip_closure_score: float | None = None
    lip_closure_lag_ms: float | None = None
    lip_closure_pbm_count: int | None = None
    lip_closure_segments: tuple[float, ...] = ()
    longest_freeze_s: float | None = None
    raw_dup_ratio: float | None = None
    raw_unique_fps: float | None = None
    raw_longest_freeze_s: float | None = None


@dataclass(frozen=True)
class DirectiveScoreStub:
    id: str
    score: float | None
    performed: bool | None


@dataclass(frozen=True)
class JudgeVerdictStub:
    """Same fields as `livecam.judges.v3.JudgeVerdict` (agent J)."""

    ok: bool
    visual_accept: bool
    all_adults: bool
    person_present: bool
    full_body: bool | None
    persona_match: bool
    overlay_text: bool
    directives: tuple[DirectiveScoreStub, ...]
    action: float
    tech: Mapping[str, float | None] = field(default_factory=dict)
    realism: float | None = None
    models: tuple[str, ...] = ()
    escalated: bool = False
    cost_usd: float = 0.0
    error: str = ""
    face_closeup: FaceCloseup | None = None


def judge_failure(error: str, *, models: tuple[str, ...] = ()) -> JudgeVerdictStub:
    """A verdict that only says "the judge did not answer" (never a miner failure)."""
    return JudgeVerdictStub(
        ok=False,
        visual_accept=False,
        all_adults=False,
        person_present=False,
        full_body=None,
        persona_match=False,
        overlay_text=False,
        directives=(),
        action=0.0,
        models=models,
        error=error[:500],
    )


def _clamped(x: Any, lo: float, hi: float) -> float | None:
    v = _finite(x)
    return None if v is None else min(hi, max(lo, v))


def _finite(x: Any) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


class AnalysisRecord(OmitUnset):
    """Serialisable recording analysis. `None` = not measured (gates on it fail closed)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # fields added after the first published windows: left out of the dump when unset, so that the audit
    # inputs of earlier windows hash as before
    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({
        "face_quality_rel_p25",
        "lip_closure_score",
        "lip_closure_lag_ms",
        "lip_closure_pbm_count",
        "lip_closure_segments",
        "longest_freeze_s",
        "raw_dup_ratio",
        "raw_unique_fps",
        "raw_longest_freeze_s",
    })

    frames_sampled: int = 0
    face_rate: float | None = None
    full_body_rate: float | None = None
    body_height_ratio: float | None = None
    dup_ratio: float | None = None
    unique_fps: float | None = None
    av_lag_ms: float | None = None
    lip_sync_corr: float | None = None
    lip_sync_score: float | None = None
    nonrigid_p90: float | None = None
    blinks_per_min: float | None = None
    identity_cos: float | None = None
    face_iqa: float | None = None
    portrait_face_iqa: float | None = None
    face_quality_rel: float | None = None
    frame_iqa: float | None = None
    segment_lip: tuple[float, ...] = ()
    # End of the analyzer's A/V lag search window: a peak at its edge means "lag not measured".
    # None = an analysis that did not record it (policy `gates.av_lag_search_max_ms_default`).
    av_lag_search_max_ms: float | None = None
    # Time to live frame: first moving frame − first companion word (ms). None = not measured (gate fails).
    live_start_ms: float | None = None
    # Robust lag: drift (last − first significant speech window) and share of significant speech windows.
    # None = an analysis without per-window lags (the significance check is skipped, the boundary rule stays).
    av_lag_drift_ms: float | None = None
    av_lag_sig_share: float | None = None
    # 25th percentile of the face samples / the portrait (policy `gates.face_quality_stat`)
    face_quality_rel_p25: float | None = None
    # Bilabial lip-closure sync (`p/b/m` < vowels) over forced-aligned letters (policy `lip_sync_mode`)
    lip_closure_score: float | None = None
    lip_closure_lag_ms: float | None = None
    lip_closure_pbm_count: int | None = None
    lip_closure_segments: tuple[float, ...] | None = None
    # Longest freeze (seconds) on decoded recording and pre-x264 harness raw frame metrics
    longest_freeze_s: float | None = None
    raw_dup_ratio: float | None = None
    raw_unique_fps: float | None = None
    raw_longest_freeze_s: float | None = None

    @classmethod
    def from_analysis(cls, a: RecordingAnalysisLike) -> AnalysisRecord:
        rel = _finite(a.face_quality_rel)
        if rel is None:
            fiqa, piqa = _finite(a.face_iqa), _finite(a.portrait_face_iqa)
            if fiqa is not None and piqa:
                rel = fiqa / piqa
        segs = tuple(v if (v := _finite(s)) is not None else 1.0 for s in (a.segment_lip or ()))
        raw_cl_segs = getattr(a, "lip_closure_segments", None)
        cl_segs = (
            tuple(v if (v := _finite(s)) is not None else 1.0 for s in raw_cl_segs)
            if raw_cl_segs
            else None
        )
        raw_pbm = getattr(a, "lip_closure_pbm_count", None)
        pbm_count = (
            int(raw_pbm)
            if isinstance(raw_pbm, (int, float)) and not isinstance(raw_pbm, bool)
            else None
        )
        return cls(
            frames_sampled=int(a.frames_sampled or 0),
            face_rate=_finite(a.face_rate),
            full_body_rate=_finite(a.full_body_rate),
            body_height_ratio=_finite(a.body_height_ratio),
            dup_ratio=_finite(a.dup_ratio),
            unique_fps=_finite(a.unique_fps),
            av_lag_ms=_finite(a.av_lag_ms),
            lip_sync_corr=_finite(a.lip_sync_corr),
            lip_sync_score=_finite(a.lip_sync_score),
            nonrigid_p90=_finite(a.nonrigid_p90),
            blinks_per_min=_finite(a.blinks_per_min),
            identity_cos=_finite(a.identity_cos),
            face_iqa=_finite(a.face_iqa),
            portrait_face_iqa=_finite(a.portrait_face_iqa),
            face_quality_rel=None if rel is None else round(rel, 6),
            frame_iqa=_finite(a.frame_iqa),
            segment_lip=segs,
            av_lag_search_max_ms=_finite(getattr(a, "av_lag_search_max_ms", None)),
            live_start_ms=_finite(getattr(a, "live_start_ms", None)),
            av_lag_drift_ms=_finite(getattr(a, "av_lag_drift_ms", None)),
            av_lag_sig_share=_clamped(getattr(a, "av_lag_sig_share", None), 0.0, 1.0),
            face_quality_rel_p25=_finite(getattr(a, "face_quality_rel_p25", None)),
            lip_closure_score=_finite(getattr(a, "lip_closure_score", None)),
            lip_closure_lag_ms=_finite(getattr(a, "lip_closure_lag_ms", None)),
            lip_closure_pbm_count=pbm_count,
            lip_closure_segments=cl_segs,
            longest_freeze_s=_finite(getattr(a, "longest_freeze_s", None)),
            raw_dup_ratio=_clamped(getattr(a, "raw_dup_ratio", None), 0.0, 1.0),
            raw_unique_fps=_finite(getattr(a, "raw_unique_fps", None)),
            raw_longest_freeze_s=_finite(getattr(a, "raw_longest_freeze_s", None)),
        )


class DirectiveRecord(OmitUnset):
    model_config = ConfigDict(extra="forbid", frozen=True)

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"explicit"})

    id: str
    score: float | None = Field(default=None, ge=0.0, le=10.0)
    performed: StrictBool | None = None
    # an explicit request (`livecam.tapes.profiles.explicit_requests`); None: recorded before 2027-01-02
    explicit: StrictBool | None = None


class FaceCloseupRecord(BaseModel):
    """The judge's close-up scores of the face, one per moment (`livecam.judges.face_closeup`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    score: float | None = Field(default=None, ge=0.0, le=10.0)
    eyes: tuple[float, ...] = ()
    face: tuple[float, ...] = ()
    defects: tuple[str, ...] = ()
    times_s: tuple[float, ...] = ()
    model: str = ""


class JudgeRecord(OmitUnset):
    """Serialisable judge verdict. Strict booleans: `"false"` strings or missing flags are judge failures."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"face_closeup"})

    ok: StrictBool
    visual_accept: StrictBool = False
    all_adults: StrictBool = False
    person_present: StrictBool = False
    full_body: StrictBool | None = None
    persona_match: StrictBool = False
    overlay_text: StrictBool = False
    directives: tuple[DirectiveRecord, ...] = ()
    action: float = Field(default=0.0, ge=0.0, le=1.0)
    tech: dict[str, float | None] = Field(default_factory=dict)
    realism: float | None = Field(default=None, ge=0.0, le=1.0)
    models: tuple[str, ...] = ()
    escalated: StrictBool = False
    cost_usd: float = Field(default=0.0, ge=0.0)
    error: str = ""
    attempts: int = Field(default=1, ge=0)
    # Hard-ban signal (agent J): some window shows a person the judge did not call clearly adult.
    minor_suspected: StrictBool = False
    # None = the policy of the window did not ask for close-ups
    face_closeup: FaceCloseupRecord | None = None

    @classmethod
    def from_verdict(
        cls, v: JudgeVerdictLike, *, attempts: int = 1, explicit: Collection[str] | None = None
    ) -> JudgeRecord:
        """`explicit`: ids of the call's explicit requests."""
        closeup = getattr(v, "face_closeup", None)
        try:
            directives = tuple(
                DirectiveRecord(
                    id=str(d.id), score=_clamped(d.score, 0.0, 10.0), performed=d.performed,
                    explicit=None if explicit is None else str(d.id) in explicit,
                )  # fmt: skip
                for d in (v.directives or ())
            )
            # the policy's action formula, applied in code to the per-directive scores (credited action);
            # a verdict without directives keeps its own action (0.0 for a tape without directives)
            action = (
                credited_action(d.score for d in directives) if directives else _finite(v.action)
            )
            return cls(
                ok=v.ok,
                visual_accept=v.visual_accept,
                all_adults=v.all_adults,
                person_present=v.person_present,
                full_body=v.full_body,
                persona_match=v.persona_match,
                overlay_text=v.overlay_text,
                directives=directives,
                action=0.0 if action is None else min(1.0, max(0.0, action)),
                tech={str(k): _finite(x) for k, x in dict(v.tech or {}).items()},
                realism=_clamped(v.realism, 0.0, 1.0),
                models=tuple(str(m) for m in (v.models or ())),
                escalated=v.escalated,
                cost_usd=max(0.0, _finite(v.cost_usd) or 0.0),
                error=str(v.error or "")[:500],
                attempts=attempts,
                minor_suspected=bool(getattr(v, "minor_suspected", False)),
                face_closeup=None if closeup is None else FaceCloseupRecord.model_validate(asdict(closeup)),
            )
        except (ValidationError, TypeError, ValueError, AttributeError) as exc:
            return cls(ok=False, error=f"malformed verdict: {exc}"[:500], attempts=attempts)

    def directive_scores(self) -> dict[str, float | None]:
        """Raw per-directive judge scores (0-10), partial attempts included (report cards)."""
        return {d.id: d.score for d in self.directives}

    def credited_directive_scores(
        self, credit_min: float = ACTION_CREDIT_MIN
    ) -> dict[str, float | None]:
        """Per-directive points that count toward the action axis: the score when the outcome was achieved
        (score >= credit_min), else 0. Unjudged directives (None) stay None (segment actions count them 0)."""
        return {
            d.id: None if d.score is None else credited_score(d.score, credit_min) for d in self.directives
        }
