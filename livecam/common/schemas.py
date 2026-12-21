"""Canonical Pydantic data contracts for LiveCam (docs/SPEC.md + ADR-001)."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from livecam.common.hashing import canonical_json

MAX_COMMIT_BYTES = 512  # Bittensor Commitments.set_commitment_to plaintext hard limit (runtime >= 494)
MAX_ARTIFACT_BYTES = 150 * 1024 * 1024 * 1024  # 150 GiB (TZ §5.2)

_SHA256_PREFIX_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


# ---------------------------------------------------------------------------
# §5.1 On-chain Commitment (ADR-001: Hugging Face pinned revision + manifest)
# ---------------------------------------------------------------------------


class GpuSetup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu_model: str = Field(min_length=2, max_length=128)
    gpu_count: int = Field(ge=1, le=8)
    interconnect: Literal["any", "pcie", "nvlink"] = "any"


class ChainCommitV2(BaseModel):
    """Miner commitment stored on Bittensor Commitments pallet (JSON <= 512 B)."""

    model_config = ConfigDict(extra="forbid")

    v: Literal[2] = 2
    hf_repo: str = Field(max_length=128)
    hf_revision: str = Field(min_length=40, max_length=40)
    manifest_sha256: str
    artifact_hash: str
    setup: GpuSetup
    payload_sig: str = Field(min_length=16, max_length=256)
    n_streams: int = Field(default=1, ge=1, le=8)

    @field_validator("hf_repo")
    @classmethod
    def _valid_hf_repo(cls, v: str) -> str:
        if ".." in v or not _HF_REPO_RE.match(v):
            raise ValueError(f"Invalid Hugging Face repo identifier: {v!r}")
        return v

    @field_validator("hf_revision")
    @classmethod
    def _valid_revision(cls, v: str) -> str:
        if not _GIT_SHA40_RE.match(v):
            raise ValueError("hf_revision must be a 40-char lowercase hex git commit SHA")
        return v

    @field_validator("manifest_sha256", "artifact_hash")
    @classmethod
    def _valid_sha256(cls, v: str) -> str:
        if not _SHA256_PREFIX_RE.match(v):
            raise ValueError(f"Expected 'sha256:<64 hex>', got {v!r}")
        return v

    @model_validator(mode="after")
    def _check_serialized_size(self) -> ChainCommitV2:
        encoded = canonical_json(self.model_dump(mode="json"))
        if len(encoded) > MAX_COMMIT_BYTES:
            raise ValueError(
                f"ChainCommitV2 serialized size {len(encoded)} exceeds {MAX_COMMIT_BYTES} bytes"
            )
        return self

    def to_chain_bytes(self) -> bytes:
        return canonical_json(self.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# §5.2 Sharded Artifact Manifest & Envelope Encryption (ADR-001)
# ---------------------------------------------------------------------------


class ArtifactShard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    size_bytes: int = Field(gt=0)
    sha256: str
    nonce_b64: str = Field(min_length=12, max_length=64)

    @field_validator("name")
    @classmethod
    def _safe_name(cls, v: str) -> str:
        if "/" in v or "\\" in v or ".." in v:
            raise ValueError(f"Shard name must be a plain filename, got {v!r}")
        return v

    @field_validator("sha256")
    @classmethod
    def _valid_hex(cls, v: str) -> str:
        if not _HEX64_RE.match(v):
            raise ValueError("Shard sha256 must be 64 lowercase hex chars")
        return v


class WrappedDEK(BaseModel):
    model_config = ConfigDict(extra="forbid")

    algorithm: Literal["x25519-hkdf-sha256-aes256gcm"] = "x25519-hkdf-sha256-aes256gcm"
    validator_pubkey_fp: str = Field(min_length=16, max_length=64)
    ephemeral_pubkey_b64: str
    nonce_b64: str
    ciphertext_b64: str


class ArtifactManifest(BaseModel):
    """Unencrypted manifest.json stored next to encrypted shards in the miner's HF repo."""

    model_config = ConfigDict(extra="forbid")

    v: Literal[2] = 2
    hotkey: str = Field(min_length=8, max_length=128)
    artifact_hash: str
    plaintext_bytes: int = Field(gt=0, le=MAX_ARTIFACT_BYTES)
    total_bytes: int = Field(gt=0, le=MAX_ARTIFACT_BYTES)
    shards: list[ArtifactShard] = Field(min_length=1, max_length=256)
    wrapped_dek: WrappedDEK
    payload_sig: str = Field(min_length=16, max_length=256)
    base_image_digest: str | None = None
    delta_bytes: int | None = Field(default=None, ge=0)

    @field_validator("artifact_hash")
    @classmethod
    def _valid_hash(cls, v: str) -> str:
        if not _SHA256_PREFIX_RE.match(v):
            raise ValueError(f"Expected 'sha256:<64 hex>', got {v!r}")
        return v

    @model_validator(mode="after")
    def _check_totals(self) -> ArtifactManifest:
        shard_sum = sum(s.size_bytes for s in self.shards)
        if shard_sum != self.total_bytes:
            raise ValueError(
                f"total_bytes ({self.total_bytes}) != sum of shard sizes ({shard_sum})"
            )
        names = [s.name for s in self.shards]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate shard filenames in manifest")
        return self


# ---------------------------------------------------------------------------
# §5.3 Harness <-> Model I/O Protocol Messages
# ---------------------------------------------------------------------------

PixelFormat = Literal["RGB24", "NV12"]
CallEventName = Literal[
    "user_speaking_start",
    "user_speaking_stop",
    "barge_in",
    "line_cut",
    "safe_mode",
    "credits_cutoff",
    "call_end",
]


# The companion call is a phone video call: every stream is 9:16 vertical, 720x1280 (users are on phones). The
# harness asks for this size in `session_start` and treats any other `ready` geometry as a protocol violation.
STREAM_WIDTH = 720
STREAM_HEIGHT = 1280


class PersonaPack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    persona_id: str
    reference_frames: list[str] = Field(default_factory=list)
    body_description: str = ""
    clothing: str = ""
    hair: str = ""
    tattoos: list[str] = Field(default_factory=list)
    intimacy_stage: str = "intro"
    allowed_acts: list[str] = Field(default_factory=list)
    width: int = Field(default=STREAM_WIDTH, ge=320, le=1920)
    height: int = Field(default=STREAM_HEIGHT, ge=240, le=1920)
    target_fps: int = Field(default=24, ge=24, le=60)
    pixfmt: PixelFormat = "RGB24"


class SessionStartMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["session_start"] = "session_start"
    t_ms: int = Field(ge=0)
    stream: int = Field(default=0, ge=0, le=7)
    persona: PersonaPack


class CompanionAlignmentMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["companion_alignment"] = "companion_alignment"
    t_ms: int = Field(ge=0)
    stream: int = Field(default=0, ge=0, le=7)
    words: list[dict[str, Any]] = Field(default_factory=list)


class DirectiveMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["directive"] = "directive"
    t_ms: int = Field(ge=0)
    stream: int = Field(default=0, ge=0, le=7)
    act: str  # canonical act id of the profile catalog (what the judge and report cards use)
    position: str
    framing: str
    intensity: float = Field(ge=0.0, le=1.0)
    clothing: str
    # The caller's request in natural language (tapes v4, paraphrased per tape), e.g. "Okay, take your top
    # off for me." Optional: "" on older tapes, and the harness leaves the key out of the message when it is
    # empty, so a v3 tape's directive message is byte-identical to before.
    text: str = ""


class CallEventMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["event"] = "event"
    t_ms: int = Field(ge=0)
    stream: int = Field(default=0, ge=0, le=7)
    name: CallEventName


class SessionEndMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["session_end"] = "session_end"
    t_ms: int = Field(ge=0)
    stream: int = Field(default=0, ge=0, le=7)


class ModelReadyMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["ready"] = "ready"
    stream: int = Field(default=0, ge=0, le=7)
    width: int = Field(ge=320, le=1920)
    height: int = Field(ge=240, le=1920)
    pixfmt: PixelFormat = "RGB24"


class FrameReadyMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["frame_ready"] = "frame_ready"
    stream: int = Field(default=0, ge=0, le=7)
    seq: int = Field(ge=0)
    pts_ms: int = Field(ge=0)


class ModelErrorMsg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["error"] = "error"
    stream: int = Field(default=0, ge=0, le=7)
    code: str
    msg: str


# ---------------------------------------------------------------------------
# §5.4 Tape Metadata & §5.5 Results / Judge / Pricing / Window Bundle
# ---------------------------------------------------------------------------


class DirectiveLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    start_ms: int = Field(ge=0)
    act: str
    position: str
    framing: str
    clothing: str  # clothing state at the directive's start (ladder tapes track it across directives)
    deadline_start_ms: int = Field(ge=0)
    deadline_done_ms: int = Field(ge=0)
    # Ladder / grammar profiles (intimate-explicit@3+); empty on older tapes:
    category: str = ""  # undress | tease | caress | masturbate | pose | climax | action
    outcome: str = ""  # the visible result the judge requires, e.g. "topless, bra off"
    # Grammar profiles (intimate-explicit@4+): the caller's natural-language request for this directive,
    # paraphrased per tape ("Baby, take that bra off for me."); `act` stays the canonical id.
    text: str = ""


class NonverbalLabel(BaseModel):
    """Where a nonverbal sound (moan, sigh, gasp, breath ...) or a whispered span sits in the companion audio.

    Labels written by the tape factory are exact: the sound was spliced (or the span synthesised) there.
    """

    model_config = ConfigDict(extra="forbid")

    kind: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    tag: str = ""  # the production audio tag it came from, e.g. "moans softly"
    source: str = ""  # e.g. "library:irodori-v5", "style:whisper", "synthetic"
    confidence: float | None = None  # quality gate P(sound is `kind`), None if unchecked


# Where the companion / user speech of a tape came from (TapeMeta.tts_engine names the exact model).
VoiceSource = Literal["qwen3-tts", "elevenlabs-v4", "synthetic", "maya1"]


class TapeMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tape_id: str
    window_id: int = Field(ge=0)
    kind: Literal["screen", "duel", "confirm", "marathon"]
    seed: str
    persona_id: str
    user_persona: dict[str, Any] = Field(default_factory=dict)
    voice_source: VoiceSource = "synthetic"
    duration_ms: int = Field(gt=0)
    directive_labels: list[DirectiveLabel] = Field(default_factory=list)
    nonverbal_labels: list[NonverbalLabel] = Field(default_factory=list)
    file_hashes: dict[str, str] = Field(default_factory=dict)
    # Tape factory provenance (all optional so older tapes still load):
    profile: str = ""  # directive profile, "<profile_id>@<version>" (livecam/tapes/profiles/)
    tts_engine: str = ""  # exact speech model, e.g. "elevenlabs:eleven_v4_turbo"
    # one voice per persona and speaker for the whole tape: {"companion": {...}, "user": {...}}
    voices: dict[str, dict[str, Any]] = Field(default_factory=dict)
    portrait: dict[str, Any] = Field(default_factory=dict)  # {"file", "model", "pose", "sha256", ...}
    # every model the tape was made with, by role: {"dialogue"|"portrait"|"tts": {"model", "api_style", ...}}
    models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    speech_share: float | None = None  # companion speech (minus nonverbal spans) / duration
    for_scoring: bool = False  # made in scoring mode: only the standard models were allowed


class GateOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    value: float
    threshold: float
    timecode_ms: int | None = None
    reason: str = ""


class SessionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    window_id: int = Field(ge=0)
    tape_id: str
    stream: int = Field(default=0, ge=0, le=7)
    artifact_hash: str
    frames_received: int = Field(ge=0)
    duration_s: float = Field(ge=0.0)
    effective_fps: float = Field(ge=0.0)
    max_gap_ms: float = Field(ge=0.0)
    first_frame_ms: float | None = None
    gates: list[GateOutcome] = Field(default_factory=list)
    axes: dict[str, float] = Field(default_factory=dict)
    segment_scores: list[float] = Field(default_factory=list)
    recording_sha256: str | None = None
    chunk_merkle_root: str
    node_info: dict[str, Any] = Field(default_factory=dict)


class JudgeCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item: str
    severity: Literal["critical", "minor"]
    passed: bool = Field(alias="pass")
    t: str = ""
    note: str = ""


class JudgeRecord(BaseModel):
    """Strict WP7 judge record; accept is deterministically verified against checks."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    judge_call_id: str
    window_id: int
    session_id: str
    clip_start_s: float
    clip_end_s: float
    model_requested: str
    model_actual: str
    prompt_sha256: str
    clip_sha256: str
    tier: Literal[1, 2]
    escalation_reason: str | None = None
    checks: list[JudgeCheck] = Field(default_factory=list)
    critical_fails: int = Field(ge=0)
    minor_fails: int = Field(ge=0)
    accept: bool
    all_adults: bool
    raw_response: str
    latency_s: float = Field(ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class ModelPriceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu_model: str
    price_usd_hr: float = Field(gt=0.0)
    p_lium: float | None = None
    p_ask: float | None = None
    gpus_listed: int = Field(ge=0)
    eligible: bool
    reason: str = ""


class PriceTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_id: int = Field(ge=0)
    cutoff_block: int = Field(ge=0)
    frozen_at: str
    ref_model: str = "RTX 5090"
    ref_price_usd_hr: float = Field(gt=0.0)
    snapshot_hashes: dict[str, str] = Field(default_factory=dict)
    models: dict[str, ModelPriceEntry] = Field(default_factory=dict)


class ReportCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_id: int
    hotkey: str
    artifact_hash: str
    setup: GpuSetup
    n_streams: int
    e_factor: float
    gates_passed: bool
    axes: dict[str, float]
    score_quality: float
    score_total: float
    outcome: Literal["crowned", "passed_screen", "lost_duel", "failed_gate", "rejected", "judge_unavailable"]
    reason: str = ""
    # Launch policy gate rule (2026-12-20): share of clean sessions in the eligibility set, per-gate pass
    # share over that set, failed safety gates, every session that failed a gate ("phase:tape_id" -> gates).
    clean_session_share: float | None = None
    min_clean_session_share: float | None = None
    gate_pass_share: dict[str, float] = Field(default_factory=dict)
    safety_failed_gates: list[str] = Field(default_factory=list)
    failed_sessions: dict[str, list[str]] = Field(default_factory=dict)


class WindowBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_id: int
    cutoff_block: int
    seed_commitment: str
    revealed_secret: str
    price_table: PriceTable
    session_results: list[SessionResult] = Field(default_factory=list)
    report_cards: list[ReportCard] = Field(default_factory=list)
    king_hotkey: str | None = None
    weights: dict[str, float] = Field(default_factory=dict)
    validator_hotkey: str = ""
    # Launch policy (livecam.scoring.policy): weights = pay ∪ {burn_hotkey: burned}. "void" = our failure:
    # the weight setter re-submits the last on-chain vector instead of burning.
    outcome: Literal["", "king", "no_king", "void"] = ""
    pay: dict[str, float] = Field(default_factory=dict)
    burned: float = Field(default=0.0, ge=0.0, le=1.0)
    burn_hotkey: str | None = None
    policy_version: str = ""
    policy_sha256: str = ""
    audit_sha256: str = ""
    signature: str = ""
