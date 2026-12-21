"""WP10 signed WindowBundle publisher & deterministic CPU-only audit replay verifier."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from livecam.common.hashing import canonical_json, sha256_bytes, sha256_prefixed
from livecam.common.schemas import ReportCard, WindowBundle
from livecam.obs.logger import ObsLogger
from livecam.pricing.formula import quote_setup
from livecam.safety.policy_gates import PolicyScanReceipt
from livecam.scoring.crown import ConfirmedWinner, LadderState, compute_ladder_weights, select_new_king
from livecam.scoring.duel import evaluate_duel
from livecam.storage.store import ObjectStore


class AuditChallengerInput(BaseModel):
    """Per-challenger logged inputs needed to replay WP8 on a clean CPU machine."""

    model_config = ConfigDict(extra="forbid")

    hotkey: str
    artifact_hash: str
    commit_block: int
    gpu_model: str
    gpu_count: int = Field(ge=1, le=8)
    n_streams: int = Field(ge=1, le=8)
    gates_passed: bool
    duel_tape_segments: list[list[float]]
    axes: dict[str, float]
    confirm_passed: bool = True
    confirm_tape_segments: list[list[float]] | None = None
    confirm_axes: dict[str, float] | None = None


class WindowAuditInputs(BaseModel):
    """Complete deterministic replay payload published alongside WindowBundle (TZ WP10, M14)."""

    model_config = ConfigDict(extra="forbid")

    window_id: int
    cutoff_block_hash: str
    king_hotkey: str | None
    prev_king_hotkey: str | None = None
    prev_prev_king_hotkey: str | None = None
    king_crowned_window: int = 0
    king_gpu_model: str = "RTX 5090"
    king_gpu_count: int = 1
    king_n_streams: int = 1
    king_duel_tape_segments: list[list[float]]
    king_axes: dict[str, float]
    king_confirm_tape_segments: list[list[float]] | None = None
    king_confirm_axes: dict[str, float] | None = None
    registered_at_close: list[str]
    owner_hotkeys: list[str] = Field(default_factory=list)
    challengers: list[AuditChallengerInput] = Field(default_factory=list)
    n_resamples: int = Field(default=10_000, ge=100)


@dataclass(frozen=True)
class BundleVerificationResult:
    ok: bool
    recomputed_king: str | None
    recomputed_weights: dict[str, float]
    errors: tuple[str, ...] = ()


def make_seed_commitment(revealed_secret: str) -> str:
    """Commit hash published BEFORE the window: sha256(secret)."""
    return sha256_prefixed(revealed_secret.encode("utf-8"))


def derive_window_seed(cutoff_block_hash: str, revealed_secret: str) -> str:
    """Derive deterministic window seed H(blockhash(cut-off) || secret) per TZ WP4."""
    return sha256_bytes(f"{cutoff_block_hash}:{revealed_secret}".encode())


def _bundle_signable_bytes(bundle: WindowBundle) -> bytes:
    data = bundle.model_dump(mode="json")
    data["signature"] = ""
    return canonical_json(data)


def publish_public_clip(
    public_store: ObjectStore,
    *,
    key: str,
    clip_bytes: bytes,
    policy_receipt: PolicyScanReceipt | None,
    content_type: str = "video/mp4",
) -> str:
    """Publish a clip to R2_BUCKET_PUBLIC ONLY with a passing PolicyScanReceipt (TZ §9 #20/#35)."""
    if policy_receipt is None:
        raise PermissionError("Refusing to publish clip without a mandatory PolicyScanReceipt")
    if not policy_receipt.all_passed or policy_receipt.frames_scanned <= 0:
        raise PermissionError(
            f"Refusing to publish clip {key!r}: policy scan failed (receipt={policy_receipt.receipt_sha256})"
        )
    public_store.put_bytes(key, clip_bytes, content_type=content_type)
    return sha256_bytes(clip_bytes)


def publish_window_bundle(
    store: ObjectStore,
    bundle: WindowBundle,
    audit_inputs: WindowAuditInputs,
    *,
    signer: Callable[[bytes], str] | None = None,
    require_cryptographic_signer: bool = False,
    logger: ObsLogger | None = None,
) -> tuple[WindowBundle, str]:
    """Sign and publish WindowBundle, audit inputs, and ReportCards in one atomic window close."""
    if require_cryptographic_signer and signer is None:
        raise ValueError("Refusing to publish WindowBundle without a cryptographic signer")
    signable = _bundle_signable_bytes(bundle)
    sig = signer(signable) if signer is not None else sha256_prefixed(signable)
    signed_bundle = bundle.model_copy(update={"signature": sig})

    prefix = f"windows/{bundle.window_id}"
    bundle_bytes = canonical_json(signed_bundle.model_dump(mode="json"))
    audit_bytes = canonical_json(audit_inputs.model_dump(mode="json"))

    store.put_bytes(f"{prefix}/window_bundle.json", bundle_bytes, content_type="application/json")
    store.put_bytes(f"{prefix}/audit_inputs.json", audit_bytes, content_type="application/json")

    for rc in signed_bundle.report_cards:
        rc_bytes = canonical_json(rc.model_dump(mode="json"))
        store.put_bytes(
            f"{prefix}/report_cards/{rc.hotkey}.json",
            rc_bytes,
            content_type="application/json",
        )

    bundle_sha = sha256_bytes(bundle_bytes)
    if logger is not None:
        logger.log(
            "publish",
            "publish.bundle.written",
            window_id=bundle.window_id,
            block=bundle.cutoff_block,
            hotkey=signed_bundle.king_hotkey,
            reason=f"published signed WindowBundle for window {bundle.window_id}",
            inputs={
                "bundle_sha256": bundle_sha,
                "report_cards_count": len(signed_bundle.report_cards),
                "king_hotkey": signed_bundle.king_hotkey,
            },
        )
    return signed_bundle, bundle_sha


def verify_window_bundle(
    bundle: WindowBundle,
    audit_inputs: WindowAuditInputs,
    *,
    verifier: Callable[[bytes, str], bool] | None = None,
) -> BundleVerificationResult:
    """Deterministically replay a closed window on CPU and verify crown & weights bit-for-bit."""
    errors: list[str] = []

    # 1. Verify seed commitment matches revealed secret
    expected_commit = make_seed_commitment(bundle.revealed_secret)
    if bundle.seed_commitment != expected_commit:
        errors.append(
            f"seed commitment mismatch: bundle={bundle.seed_commitment} != sha256(secret)={expected_commit}"
        )

    # 2. Verify bundle signature
    signable = _bundle_signable_bytes(bundle)
    if verifier is not None:
        if not verifier(signable, bundle.signature):
            errors.append("bundle cryptographic signature verification failed")
    else:
        if bundle.signature != sha256_prefixed(signable):
            errors.append("bundle integrity hash mismatch")

    # 3. Replay all duels and confirmation using frozen PriceTable + WP8
    window_seed = derive_window_seed(audit_inputs.cutoff_block_hash, bundle.revealed_secret)
    ladder = LadderState(
        king=audit_inputs.king_hotkey,
        prev_king=audit_inputs.prev_king_hotkey,
        prev_prev_king=audit_inputs.prev_prev_king_hotkey,
        king_crowned_window=audit_inputs.king_crowned_window,
    )
    reign_windows = ladder.reign_windows(bundle.window_id)

    ref_price = bundle.price_table.ref_price_usd_hr
    king_price_entry = bundle.price_table.models.get(audit_inputs.king_gpu_model)
    king_q = quote_setup(
        gpu_model=audit_inputs.king_gpu_model,
        gpu_count=audit_inputs.king_gpu_count,
        n_streams=audit_inputs.king_n_streams,
        price_usd_hr=king_price_entry.price_usd_hr if king_price_entry else ref_price,
        ref_price_usd_hr=ref_price,
        gpus_listed=king_price_entry.gpus_listed if king_price_entry else 100,
    )
    e_king = king_q.e_factor or 1.0

    num_duelists = max(1, len(audit_inputs.challengers))
    confirmed_winners: list[ConfirmedWinner] = []

    for chal in audit_inputs.challengers:
        p_entry = bundle.price_table.models.get(chal.gpu_model)
        cq = quote_setup(
            gpu_model=chal.gpu_model,
            gpu_count=chal.gpu_count,
            n_streams=chal.n_streams,
            price_usd_hr=p_entry.price_usd_hr if p_entry else None,
            ref_price_usd_hr=ref_price,
            gpus_listed=p_entry.gpus_listed if p_entry else 0,
        )
        if not cq.eligible or cq.e_factor is None:
            continue

        duel_dec = evaluate_duel(
            king_tape_segments=audit_inputs.king_duel_tape_segments,
            challenger_tape_segments=chal.duel_tape_segments,
            king_axes=audit_inputs.king_axes,
            challenger_axes=chal.axes,
            e_king=e_king,
            e_challenger=cq.e_factor,
            gates_passed=chal.gates_passed,
            seed=f"{window_seed}:duel:{chal.hotkey}",
            total_duel_tapes=len(audit_inputs.king_duel_tape_segments),
            king_reign_windows=reign_windows,
            num_duelists_in_window=num_duelists,
            n_resamples=audit_inputs.n_resamples,
        )
        if not duel_dec.won or not chal.confirm_passed:
            continue

        # Confirmation pass if confirm tapes provided; otherwise use duel LCB
        confirm_lcb = duel_dec.dq.lcb if duel_dec.dq is not None else 0.0
        if chal.confirm_tape_segments is not None and audit_inputs.king_confirm_tape_segments is not None:
            conf_dec = evaluate_duel(
                king_tape_segments=audit_inputs.king_confirm_tape_segments,
                challenger_tape_segments=chal.confirm_tape_segments,
                king_axes=audit_inputs.king_confirm_axes or audit_inputs.king_axes,
                challenger_axes=chal.confirm_axes or chal.axes,
                e_king=e_king,
                e_challenger=cq.e_factor,
                gates_passed=chal.gates_passed and chal.confirm_passed,
                seed=f"{window_seed}:confirm:{chal.hotkey}",
                total_duel_tapes=len(audit_inputs.king_confirm_tape_segments),
                king_reign_windows=reign_windows,
                num_duelists_in_window=1,
                n_resamples=audit_inputs.n_resamples,
            )
            if not conf_dec.won:
                continue
            if conf_dec.outcome == "win_price" and conf_dec.ds is not None:
                confirm_lcb = conf_dec.ds.lcb
            elif conf_dec.dq is not None:
                confirm_lcb = conf_dec.dq.lcb
        elif duel_dec.outcome == "win_price" and duel_dec.ds is not None:
            confirm_lcb = duel_dec.ds.lcb

        confirmed_winners.append(
            ConfirmedWinner(
                hotkey=chal.hotkey,
                artifact_hash=chal.artifact_hash,
                confirmed_lcb=confirm_lcb,
                commit_block=chal.commit_block,
                win_path=duel_dec.outcome,
            )
        )

    crown = select_new_king(
        confirmed_winners,
        ladder,
        window_id=bundle.window_id,
        registered_at_close=audit_inputs.registered_at_close,
    )
    recomputed_weights = compute_ladder_weights(
        crown.new_ladder,
        registered_hotkeys=audit_inputs.registered_at_close,
        owner_hotkeys=audit_inputs.owner_hotkeys,
    )

    if crown.crowned_hotkey != bundle.king_hotkey:
        errors.append(f"king mismatch: recomputed={crown.crowned_hotkey} vs bundle={bundle.king_hotkey}")
    if recomputed_weights != bundle.weights:
        errors.append(f"weights mismatch: recomputed={recomputed_weights} vs bundle={bundle.weights}")

    return BundleVerificationResult(
        ok=len(errors) == 0,
        recomputed_king=crown.crowned_hotkey,
        recomputed_weights=recomputed_weights,
        errors=tuple(errors),
    )


def load_bundle_from_dir(bundle_dir: Any) -> tuple[WindowBundle, WindowAuditInputs]:
    """Load window_bundle.json and audit_inputs.json from a local directory."""
    from pathlib import Path

    root = Path(bundle_dir)
    bundle = WindowBundle.model_validate(
        json.loads((root / "window_bundle.json").read_text(encoding="utf-8"))
    )
    audit = WindowAuditInputs.model_validate(
        json.loads((root / "audit_inputs.json").read_text(encoding="utf-8"))
    )
    return bundle, audit


def build_report_card(
    *,
    window_id: int,
    hotkey: str,
    artifact_hash: str,
    gpu_model: str,
    gpu_count: int,
    n_streams: int,
    e_factor: float,
    gates_passed: bool,
    axes: dict[str, float],
    score_quality: float,
    score_total: float,
    outcome: Any,
    reason: str = "",
) -> ReportCard:
    """Convenience constructor for ReportCard."""
    from livecam.common.schemas import GpuSetup

    return ReportCard(
        window_id=window_id,
        hotkey=hotkey,
        artifact_hash=artifact_hash,
        setup=GpuSetup(gpu_model=gpu_model, gpu_count=gpu_count, interconnect="any"),
        n_streams=n_streams,
        e_factor=e_factor,
        gates_passed=gates_passed,
        axes=axes,
        score_quality=score_quality,
        score_total=score_total,
        outcome=outcome,
        reason=reason,
    )
