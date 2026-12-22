"""WP1 Weights Sidecar: window decision -> Bittensor v11 CommitWeights/SetWeights.

Rules (sim/docs/validator-best-practices.md §4.2–4.4):
- never burn or zero weights because of OUR failure (no verified decision, void window, R2/judge/config
  failure): re-submit the last on-chain vector of our validator, or send nothing;
- only a verified window decision ("king" / "no_king") produces a new vector; the burned share is carried
  explicitly on the burn hotkey (SN136 UID 24) and the whole vector is refused if the burn hotkey or a
  payee is not registered (otherwise the chain renormalises the burn onto miners, SN56 rule);
- owner hotkeys other than the burn hotkey never receive weight;
- after submission, verify on chain: `TimelockedWeightCommits` right after the commit, `Weights` after reveal
  ("the SDK return value is the submitter reporting on itself; storage is the only proof", SN19).
"""

from __future__ import annotations

import struct
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from livecam.common.schemas import WindowBundle
from livecam.obs.indexer import IndexedNeuron
from livecam.obs.logger import ObsLogger
from livecam.scoring.crown import LadderState, compute_ladder_weights

WeightsMode = Literal["commit", "set"]
WeightPlanKind = Literal["window", "resubmit_last", "nothing"]
LandedPhase = Literal["commit", "reveal", "set"]
U16_TOLERANCE = 5e-4  # normalised-fraction tolerance for max-upscaled u16 storage


@dataclass(frozen=True)
class PreparedWeights:
    """Validated, float32-quantized weight vector ready for Bittensor v11 intents."""

    netuid: int
    version_key: int
    uids: tuple[int, ...]
    weights: tuple[float, ...]
    hotkey_weights: dict[str, float]
    king_uid: int | None
    mode: WeightsMode


@dataclass(frozen=True)
class WeightsSubmissionResult:
    """Outcome of planning and optionally executing a weights intent."""

    prepared: PreparedWeights
    planned_ok: bool
    executed: bool
    success: bool
    tx_hash: str | None = None
    reason: str = ""
    warnings: tuple[str, ...] = ()


def _to_float32(val: float) -> float:
    """Round Python float64 through IEEE-754 float32 before u16 quantization (bittensor-v11)."""
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def quantize_weights_u16(weights: Mapping[int, float]) -> tuple[list[int], list[float]]:
    """Sort by UID, cast weights to float32, and normalize to sum to 1.0."""
    if not weights:
        return [], []
    positive = [(uid, _to_float32(w)) for uid, w in sorted(weights.items()) if w > 0.0]
    if not positive:
        return [], []
    total = sum(w for _, w in positive)
    uids = [uid for uid, _ in positive]
    norm = [_to_float32(w / total) for _, w in positive]
    return uids, norm


def prepare_ladder_weights(
    *,
    netuid: int,
    ladder: LadderState,
    neurons: Collection[IndexedNeuron],
    local_version_key: int,
    chain_version_key: int,
    owner_hotkeys: Collection[str] = (),
    banned_hotkeys: Collection[str] = (),
    mode: WeightsMode = "commit",
    logger: ObsLogger | None = None,
    window_id: int | None = None,
    burn_hotkey: str | None = None,
) -> PreparedWeights:
    """Validate version_key and build float32 UID/weight vectors from a ladder (legacy path).

    Owner hotkeys never receive weight: their seat goes to `burn_hotkey` when given (else collapses into the
    king). An empty ladder no longer raises: it yields an empty vector (`uids == ()`), which
    `submit_weights` refuses to send; the caller re-submits the last on-chain vector
    (`select_weight_vector`).

    Raises:
        ValueError: if local_version_key < chain_version_key (would silently drop on reveal).
    """
    if local_version_key < chain_version_key:
        msg = (
            f"Refusing to set weights: local version_key={local_version_key} < "
            f"chain WeightsVersionKey={chain_version_key} (reveal would be silently dropped)"
        )
        if logger is not None:
            logger.log(
                "chain",
                "chain.weights.rejected",
                level="error",
                window_id=window_id,
                reason=msg,
                inputs={
                    "error_code": "stale_version_key",
                    "version_key": local_version_key,
                    "chain_version_key": chain_version_key,
                },
            )
        raise ValueError(msg)

    hk_to_uid = {n.hotkey: n.uid for n in neurons}
    owners_in_ladder = [
        hk
        for hk in (ladder.king, ladder.prev_king, ladder.prev_prev_king)
        if hk is not None and hk in set(owner_hotkeys) and hk != burn_hotkey
    ]
    if owners_in_ladder and logger is not None:
        logger.log(
            "chain",
            "chain.weights.rejected",
            level="warning",
            window_id=window_id,
            reason=f"owner hotkey(s) {owners_in_ladder} in ladder: their seat never receives weight",
            inputs={"error_code": "owner_seat_dropped", "version_key": local_version_key},
        )
    burn_ok = burn_hotkey is not None and burn_hotkey in hk_to_uid
    hk_weights = compute_ladder_weights(
        ladder,
        registered_hotkeys=hk_to_uid.keys(),
        owner_hotkeys=owner_hotkeys,
        banned_hotkeys=banned_hotkeys,
        burn_hotkey=burn_hotkey if burn_ok else None,
    )

    if not hk_weights:
        msg = "No registered, non-banned ladder hotkeys: empty vector (re-submit the last on-chain vector)"
        if logger is not None:
            logger.log(
                "chain",
                "chain.weights.rejected",
                level="warning",
                window_id=window_id,
                reason=msg,
                inputs={"error_code": "empty_ladder", "version_key": local_version_key},
            )

    uid_map = {hk_to_uid[hk]: w for hk, w in hk_weights.items() if hk in hk_to_uid}
    uids, norm_weights = quantize_weights_u16(uid_map)
    king_uid = hk_to_uid.get(ladder.king) if ladder.king is not None else None

    prepared = PreparedWeights(
        netuid=netuid,
        version_key=local_version_key,
        uids=tuple(uids),
        weights=tuple(norm_weights),
        hotkey_weights=hk_weights,
        king_uid=king_uid,
        mode=mode,
    )
    if logger is not None:
        logger.log(
            "chain",
            "chain.weights.planned",
            window_id=window_id,
            reason=f"prepared {len(uids)} ladder weights (mode={mode})",
            inputs={
                "version_key": local_version_key,
                "uids_count": len(uids),
                "king_uid": king_uid,
                "mode": mode,
            },
        )
    return prepared


def build_weights_intent(prepared: PreparedWeights, *, mechid: int = 0) -> Any:
    """Create a Bittensor v11 CommitWeights or SetWeights intent."""
    import bittensor as bt

    if prepared.mode == "commit":
        return bt.CommitWeights(
            netuid=prepared.netuid,
            uids=list(prepared.uids),
            weights=list(prepared.weights),
            mechid=mechid,
            version_key=prepared.version_key,
        )
    return bt.SetWeights(
        netuid=prepared.netuid,
        uids=list(prepared.uids),
        weights=list(prepared.weights),
        mechid=mechid,
        version_key=prepared.version_key,
    )


def read_chain_weights_version_key(subtensor: Any, netuid: int) -> int:
    """Read live WeightsVersionKey from SubtensorModule storage."""
    import bittensor as bt

    val = subtensor.query(bt.storage.SubtensorModule.WeightsVersionKey, [netuid])
    return int(val or 0)


def submit_weights(
    subtensor: Any,
    wallet: Any,
    prepared: PreparedWeights,
    *,
    dry_run: bool = True,
    mechid: int = 0,
    proxy_for: str | None = None,
    proxy_type: str | None = None,
    logger: ObsLogger | None = None,
    window_id: int | None = None,
) -> WeightsSubmissionResult:
    """Plan and optionally execute a Bittensor v11 weights intent.

    Always runs `subtensor.plan(intent, wallet)` first (SDK v11 safety rule).
    Supports `Validate` / `Weights` proxy delegation via `proxy_for` so the
    owner/validator hotkey (which holds SN51 gamma) never needs to sit on a VPS.
    """
    if not prepared.uids:
        return WeightsSubmissionResult(
            prepared=prepared,
            planned_ok=False,
            executed=False,
            success=False,
            reason="empty weight vector: nothing sent (keep / re-submit the last on-chain vector)",
        )
    intent = build_weights_intent(prepared, mechid=mechid)
    exec_kwargs: dict[str, Any] = {}
    if proxy_for is not None:
        exec_kwargs["proxy_for"] = proxy_for
        if proxy_type is not None:
            exec_kwargs["proxy_type"] = proxy_type

    plan = subtensor.plan(intent, wallet, **exec_kwargs)
    plan_ok = bool(getattr(plan, "ok", True))
    warnings = tuple(str(w) for w in getattr(plan, "warnings", ()) or ())

    if not plan_ok or dry_run:
        return WeightsSubmissionResult(
            prepared=prepared,
            planned_ok=plan_ok,
            executed=False,
            success=plan_ok,
            reason="dry-run plan succeeded" if plan_ok else f"plan failed: {warnings}",
            warnings=warnings,
        )

    res = subtensor.execute(intent, wallet, **exec_kwargs)
    success = bool(getattr(res, "success", False))
    tx_hash = getattr(res, "tx_hash", None) or getattr(res, "extrinsic_hash", None)
    err = getattr(res, "error", None)
    reason = "weights submitted" if success else str(err or "unknown execute error")

    if logger is not None:
        logger.log(
            "chain",
            "chain.weights.submitted",
            level="info" if success else "error",
            window_id=window_id,
            tx_hash=str(tx_hash) if tx_hash else None,
            reason=reason,
            inputs={
                "version_key": prepared.version_key,
                "mode": prepared.mode,
                "success": success,
            },
        )
    return WeightsSubmissionResult(
        prepared=prepared,
        planned_ok=True,
        executed=True,
        success=success,
        tx_hash=str(tx_hash) if tx_hash else None,
        reason=reason,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Launch path: window decision -> weight plan, last on-chain vector, landing check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeightPlan:
    """What the weight setter will send.

    kind "window": a new vector from a verified window decision;
    "resubmit_last": repeat our last on-chain vector (our failure must never burn or zero weights);
    "nothing": no verified decision and no previous vector — send nothing.
    """

    kind: WeightPlanKind
    uids: tuple[int, ...]
    weights: tuple[float, ...]
    hotkey_weights: dict[str, float]
    reason: str
    window_id: int | None = None
    decision_sha256: str | None = None
    dropped_uids: tuple[int, ...] = ()
    king_uid: int | None = None

    def to_prepared(self, *, netuid: int, version_key: int, mode: WeightsMode) -> PreparedWeights:
        return PreparedWeights(
            netuid=netuid,
            version_key=version_key,
            uids=self.uids,
            weights=self.weights,
            hotkey_weights=dict(self.hotkey_weights),
            king_uid=self.king_uid,
            mode=mode,
        )


def _resubmit_last(
    reason: str,
    last_onchain: Mapping[int, float] | None,
    *,
    hotkey_to_uid: Mapping[str, int],
    last_onchain_hotkeys: Mapping[int, str] | None,
    window_id: int | None,
    decision_sha256: str | None,
    burn_hotkey: str | None = None,
) -> WeightPlan:
    if not last_onchain or not any(w > 0 for w in last_onchain.values()):
        return WeightPlan(
            kind="nothing",
            uids=(),
            weights=(),
            hotkey_weights={},
            reason=f"{reason}; no previous on-chain vector: sending nothing",
            window_id=window_id,
            decision_sha256=decision_sha256,
        )
    uid_to_hk = {uid: hk for hk, uid in hotkey_to_uid.items()}
    kept: dict[int, float] = {}
    dropped: list[int] = []
    for uid, w in sorted(last_onchain.items()):
        if w <= 0:
            continue
        # A UID re-registered by another hotkey since our last vector must not inherit the weight.
        if last_onchain_hotkeys is not None:
            old_hk = last_onchain_hotkeys.get(uid)
            if old_hk is not None and uid_to_hk.get(uid) != old_hk:
                dropped.append(uid)
                continue
        kept[uid] = w
    if not kept:
        return WeightPlan(
            kind="nothing",
            uids=(),
            weights=(),
            hotkey_weights={},
            reason=f"{reason}; every UID of the last vector changed owner: sending nothing",
            window_id=window_id,
            decision_sha256=decision_sha256,
            dropped_uids=tuple(dropped),
        )
    # The share of a miner that left is burned: renormalising would hand it to the others (a departed king's
    # 80 % would turn the 15 % / 5 % places into 75 % / 25 %).
    burn_uid = hotkey_to_uid.get(burn_hotkey) if burn_hotkey is not None else None
    if dropped and burn_uid is not None:
        kept[burn_uid] = kept.get(burn_uid, 0.0) + sum(float(last_onchain[u]) for u in dropped)
    uids, norm = quantize_weights_u16(kept)
    return WeightPlan(
        kind="resubmit_last",
        uids=tuple(uids),
        weights=tuple(norm),
        hotkey_weights={uid_to_hk.get(u, f"uid:{u}"): w for u, w in zip(uids, norm, strict=True)},
        reason=f"{reason}; re-submitting the last on-chain vector",
        window_id=window_id,
        decision_sha256=decision_sha256,
        dropped_uids=tuple(dropped),
    )


def bundle_decision_sha256(bundle: WindowBundle) -> str:
    """Stable id of a window decision (audit hash if present, else the bundle signature)."""
    return bundle.audit_sha256 or bundle.signature or f"window-{bundle.window_id}"


def select_weight_vector(
    bundle: WindowBundle | None,
    *,
    verified: bool,
    last_onchain: Mapping[int, float] | None,
    hotkey_to_uid: Mapping[str, int],
    burn_hotkey: str,
    owner_hotkeys: Collection[str],
    banned_hotkeys: Collection[str] = (),
    last_onchain_hotkeys: Mapping[int, str] | None = None,
) -> WeightPlan:
    """Decide what to send: a verified window vector, our last on-chain vector, or nothing."""
    wid = bundle.window_id if bundle is not None else None
    sha = bundle_decision_sha256(bundle) if bundle is not None else None

    def _fallback(reason: str) -> WeightPlan:
        return _resubmit_last(
            reason,
            last_onchain,
            hotkey_to_uid=hotkey_to_uid,
            last_onchain_hotkeys=last_onchain_hotkeys,
            window_id=wid,
            decision_sha256=sha,
            burn_hotkey=burn_hotkey,
        )

    if bundle is None:
        return _fallback("no window decision")
    if not verified:
        return _fallback(f"window {bundle.window_id} bundle not verified")
    if bundle.outcome == "void":
        return _fallback(f"window {bundle.window_id} void (our failure)")
    if bundle.outcome not in ("king", "no_king"):
        return _fallback(f"window {bundle.window_id} has no launch-policy outcome ({bundle.outcome!r})")
    positive = {hk: float(w) for hk, w in bundle.weights.items() if w > 0}
    if not positive:
        return _fallback(f"window {bundle.window_id} carries an empty weight vector")
    if bundle.burn_hotkey is not None and bundle.burn_hotkey != burn_hotkey and bundle.burned > 0:
        return _fallback(
            f"bundle burn hotkey {bundle.burn_hotkey} != configured burn hotkey {burn_hotkey}: refused"
        )
    owners = set(owner_hotkeys) - {burn_hotkey}
    bad_owner = sorted(hk for hk in positive if hk in owners)
    if bad_owner:
        return _fallback(f"owner hotkey(s) {bad_owner} in the window vector: refused")
    bad_banned = sorted(hk for hk in positive if hk in set(banned_hotkeys))
    if bad_banned:
        return _fallback(f"banned hotkey(s) {bad_banned} in the window vector: refused")
    missing = sorted(hk for hk in positive if hk not in hotkey_to_uid)
    left = [hk for hk in missing if hk != burn_hotkey]
    if burn_hotkey not in hotkey_to_uid and missing:
        what = "burn hotkey" if missing == [burn_hotkey] else "hotkey(s)"
        return _fallback(f"{what} {missing} not registered: whole window vector refused")
    for hk in left:  # the miner lost its slot after the window closed: only its own share is burned
        positive[burn_hotkey] = positive.get(burn_hotkey, 0.0) + positive.pop(hk)
    uid_map: dict[int, float] = {}
    for hk, w in positive.items():
        uid = hotkey_to_uid[hk]
        uid_map[uid] = uid_map.get(uid, 0.0) + w
    uids, norm = quantize_weights_u16(uid_map)
    uid_to_hk = {uid: hk for hk, uid in hotkey_to_uid.items()}
    return WeightPlan(
        kind="window",
        uids=tuple(uids),
        weights=tuple(norm),
        hotkey_weights={uid_to_hk[u]: w for u, w in zip(uids, norm, strict=True)},
        reason=f"window {bundle.window_id} decision ({bundle.outcome}, burned {bundle.burned:.4f})"
        + (f"; no longer registered, share burned: {left}" if left else ""),
        window_id=wid,
        decision_sha256=sha,
        king_uid=hotkey_to_uid.get(bundle.king_hotkey) if bundle.king_hotkey else None,
    )


def read_last_onchain_vector(
    subtensor: Any, netuid: int, validator_uid: int, mechid: int = 0
) -> dict[int, float] | None:
    """Our validator's current weight row (normalised fractions) from `Weights`, or None if empty."""
    rows = subtensor.read("weights", netuid=netuid, mechid=mechid) or {}
    row = rows.get(int(validator_uid)) if isinstance(rows, Mapping) else None
    if not row:
        return None
    return {int(uid): float(w) for uid, w in row.items() if float(w) > 0.0}


def read_commit_reveal_enabled(subtensor: Any, netuid: int) -> bool:
    return bool(subtensor.read("commit_reveal_enabled", netuid=netuid))


@dataclass(frozen=True)
class WeightsLandedResult:
    phase: LandedPhase
    ok: bool
    reason: str
    commit_block: int | None = None
    reveal_round: int | None = None
    onchain: dict[int, float] = field(default_factory=dict)
    max_abs_diff: float | None = None
    missing_uids: tuple[int, ...] = ()
    extra_uids: tuple[int, ...] = ()


def _normalise(vec: Mapping[int, float]) -> dict[int, float]:
    pos = {int(k): float(v) for k, v in vec.items() if float(v) > 0.0}
    tot = sum(pos.values())
    return {k: v / tot for k, v in pos.items()} if tot > 0 else {}


def verify_weights_landed(
    subtensor: Any,
    netuid: int,
    hotkey: str,
    uid: int,
    expected: Mapping[int, float],
    *,
    phase: LandedPhase,
    submitted_block: int | None = None,
    mechid: int = 0,
    tolerance: float = U16_TOLERANCE,
) -> WeightsLandedResult:
    """Read storage to prove the weights landed. Never raises on a mismatch: reports it.

    phase "commit": a `TimelockedWeightCommits` entry by `hotkey` at/after `submitted_block`;
    phase "reveal"/"set": our `Weights` row equals `expected` within u16 quantisation tolerance.
    """
    try:
        if phase == "commit":
            commits = subtensor.read("timelocked_weight_commits", netuid=netuid, mechid=mechid) or {}
            best: dict[str, Any] | None = None
            for entries in commits.values():
                for e in entries or []:
                    if str(e.get("hotkey")) != hotkey:
                        continue
                    blk = int(e.get("commit_block", 0))
                    if submitted_block is not None and blk < submitted_block:
                        continue
                    if best is None or blk > int(best.get("commit_block", 0)):
                        best = e
            if best is None:
                # the chain may already have revealed it (short epochs: the commit leaves storage once its
                # drand round arrives): then our Weights row must equal the submitted vector
                revealed = verify_weights_landed(
                    subtensor, netuid=netuid, hotkey=hotkey, uid=uid, expected=expected, phase="reveal",
                    mechid=mechid, tolerance=tolerance,
                )  # fmt: skip
                if revealed.ok:
                    why = "commit already revealed: " + revealed.reason
                    return replace(revealed, phase=phase, reason=why)
                return WeightsLandedResult(
                    phase=phase,
                    ok=False,
                    reason=(
                        f"no timelocked commit by {hotkey} at/after block {submitted_block}: "
                        "commit not on chain (silent drop?)"
                    ),
                )
            return WeightsLandedResult(
                phase=phase,
                ok=True,
                reason="timelocked commit found",
                commit_block=int(best.get("commit_block", 0)),
                reveal_round=int(best.get("reveal_round", 0)),
            )
        onchain = read_last_onchain_vector(subtensor, netuid, uid, mechid) or {}
    except Exception as exc:  # RPC failure: report, never raise (our failure must not trigger burns)
        return WeightsLandedResult(phase=phase, ok=False, reason=f"chain read failed: {exc}"[:300])
    exp = _normalise(expected)
    got = _normalise(onchain)
    missing = tuple(sorted(set(exp) - set(got)))
    extra = tuple(sorted(set(got) - set(exp)))
    diff = max((abs(exp.get(k, 0.0) - got.get(k, 0.0)) for k in set(exp) | set(got)), default=0.0)
    ok = not missing and not extra and diff <= tolerance
    return WeightsLandedResult(
        phase=phase,
        ok=ok,
        reason=(
            "on-chain weights match the submitted vector"
            if ok
            else f"on-chain row differs (missing {list(missing)}, extra {list(extra)}, max diff {diff:.6f})"
        ),
        onchain=got,
        max_abs_diff=round(diff, 8),
        missing_uids=missing,
        extra_uids=extra,
    )
