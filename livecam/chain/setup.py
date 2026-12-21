"""WP1 Owner subnet setup planner: emission split & hyperparameters (dry-run by default).

The emission split is LIVE chain state owned by the subnet owner. This planner reads it and never proposes a
change (a rollback) unless the caller passes `force_split=True` explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Live SN136 emission split since block 9726101 (2026-12-15, docs/ops/agent-context.md):
# burn 4 %, recycle 0 %, owner 18 %, validator 41 %, miner 33 % (miner share burned via UID 24 weights
# until the incentive mechanism is live), gamma -> SN51 4 % -> 100 %.
DEFAULT_SLOT_SHARES: dict[str, str] = {
    "burn": "4%",
    "recycle": "0%",
    "owner": "18%",
    "validator": "41%",
    "miner": "33%",
}
DEFAULT_GAMMA_TARGET_NETUID = 51  # SN51 Lium
DEFAULT_GAMMA_SHARE = "4%"

DEFAULT_HYPERPARAMETERS: dict[str, int | bool] = {
    "max_allowed_uids": 128,
    "tempo": 360,
    "commit_reveal_weights_enabled": True,
    "immunity_period": 21600,  # 3 windows (TZ WP9)
}


@dataclass(frozen=True)
class EmissionSplitValidation:
    valid: bool
    slot_parts: dict[str, int]
    gamma_netuid: int
    gamma_parts: int
    violations: tuple[str, ...]


def validate_livecam_emission_split(
    *,
    slot_shares: dict[str, str] | None = None,
    gamma_target_netuid: int = DEFAULT_GAMMA_TARGET_NETUID,
    gamma_share: str = DEFAULT_GAMMA_SHARE,
) -> EmissionSplitValidation:
    """Validate LiveCam's emission vector against live Bittensor v11 emission_weights rules."""
    import bittensor as bt

    ew = bt.emission_weights
    shares = slot_shares or DEFAULT_SLOT_SHARES
    ordered_names = list(ew.SLOT_NAMES)
    raw_parts = [ew.parse_share(shares[name]) for name in ordered_names]
    gamma_parts = ew.parse_share(gamma_share)
    adjusted = ew.absorb_rounding(raw_parts, gamma_share=gamma_parts)
    violations = ew.validate(adjusted, ew.Rules(gamma_share=gamma_parts))
    return EmissionSplitValidation(
        valid=len(violations) == 0,
        slot_parts=dict(zip(ordered_names, adjusted, strict=True)),
        gamma_netuid=gamma_target_netuid,
        gamma_parts=gamma_parts,
        violations=tuple(f"{v.error}: {v.message}" for v in violations),
    )


@dataclass(frozen=True)
class LiveEmissionSplit:
    """The subnet's emission vector as read from chain (u64 parts of u64::MAX)."""

    netuid: int
    slot_parts: dict[str, int]
    gamma_parts: dict[int, int]
    block: int | None = None
    last_change_block: int | None = None
    shares: dict[str, float] = field(default_factory=dict)


def read_live_emission_split(subtensor: Any, netuid: int) -> LiveEmissionSplit | None:
    """Read `subnet_emission_weights` (SDK v11 read). None if the subnet has no vector."""
    info = subtensor.read("subnet_emission_weights", netuid=netuid)
    if info is None:
        return None
    import bittensor as bt

    names = list(bt.emission_weights.SLOT_NAMES)
    weights = list(getattr(info, "weights", []) or [])
    slot_parts = {name: int(w) for name, w in zip(names, weights, strict=False)}
    gamma = {int(k): int(v) for k, v in dict(getattr(info, "gamma_shares", {}) or {}).items()}
    return LiveEmissionSplit(
        netuid=int(getattr(info, "netuid", netuid)),
        slot_parts=slot_parts,
        gamma_parts=gamma,
        block=getattr(info, "block", None),
        last_change_block=getattr(info, "last_change_block", None),
        shares=dict(getattr(info, "shares", {}) or {}),
    )


def split_matches_live(
    live: LiveEmissionSplit,
    *,
    gamma_target_netuid: int = DEFAULT_GAMMA_TARGET_NETUID,
    gamma_share: str = DEFAULT_GAMMA_SHARE,
    slot_shares: dict[str, str] | None = None,
) -> tuple[bool, list[str]]:
    """Compare the configured split with the live one; returns (equal, differences)."""
    desired = validate_livecam_emission_split(
        slot_shares=slot_shares, gamma_target_netuid=gamma_target_netuid, gamma_share=gamma_share
    )
    diffs = [
        f"{name}: live {live.slot_parts.get(name)} != configured {parts}"
        for name, parts in desired.slot_parts.items()
        if live.slot_parts.get(name) != parts
    ]
    if live.gamma_parts.get(gamma_target_netuid, 0) != desired.gamma_parts:
        diffs.append(
            f"gamma->SN{gamma_target_netuid}: live {live.gamma_parts.get(gamma_target_netuid, 0)} "
            f"!= configured {desired.gamma_parts}"
        )
    return not diffs, diffs


def build_setup_intents(
    netuid: int,
    *,
    include_emission_split: bool = True,
    hyperparameters: dict[str, int | bool] | None = None,
    gamma_target_netuid: int = DEFAULT_GAMMA_TARGET_NETUID,
    gamma_share: str = DEFAULT_GAMMA_SHARE,
    live_split: LiveEmissionSplit | None = None,
    force_split: bool = False,
    notes: list[str] | None = None,
) -> list[Any]:
    """Assemble Bittensor v11 setup intents (always preview via client.plan before executing).

    The emission-split intent is only built when `force_split=True`; otherwise the live split is kept
    (with `live_split` given, a note records whether it matches the configured one).
    """
    import bittensor as bt

    intents: list[Any] = []
    if include_emission_split:
        check = validate_livecam_emission_split(
            gamma_target_netuid=gamma_target_netuid,
            gamma_share=gamma_share,
        )
        if not check.valid:
            raise ValueError(f"Invalid emission split: {check.violations}")
        if live_split is not None:
            same, diffs = split_matches_live(
                live_split, gamma_target_netuid=gamma_target_netuid, gamma_share=gamma_share
            )
            if notes is not None:
                notes.append("live split matches configured" if same else f"live split differs: {diffs}")
        if force_split:
            slots = list(check.slot_parts.keys())
            values = list(check.slot_parts.values())
            intents.append(
                bt.SetSubnetEmissionWeights(
                    netuid=netuid,
                    slots=slots,
                    values=values,
                    renormalize=False,
                    gamma={gamma_target_netuid: check.gamma_parts},
                )
            )
        elif notes is not None:
            notes.append("live split kept (no emission-split intent; pass force_split=True to propose one)")

    hp = hyperparameters if hyperparameters is not None else DEFAULT_HYPERPARAMETERS
    for name, val in hp.items():
        intents.append(bt.SetHyperparameter(netuid=netuid, name=name, value=int(val)))
    return intents


def plan_subnet_setup(
    subtensor: Any,
    wallet: Any,
    netuid: int,
    *,
    network: str = "local",
    execute: bool = False,
    include_emission_split: bool = True,
    hyperparameters: dict[str, int | bool] | None = None,
    force_split: bool = False,
) -> list[dict[str, Any]]:
    """Plan (and optionally execute on localnet only) subnet setup intents.

    Never auto-executes on finney/mainnet (TZ WP1 safety rule). Reads the live emission split and never
    proposes changing it unless `force_split=True` (a stale constant must never roll the chain back).
    """
    if execute and network.lower() in {"finney", "mainnet"}:
        raise PermissionError(
            "Refusing to execute subnet setup on finney/mainnet automatically. "
            "Run dry-run plan first and sign explicitly via owner coldkey."
        )

    live: LiveEmissionSplit | None = None
    notes: list[str] = []
    if include_emission_split:
        try:
            live = read_live_emission_split(subtensor, netuid)
        except Exception as exc:  # read failure: still never propose a split change
            notes.append(f"live split unreadable ({exc}); split left untouched")
    intents = build_setup_intents(
        netuid,
        include_emission_split=include_emission_split,
        hyperparameters=hyperparameters,
        live_split=live,
        force_split=force_split,
        notes=notes,
    )
    summaries: list[dict[str, Any]] = []
    if include_emission_split and not force_split:
        summaries.append(
            {"intent": "SetSubnetEmissionWeights", "ok": True, "warnings": notes, "executed": False,
             "skipped": True}
        )
    for intent in intents:
        plan = subtensor.plan(intent, wallet)
        entry: dict[str, Any] = {
            "intent": type(intent).__name__,
            "ok": bool(getattr(plan, "ok", True)),
            "warnings": [str(w) for w in getattr(plan, "warnings", ()) or ()],
            "executed": False,
        }
        if execute and entry["ok"]:
            res = subtensor.execute(intent, wallet)
            entry["executed"] = True
            entry["success"] = bool(getattr(res, "success", False))
            if not entry["success"]:
                entry["error"] = str(getattr(res, "error", "unknown"))
        summaries.append(entry)
    return summaries
