"""`livecam weights set|verify`: the weight setter as a small separate process (validator-best-practices §4).

- One writer at a time: exclusive `fcntl` lock; a hard timeout (default 120 s, SIGALRM).
- Inhibit switch: if the file named by `LIVECAM_WEIGHTS_INHIBIT` exists, nothing is sent.
- State is written BEFORE the chain call (SN120 pattern), so a crash cannot turn into a retry loop: the same
  decision is not re-sent within `--min-interval-s`.
- Our failure never burns or zeroes weights: no verified decision / void window → the last on-chain vector of
  our validator is re-submitted (or nothing is sent) — `select_weight_vector`.
- After a real submission the commit is checked in `TimelockedWeightCommits`; `livecam weights verify` checks
  the revealed `Weights` row later.
- Dry run is the default; `--execute` is required for a real extrinsic (finney writes only on the owner's
  explicit request).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import FrameType
from typing import Annotated, Any, Literal

import typer

from livecam.chain.weights import (
    WeightPlan,
    WeightsLandedResult,
    WeightsMode,
    read_chain_weights_version_key,
    read_commit_reveal_enabled,
    read_last_onchain_vector,
    select_weight_vector,
    submit_weights,
    verify_weights_landed,
)
from livecam.common.schemas import WindowBundle
from livecam.scoring.policy import SN136_BURN_HOTKEY

INHIBIT_ENV = "LIVECAM_WEIGHTS_INHIBIT"
DEFAULT_STATE_DIR = Path.home() / ".livecam"

SetterAction = Literal["inhibited", "nothing", "skipped_recent", "refused", "dry_run", "submitted", "failed"]


@dataclass(frozen=True)
class WeightSetterConfig:
    netuid: int
    validator_hotkey: str  # SS58 whose weight row we set (the proxied validator when proxy_for is used)
    burn_hotkey: str = SN136_BURN_HOTKEY
    owner_hotkeys: tuple[str, ...] = ()
    banned_hotkeys: tuple[str, ...] = ()
    local_version_key: int | None = None  # None → use the chain's WeightsVersionKey
    dry_run: bool = True
    state_path: Path = DEFAULT_STATE_DIR / "weights_state.json"
    min_interval_s: float = 1200.0
    mechid: int = 0
    proxy_for: str | None = None
    proxy_type: str | None = None


@dataclass
class WeightSetterOutcome:
    action: SetterAction
    reason: str
    plan: WeightPlan | None = None
    landed: WeightsLandedResult | None = None
    tx_hash: str | None = None
    state: dict[str, Any] = field(default_factory=dict)


def load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def inhibited() -> str | None:
    raw = os.environ.get(INHIBIT_ENV, "").strip()
    if raw and Path(raw).exists():
        return raw
    return None


def _current_block(sub: Any) -> int | None:
    try:
        blk = sub.block
        return int(blk() if callable(blk) else blk)
    except Exception:
        return None


def run_weight_setter(
    sub: Any,
    wallet: Any,
    *,
    bundle: WindowBundle | None,
    verified: bool,
    hotkey_to_uid: Mapping[str, int],
    cfg: WeightSetterConfig,
    now: float | None = None,
) -> WeightSetterOutcome:
    """Decide and (optionally) send one weight vector. Never raises on chain/read errors: reports them."""
    t = time.time() if now is None else now
    state = load_state(cfg.state_path)
    inh = inhibited()
    if inh is not None:
        return WeightSetterOutcome(action="inhibited", reason=f"inhibit file {inh} present", state=state)

    our_uid = hotkey_to_uid.get(cfg.validator_hotkey)
    if our_uid is None:
        return WeightSetterOutcome(
            action="refused", reason=f"validator hotkey {cfg.validator_hotkey} not registered", state=state
        )
    try:
        chain_vk = read_chain_weights_version_key(sub, cfg.netuid)
    except Exception as exc:
        return WeightSetterOutcome(
            action="failed", reason=f"cannot read WeightsVersionKey: {exc}", state=state
        )
    local_vk = chain_vk if cfg.local_version_key is None else cfg.local_version_key
    if local_vk < chain_vk:
        return WeightSetterOutcome(
            action="refused",
            reason=(
                f"local version_key {local_vk} < chain WeightsVersionKey {chain_vk}: the reveal would be "
                "dropped; nothing sent (the last on-chain vector stays)"
            ),
            state=state,
        )
    try:
        last = read_last_onchain_vector(sub, cfg.netuid, our_uid, cfg.mechid)
    except Exception:
        last = None
    prev_sub = state.get("last_submitted") or {}
    uid_hotkeys = {int(k): str(v) for k, v in (prev_sub.get("uid_hotkeys") or {}).items()} or None

    plan = select_weight_vector(
        bundle,
        verified=verified,
        last_onchain=last,
        hotkey_to_uid=hotkey_to_uid,
        burn_hotkey=cfg.burn_hotkey,
        owner_hotkeys=cfg.owner_hotkeys,
        banned_hotkeys=cfg.banned_hotkeys,
        last_onchain_hotkeys=uid_hotkeys,
    )
    if plan.kind == "nothing":
        return WeightSetterOutcome(action="nothing", reason=plan.reason, plan=plan, state=state)

    attempt_key = {
        "decision_sha256": plan.decision_sha256,
        "kind": plan.kind,
        "uids": list(plan.uids),
        "weights": [round(w, 6) for w in plan.weights],
    }
    last_attempt = state.get("last_attempt") or {}
    if (
        not cfg.dry_run
        and last_attempt.get("status") in ("submitting", "submitted")
        and {k: last_attempt.get(k) for k in attempt_key} == attempt_key
        and t - float(last_attempt.get("t", 0.0)) < cfg.min_interval_s
    ):
        return WeightSetterOutcome(
            action="skipped_recent",
            reason=f"same vector attempted {t - float(last_attempt.get('t', 0.0)):.0f} s ago "
            f"(< {cfg.min_interval_s:.0f} s): not re-sent",
            plan=plan,
            state=state,
        )

    try:
        cr = read_commit_reveal_enabled(sub, cfg.netuid)
    except Exception:
        cr = True
    mode: WeightsMode = "commit" if cr else "set"
    prepared = plan.to_prepared(netuid=cfg.netuid, version_key=local_vk, mode=mode)
    uid_to_hk = {u: hk for hk, u in hotkey_to_uid.items()}
    block_before = _current_block(sub)

    if not cfg.dry_run:  # state BEFORE the chain call: a crash cannot become a retry loop
        state["last_attempt"] = {
            **attempt_key,
            "t": t,
            "status": "submitting",
            "window_id": plan.window_id,
            "reason": plan.reason,
            "mode": mode,
            "version_key": local_vk,
            "block": block_before,
        }
        save_state(cfg.state_path, state)

    try:
        res = submit_weights(
            sub,
            wallet,
            prepared,
            dry_run=cfg.dry_run,
            mechid=cfg.mechid,
            proxy_for=cfg.proxy_for,
            proxy_type=cfg.proxy_type,
            window_id=plan.window_id,
        )
    except Exception as exc:
        # the chain's own rate limit (weights were set minutes ago, e.g. by hand): nothing was sent,
        # the next pass sends this vector
        limited = "rate limit" in str(exc).lower()
        if not cfg.dry_run:
            state["last_attempt"]["status"] = "rate_limited" if limited else "failed"
            state["last_attempt"]["error"] = str(exc)[:300]
            save_state(cfg.state_path, state)
        return WeightSetterOutcome(
            action="skipped_recent" if limited else "failed",
            reason=f"{'not sent' if limited else 'submit raised'}: {exc}"[:300],
            plan=plan,
            state=state,
        )

    if cfg.dry_run:
        return WeightSetterOutcome(
            action="dry_run" if res.planned_ok else "failed",
            reason=f"{plan.reason}; {res.reason}",
            plan=plan,
            state=state,
        )
    if not res.success:
        state["last_attempt"]["status"] = "failed"
        state["last_attempt"]["error"] = res.reason[:300]
        save_state(cfg.state_path, state)
        return WeightSetterOutcome(action="failed", reason=res.reason, plan=plan, state=state)

    landed = verify_weights_landed(
        sub,
        cfg.netuid,
        cfg.validator_hotkey,
        our_uid,
        dict(zip(plan.uids, plan.weights, strict=True)),
        phase="commit" if mode == "commit" else "set",
        submitted_block=block_before,
        mechid=cfg.mechid,
    )
    state["last_attempt"]["status"] = "submitted"
    state["last_attempt"]["tx_hash"] = res.tx_hash
    state["last_attempt"]["landed"] = asdict(landed)
    state["last_submitted"] = {
        **attempt_key,
        "t": t,
        "window_id": plan.window_id,
        "mode": mode,
        "block": block_before,
        "uid_hotkeys": {str(u): uid_to_hk.get(u, "") for u in plan.uids},
        "tx_hash": res.tx_hash,
    }
    save_state(cfg.state_path, state)
    return WeightSetterOutcome(
        action="submitted",
        reason=f"{plan.reason}; {res.reason}",
        plan=plan,
        landed=landed,
        tx_hash=res.tx_hash,
        state=state,
    )


def verify_last_submission(
    sub: Any, *, cfg: WeightSetterConfig, hotkey_to_uid: Mapping[str, int]
) -> WeightsLandedResult:
    """Check that the last submitted vector is our revealed `Weights` row."""
    state = load_state(cfg.state_path)
    last = state.get("last_submitted") or {}
    uid = hotkey_to_uid.get(cfg.validator_hotkey)
    if not last or uid is None:
        return WeightsLandedResult(
            phase="reveal", ok=False, reason="no recorded submission / validator not registered"
        )
    expected = dict(
        zip((int(u) for u in last.get("uids", [])), (float(w) for w in last.get("weights", [])), strict=True)
    )
    return verify_weights_landed(
        sub, cfg.netuid, cfg.validator_hotkey, uid, expected, phase="reveal", mechid=cfg.mechid
    )


# ---------------------------------------------------------------------------
# Process guards
# ---------------------------------------------------------------------------


class WriterLocked(RuntimeError):
    """Another weight writer holds the lock."""


@contextlib.contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a+")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise WriterLocked(f"another weight writer holds {path}") from exc
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


@contextlib.contextmanager
def hard_timeout(seconds: float) -> Iterator[None]:
    """SIGALRM-based hard timeout (main thread, POSIX). No-op when seconds <= 0."""
    if seconds <= 0:
        yield
        return

    def _raise(signum: int, frame: FrameType | None) -> None:
        raise TimeoutError(f"weight setter exceeded {seconds:.0f} s")

    old = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def load_bundle_for_weights(
    bundle_dir: Path | None,
    *,
    verifier: Callable[[Path], tuple[WindowBundle, bool, list[str]]] | None = None,
) -> tuple[WindowBundle | None, bool, list[str]]:
    """Load + verify a window bundle. Missing verifier module → treated as unverified (re-submit last)."""
    if bundle_dir is None:
        return None, False, ["no bundle given"]
    if verifier is None:
        try:
            from livecam.publish.launch_bundle import verify_any_bundle  # type: ignore[import-not-found,attr-defined,unused-ignore]

            verifier = verify_any_bundle
        except ImportError as exc:
            verifier = None
            err = f"bundle verifier unavailable ({exc}): treated as unverified"
        else:
            err = ""
    else:
        err = ""
    if verifier is not None:
        try:
            bundle, ok, errors = verifier(bundle_dir)
            return bundle, bool(ok), list(errors)
        except Exception as exc:
            return None, False, [f"bundle verification failed: {exc}"[:300]]
    try:
        raw = (bundle_dir / "window_bundle.json").read_text(encoding="utf-8")
        return WindowBundle.model_validate(json.loads(raw)), False, [err]
    except Exception as exc:
        return None, False, [err, f"cannot load bundle: {exc}"[:300]]


# ---------------------------------------------------------------------------
# Typer app (registered by livecam/cli.py as `livecam weights`)
# ---------------------------------------------------------------------------

weights_app = typer.Typer(
    help="Weight setter: verified window decision -> chain, never burning on our failure."
)


def _echo(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _hotkey_to_uid(sub: Any, netuid: int) -> dict[str, int]:
    return {str(getattr(n, "hotkey", "")): int(getattr(n, "uid", -1)) for n in sub.neurons.all(netuid=netuid)}


@weights_app.command("set")
def weights_set(
    bundle_dir: Annotated[
        Path | None, typer.Option("--bundle-dir", help="Dir with window_bundle.json (+audit).")
    ] = None,
    network: Annotated[str | None, typer.Option("--network")] = None,
    netuid: Annotated[int, typer.Option("--netuid", envvar="LIVECAM_NETUID")] = 136,
    wallet_name: Annotated[str, typer.Option("--wallet", envvar="BT_WALLET")] = "default",
    wallet_hotkey: Annotated[str, typer.Option("--hotkey", envvar="BT_WALLET_HOTKEY")] = "default",
    wallet_path: Annotated[str | None, typer.Option("--wallet-path", envvar="BT_WALLET_PATH")] = None,
    validator_hotkey: Annotated[
        str | None, typer.Option("--validator-hotkey", help="Row owner SS58.")
    ] = None,
    proxy_for: Annotated[str | None, typer.Option("--proxy-for")] = None,
    proxy_type: Annotated[str | None, typer.Option("--proxy-type")] = None,
    burn_hotkey: Annotated[str, typer.Option("--burn-hotkey")] = SN136_BURN_HOTKEY,
    owner_hotkey: Annotated[list[str] | None, typer.Option("--owner-hotkey")] = None,
    version_key: Annotated[int | None, typer.Option("--version-key")] = None,
    execute: Annotated[
        bool, typer.Option("--execute", help="Send a real extrinsic (default: dry run).")
    ] = False,
    timeout: Annotated[float, typer.Option("--timeout")] = 120.0,
    state: Annotated[Path, typer.Option("--state")] = DEFAULT_STATE_DIR / "weights_state.json",
    lock: Annotated[Path, typer.Option("--lock")] = DEFAULT_STATE_DIR / "weights.lock",
    min_interval_s: Annotated[float, typer.Option("--min-interval-s")] = 1200.0,
) -> None:
    """Send the weight vector of the latest verified window (or re-submit the last on-chain vector)."""
    if inhibited() is not None:
        _echo({"action": "inhibited", "inhibit_file": inhibited()})
        return
    try:
        with exclusive_lock(lock), hard_timeout(timeout):
            import bittensor as bt

            from livecam.common.config import load_settings

            settings = load_settings()
            net = network or settings.chain_endpoint or settings.network
            bundle, verified, errors = load_bundle_for_weights(bundle_dir)
            wallet_kwargs: dict[str, Any] = {"name": wallet_name, "hotkey": wallet_hotkey}
            if wallet_path:
                wallet_kwargs["path"] = wallet_path
            wallet = bt.Wallet(**wallet_kwargs)
            row_owner = validator_hotkey or proxy_for or str(wallet.hotkey.ss58_address)
            cfg = WeightSetterConfig(
                netuid=netuid,
                validator_hotkey=row_owner,
                burn_hotkey=burn_hotkey,
                owner_hotkeys=tuple(owner_hotkey or ()),
                local_version_key=version_key,
                dry_run=not execute,
                state_path=state,
                min_interval_s=min_interval_s,
                proxy_for=proxy_for,
                proxy_type=proxy_type,
            )
            with bt.Subtensor(net) as sub:
                out = run_weight_setter(
                    sub,
                    wallet,
                    bundle=bundle,
                    verified=verified,
                    hotkey_to_uid=_hotkey_to_uid(sub, netuid),
                    cfg=cfg,
                )
    except WriterLocked as exc:
        _echo({"action": "locked", "reason": str(exc)})
        raise typer.Exit(code=3) from exc
    except TimeoutError as exc:
        _echo({"action": "timeout", "reason": str(exc)})
        raise typer.Exit(code=4) from exc
    _echo(
        {
            "action": out.action,
            "reason": out.reason,
            "bundle_verified": verified,
            "bundle_errors": errors,
            "plan": None if out.plan is None else asdict(out.plan),
            "landed": None if out.landed is None else asdict(out.landed),
            "tx_hash": out.tx_hash,
        }
    )
    if out.action == "failed":
        raise typer.Exit(code=1)


@weights_app.command("verify")
def weights_verify(
    network: Annotated[str | None, typer.Option("--network")] = None,
    netuid: Annotated[int, typer.Option("--netuid", envvar="LIVECAM_NETUID")] = 136,
    validator_hotkey: Annotated[str, typer.Option("--validator-hotkey", help="Row owner SS58.")] = "",
    state: Annotated[Path, typer.Option("--state")] = DEFAULT_STATE_DIR / "weights_state.json",
    timeout: Annotated[float, typer.Option("--timeout")] = 60.0,
) -> None:
    """Check that the last submitted vector is our revealed on-chain `Weights` row."""
    import bittensor as bt

    from livecam.common.config import load_settings

    settings = load_settings()
    net = network or settings.chain_endpoint or settings.network
    cfg = WeightSetterConfig(netuid=netuid, validator_hotkey=validator_hotkey, state_path=state)
    with hard_timeout(timeout), bt.Subtensor(net) as sub:
        res = verify_last_submission(sub, cfg=cfg, hotkey_to_uid=_hotkey_to_uid(sub, netuid))
    _echo(asdict(res))
    if not res.ok:
        raise typer.Exit(code=1)


__all__: Sequence[str] = (
    "WeightSetterConfig",
    "WeightSetterOutcome",
    "WriterLocked",
    "exclusive_lock",
    "hard_timeout",
    "load_bundle_for_weights",
    "run_weight_setter",
    "verify_last_submission",
    "weights_app",
)
