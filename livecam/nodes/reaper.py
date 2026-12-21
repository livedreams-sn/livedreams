"""Three teardown layers for Lium evaluation pods (port of sim/guard.py into production code).

1. Server-side backstop: every rental sets `termination_hours = termination_hours_for(timeout)`
   (Refinery `cloud_lium.py:131-137`: ceil((timeout + margin) / 3600) + 1).
2. Prefix reaper (`reap_pods`): at validator start and every 10–30 min deletes OUR pods (name starts with
   `livecam-`) older than the session timeout. Never touches other pods (the owner's `ld-*`, `Lustify*`).
   Deletion is by exact id after re-reading the pod and checking its name, then the list is re-read to
   confirm it is gone (Attelier `pilot_lium.py:70-129`).
3. Independent watchdog (`PodWatchdog`, Witness `watchdog.py`): kills every `livecam-` pod when the
   validator heartbeat is stale or live pod spend passes a cap, and writes a latch file that blocks the
   validator from starting new rentals until an operator inspects and deletes it.

Spend of reaped pods is settled in the `SpendLedger` (open reservation with the pod id/name) or booked.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

import typer

from livecam.nodes.ledger import SpendLedger
from livecam.nodes.lium import LiumPod

POD_PREFIX = "livecam-"
SAFE_PREFIX_ROOT = "livecam"  # any reaper prefix must start with this: never touch the owner's pods

ReapActionKind = Literal[
    "kept", "would_terminate", "terminated", "already_gone", "still_listed", "name_mismatch"
]


class PodClient(Protocol):
    """The subset of `LiumClient` the reaper needs (fakes in tests)."""

    def list_pods(self) -> list[LiumPod]: ...

    def get_pod(self, pod_id: str) -> LiumPod: ...

    def terminate_pod(self, pod_id: str) -> bool: ...


def termination_hours_for(timeout_s: float, margin_s: float = 600.0) -> int:
    """Server-side kill switch for a rental: ceil((timeout + margin) / 3600) + 1, clamped to 1..720."""
    hours = math.ceil(max(0.0, timeout_s + margin_s) / 3600.0) + 1
    return max(1, min(720, hours))


def _check_prefix(prefix: str) -> None:
    if not prefix.startswith(SAFE_PREFIX_ROOT):
        raise ValueError(
            f"refusing to reap pods with prefix {prefix!r}: must start with {SAFE_PREFIX_ROOT!r}"
        )


def pod_age_hours(pod: LiumPod, *, now: float | None = None) -> float | None:
    raw = pod.raw.get("created_at") or pod.raw.get("createdAt")
    if not isinstance(raw, str):
        return None
    try:
        t = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.UTC)
    ref = dt.datetime.now(dt.UTC) if now is None else dt.datetime.fromtimestamp(now, dt.UTC)
    return max(0.0, (ref - t).total_seconds() / 3600.0)


def pod_hourly_usd(pod: LiumPod) -> float:
    raw = pod.raw.get("price_per_hour") or pod.raw.get("price")
    if isinstance(raw, (int, float)):
        return float(raw)
    return (pod.price_per_gpu_hour or 0.0) * max(1, pod.gpu_count)


def pod_spend_usd(pod: LiumPod, age_h: float | None) -> float | None:
    raw = pod.raw.get("spend_to_date")
    if isinstance(raw, (int, float)):
        return round(float(raw), 4)
    return None if age_h is None else round(age_h * pod_hourly_usd(pod), 4)


@dataclass(frozen=True)
class ReapAction:
    pod_id: str
    name: str
    status: str
    age_h: float | None
    usd_per_h: float
    spend_usd: float | None
    action: ReapActionKind
    reason: str = ""


def _settle_in_ledger(ledger: SpendLedger, pod: LiumPod, spend: float | None, note: str) -> None:
    for entry in ledger.open_reservations():
        if entry.key in (pod.pod_id, pod.name, f"pod:{pod.pod_id}", f"pod:{pod.name}"):
            ledger.settle(entry.reservation_id, actual_usd=spend, note=note)
            return
    if spend is not None:
        ledger.record(key=f"pod:{pod.pod_id}", provider="lium", usd=spend, note=f"{note} (unreserved)")


def reap_pods(
    client: PodClient,
    *,
    prefix: str = POD_PREFIX,
    max_age_h: float,
    dry_run: bool = True,
    ledger: SpendLedger | None = None,
    kill_all: bool = False,
    now: float | None = None,
) -> list[ReapAction]:
    """Terminate our own pods (name starts with `prefix`) older than `max_age_h` (or all with kill_all)."""
    _check_prefix(prefix)
    actions: list[ReapAction] = []
    for pod in sorted(client.list_pods(), key=lambda p: (p.name, p.pod_id)):
        if not pod.name.startswith(prefix):
            continue
        age = pod_age_hours(pod, now=now)
        spend = pod_spend_usd(pod, age)
        base: dict[str, Any] = {
            "pod_id": pod.pod_id,
            "name": pod.name,
            "status": pod.status,
            "age_h": None if age is None else round(age, 3),
            "usd_per_h": round(pod_hourly_usd(pod), 4),
            "spend_usd": spend,
        }
        due = kill_all or (age is not None and age > max_age_h)
        if not due:
            actions.append(ReapAction(**base, action="kept"))
            continue
        why = "kill_all" if kill_all else f"age {age:.2f} h > {max_age_h} h"
        if dry_run:
            actions.append(ReapAction(**base, action="would_terminate", reason=why))
            continue
        # exact id + name check right before deleting
        try:
            fresh = client.get_pod(pod.pod_id)
        except Exception as exc:  # pod vanished between list and get
            actions.append(
                ReapAction(**base, action="already_gone", reason=f"{why}; get failed: {exc}"[:300])
            )
            continue
        if fresh.name and fresh.name != pod.name:
            actions.append(
                ReapAction(**base, action="name_mismatch", reason=f"id {pod.pod_id} now named {fresh.name!r}")
            )
            continue
        gone_now = client.terminate_pod(pod.pod_id)
        still = any(p.pod_id == pod.pod_id for p in client.list_pods())
        kind: ReapActionKind = "still_listed" if still else ("terminated" if gone_now else "already_gone")
        if ledger is not None and kind != "still_listed":
            _settle_in_ledger(ledger, pod, spend, f"reaped: {why}")
        actions.append(ReapAction(**base, action=kind, reason=why))
    return actions


def touch_heartbeat(path: Path, *, now: float | None = None) -> None:
    """The validator calls this regularly; the watchdog kills pods when it goes stale."""
    t = time.time() if now is None else now
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"t": t, "iso": dt.datetime.fromtimestamp(t, dt.UTC).isoformat()}))


def heartbeat_age_s(path: Path, *, now: float | None = None) -> float | None:
    if not path.is_file():
        return None
    t = time.time() if now is None else now
    try:
        ts = float(json.loads(path.read_text()).get("t"))
    except (ValueError, TypeError, AttributeError, json.JSONDecodeError):
        ts = path.stat().st_mtime
    return max(0.0, t - ts)


def latch_blocks_start(latch_path: Path) -> bool:
    """True while the watchdog latch exists: the validator must not rent pods until an operator clears it."""
    return latch_path.exists()


@dataclass(frozen=True)
class WatchdogReport:
    tripped: bool
    latched: bool
    reason: str
    heartbeat_age_s: float | None
    live_spend_usd: float
    pods_seen: int
    actions: tuple[ReapAction, ...] = field(default_factory=tuple)


class PodWatchdog:
    """Independent process: kills every prefix pod on stale heartbeat / spend cap and latches."""

    def __init__(
        self,
        client: PodClient,
        *,
        prefix: str = POD_PREFIX,
        heartbeat_path: Path,
        max_heartbeat_age_s: float,
        spend_cap_usd: float,
        latch_path: Path,
        ledger: SpendLedger | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        _check_prefix(prefix)
        self.client = client
        self.prefix = prefix
        self.heartbeat_path = heartbeat_path
        self.max_heartbeat_age_s = max_heartbeat_age_s
        self.spend_cap_usd = spend_cap_usd
        self.latch_path = latch_path
        self.ledger = ledger
        self._clock = clock

    def check_once(self) -> WatchdogReport:
        now = self._clock()
        ours = [p for p in self.client.list_pods() if p.name.startswith(self.prefix)]
        spend = round(sum(pod_spend_usd(p, pod_age_hours(p, now=now)) or 0.0 for p in ours), 4)
        hb_age = heartbeat_age_s(self.heartbeat_path, now=now)
        latched = latch_blocks_start(self.latch_path)
        reasons: list[str] = []
        if latched:
            reasons.append("latch present (operator must inspect and delete it)")
        if ours and (hb_age is None or hb_age > self.max_heartbeat_age_s):
            reasons.append(
                "validator heartbeat missing"
                if hb_age is None
                else f"validator heartbeat stale: {hb_age:.0f} s > {self.max_heartbeat_age_s:.0f} s"
            )
        if spend > self.spend_cap_usd:
            reasons.append(f"live pod spend ${spend:.2f} > cap ${self.spend_cap_usd:.2f}")
        if not reasons or (not ours and latched):
            return WatchdogReport(
                tripped=False,
                latched=latched,
                reason="; ".join(reasons) or "ok",
                heartbeat_age_s=hb_age,
                live_spend_usd=spend,
                pods_seen=len(ours),
            )
        actions = reap_pods(
            self.client,
            prefix=self.prefix,
            max_age_h=0.0,
            dry_run=False,
            ledger=self.ledger,
            kill_all=True,
            now=now,
        )
        reason = "; ".join(reasons)
        if not latched:
            self.latch_path.parent.mkdir(parents=True, exist_ok=True)
            self.latch_path.write_text(
                json.dumps(
                    {
                        "t": now,
                        "iso": dt.datetime.fromtimestamp(now, dt.UTC).isoformat(),
                        "reason": reason,
                        "actions": [asdict(a) for a in actions],
                    },
                    indent=2,
                )
            )
        return WatchdogReport(
            tripped=True,
            latched=True,
            reason=reason,
            heartbeat_age_s=hb_age,
            live_spend_usd=spend,
            pods_seen=len(ours),
            actions=tuple(actions),
        )


# ---------------------------------------------------------------------------
# CLI: `livecam nodes guard ...` (registered by livecam/cli.py)
# ---------------------------------------------------------------------------

guard_app = typer.Typer(help="Lium pod teardown: list / reap our livecam-* pods, independent watchdog.")

_DEFAULT_STATE = Path.home() / ".livecam"


def _client() -> Any:
    from livecam.common.config import load_settings
    from livecam.nodes.lium import LiumClient

    return LiumClient(load_settings().lium_api_key.get_secret_value())


def _rows(actions: Sequence[ReapAction]) -> list[dict[str, Any]]:
    return [asdict(a) for a in actions]


@guard_app.command("list")
def guard_list(prefix: Annotated[str, typer.Option("--prefix")] = POD_PREFIX) -> None:
    """List our pods (name prefix) with age, hourly price and spend."""
    with _client() as client:
        acts = reap_pods(client, prefix=prefix, max_age_h=float("inf"), dry_run=True)
    typer.echo(json.dumps({"pods": _rows(acts)}, indent=2))


@guard_app.command("reap")
def guard_reap(
    max_age_h: Annotated[float, typer.Option("--max-age-h", help="Delete our pods older than this.")],
    prefix: Annotated[str, typer.Option("--prefix")] = POD_PREFIX,
    execute: Annotated[bool, typer.Option("--execute", help="Actually delete (default: dry run).")] = False,
    ledger_path: Annotated[Path, typer.Option("--ledger")] = _DEFAULT_STATE / "spend.sqlite",
    daily_cap: Annotated[float, typer.Option("--daily-cap-usd")] = 100.0,
) -> None:
    """Delete our own pods older than --max-age-h (exact id + name check, re-list to confirm)."""
    ledger = SpendLedger(ledger_path, daily_cap_usd=daily_cap, reconcile_on_open=False) if execute else None
    with _client() as client:
        acts = reap_pods(client, prefix=prefix, max_age_h=max_age_h, dry_run=not execute, ledger=ledger)
    # after reaping (which settles reservations of the pods it terminated with their real spend): release
    # what is left behind by dead window processes / past its TTL
    released = ledger.reconcile() if ledger is not None else []
    typer.echo(
        json.dumps(
            {
                "dry_run": not execute,
                "pods": _rows(acts),
                "reservations_released": [asdict(e) for e in released],
            },
            indent=2,
        )
    )
    if any(a.action == "still_listed" for a in acts):
        raise typer.Exit(code=1)


@guard_app.command("reconcile")
def guard_reconcile(
    ledger_path: Annotated[Path, typer.Option("--ledger")] = _DEFAULT_STATE / "spend.sqlite",
    daily_cap: Annotated[float, typer.Option("--daily-cap-usd")] = 100.0,
    execute: Annotated[bool, typer.Option("--execute", help="Actually release (default: dry run).")] = False,
) -> None:
    """Release spend reservations whose window process is gone or whose TTL expired (O1 F12)."""
    ledger = SpendLedger(ledger_path, daily_cap_usd=daily_cap, reconcile_on_open=False)
    stale = ledger.reconcile(dry_run=not execute)
    typer.echo(
        json.dumps(
            {
                "dry_run": not execute,
                "released" if execute else "would_release": [asdict(e) for e in stale],
                "open_reserved_usd": ledger.reserved_open(),
                "headroom_usd": ledger.headroom(),
            },
            indent=2,
        )
    )


@guard_app.command("watchdog")
def guard_watchdog(
    once: Annotated[bool, typer.Option("--once", help="Run one check and exit (cron/systemd timer).")] = True,
    interval_s: Annotated[float, typer.Option("--interval-s")] = 300.0,
    prefix: Annotated[str, typer.Option("--prefix")] = POD_PREFIX,
    heartbeat: Annotated[Path, typer.Option("--heartbeat")] = _DEFAULT_STATE / "validator.heartbeat",
    max_heartbeat_age_s: Annotated[float, typer.Option("--max-heartbeat-age-s")] = 1800.0,
    spend_cap: Annotated[float, typer.Option("--spend-cap-usd")] = 50.0,
    latch: Annotated[Path, typer.Option("--latch")] = _DEFAULT_STATE / "watchdog.latch",
) -> None:
    """Kill every livecam-* pod when the validator heartbeat is stale or spend passes the cap; latch."""
    while True:
        with _client() as client:
            rep = PodWatchdog(
                client,
                prefix=prefix,
                heartbeat_path=heartbeat,
                max_heartbeat_age_s=max_heartbeat_age_s,
                spend_cap_usd=spend_cap,
                latch_path=latch,
            ).check_once()
        typer.echo(json.dumps(asdict(rep), indent=2, default=str))
        if once:
            if rep.tripped:
                raise typer.Exit(code=2)
            return
        time.sleep(interval_s)
