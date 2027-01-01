"""Persistent reserve → settle spend ledger for paid providers (Lium, Venice, TTS).

Pattern from Witness `budget.py` / Refinery `cloud.py:833-872` (sim/docs/validator-best-practices.md §2.1):
every paid action reserves its full forecast cost BEFORE it starts, so parallel rentals cannot all pass a
$0 counter at once; the reservation is settled with the actual cost (Lium `spend_to_date`) or released.
Reservations live in SQLite and survive a crash: an open reservation keeps counting against the daily cap
until it is settled or released. Days are UTC.

Every reservation records its owner (pid, host, the owner process's start time) and a TTL. `reconcile()`
— run when a ledger is opened (validator start-up) and by `livecam nodes guard reconcile|reap` — releases
open reservations whose owner process is gone (same host; a recycled pid is caught by the start time) or
whose TTL expired (any host), so a killed window process no longer eats the daily cap (O1 F12). Spend of a
pod that outlived its process is booked by the reaper when it terminates the pod.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib
import os
import socket
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

EntryStatus = Literal["reserved", "settled", "released"]

DEFAULT_TTL_S = 6 * 3600.0  # reservations without an explicit TTL (also legacy rows without one)
_START_SLACK_S = 2.0  # tolerance when comparing process start times
_IMPORT_TIME = time.time()


def _process_started_at(pid: int | None = None) -> float | None:
    """Start time (epoch s) of a process; None when it cannot be read. Uses psutil when installed."""
    try:
        psutil: Any = importlib.import_module("psutil")  # optional (no stubs); not a declared dependency
    except ImportError:
        return _IMPORT_TIME if pid in (None, os.getpid()) else None
    try:
        proc = psutil.Process(pid) if pid is not None else psutil.Process()
        return float(proc.create_time())
    except Exception:
        return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by someone else
        return True
    except OSError:
        return False
    return True


def owner_alive(pid: int, started_at: float | None) -> bool:
    """The process `pid` on this host is alive and is the same process that made the reservation."""
    if not _pid_alive(pid):
        return False
    if started_at is None:
        return True
    actual = _process_started_at(pid)
    return actual is None or abs(actual - started_at) <= _START_SLACK_S


class BudgetExceeded(RuntimeError):
    """A reservation would push today's spend + open reservations over the daily cap. `may_free`: only other
    open reservations stand in the way, so it fits once one of them is settled."""

    def __init__(self, message: str, *, may_free: bool = False) -> None:
        super().__init__(message)
        self.may_free = may_free


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    key: str
    provider: str
    usd: float
    day: str
    created_at: float


@dataclass(frozen=True)
class LedgerEntry:
    reservation_id: str
    key: str
    provider: str
    day: str
    reserved_usd: float
    actual_usd: float | None
    status: EntryStatus
    created_at: float
    settled_at: float | None
    note: str
    pid: int | None = None  # owner process
    host: str | None = None
    started_at: float | None = None  # owner process start time (detects a recycled pid)
    ttl_s: float | None = None

    def expires_at(self) -> float:
        return self.created_at + (self.ttl_s if self.ttl_s is not None else DEFAULT_TTL_S)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS spend (
    reservation_id TEXT PRIMARY KEY,
    key TEXT NOT NULL,
    provider TEXT NOT NULL,
    day TEXT NOT NULL,
    reserved_usd REAL NOT NULL,
    actual_usd REAL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    settled_at REAL,
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS spend_day ON spend(day);
"""
# Columns added 2026-12-20 (reservation owner + TTL); old ledgers are migrated in place.
_OWNER_COLUMNS: tuple[tuple[str, str], ...] = (
    ("pid", "INTEGER"),
    ("host", "TEXT"),
    ("started_at", "REAL"),
    ("ttl_s", "REAL"),
)
_ENTRY_COLUMNS = (
    "reservation_id, key, provider, day, reserved_usd, actual_usd, status, created_at, settled_at, note, "
    "pid, host, started_at, ttl_s"
)


class SpendLedger:
    """SQLite reserve/settle ledger with a UTC daily cap (thread- and process-safe via SQLite locking)."""

    def __init__(
        self,
        path: Path,
        *,
        daily_cap_usd: float,
        clock: Callable[[], float] = time.time,
        reconcile_on_open: bool = True,
        default_ttl_s: float = DEFAULT_TTL_S,
    ) -> None:
        if daily_cap_usd < 0:
            raise ValueError("daily_cap_usd must be >= 0")
        self.path = path
        self.daily_cap_usd = float(daily_cap_usd)
        self.default_ttl_s = float(default_ttl_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._host = socket.gethostname()
        self._pid = os.getpid()
        self._started_at = _process_started_at()
        self.reconciled: list[LedgerEntry] = []
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(_SCHEMA)
            have = {r[1] for r in con.execute("PRAGMA table_info(spend)").fetchall()}
            for col, typ in _OWNER_COLUMNS:
                if col not in have:
                    with contextlib.suppress(sqlite3.OperationalError):  # a concurrent opener added it
                        con.execute(f"ALTER TABLE spend ADD COLUMN {col} {typ}")
        if reconcile_on_open:
            self.reconciled = self.reconcile()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            yield con
        finally:
            con.close()

    def _day(self, ts: float | None = None) -> str:
        t = self._clock() if ts is None else ts
        return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%d")

    # -- queries -------------------------------------------------------------
    def spent_today(self) -> float:
        """Settled actual spend today (released reservations count 0)."""
        with self._connect() as con:
            row = con.execute(
                "SELECT COALESCE(SUM(actual_usd), 0) FROM spend WHERE day = ? AND status = 'settled'",
                (self._day(),),
            ).fetchone()
        return round(float(row[0]), 6)

    def reserved_open(self) -> float:
        """Open reservations (any day): they keep counting against today's cap until settled/released."""
        with self._connect() as con:
            row = con.execute(
                "SELECT COALESCE(SUM(reserved_usd), 0) FROM spend WHERE status = 'reserved'"
            ).fetchone()
        return round(float(row[0]), 6)

    def headroom(self) -> float:
        return round(max(0.0, self.daily_cap_usd - self.spent_today() - self.reserved_open()), 6)

    def entries(self, day: str | None = None) -> list[LedgerEntry]:
        q = f"SELECT {_ENTRY_COLUMNS} FROM spend"
        args: tuple[str, ...] = ()
        if day is not None:
            q += " WHERE day = ?"
            args = (day,)
        q += " ORDER BY created_at, reservation_id"
        with self._connect() as con:
            rows = con.execute(q, args).fetchall()
        return [
            LedgerEntry(
                reservation_id=r[0],
                key=r[1],
                provider=r[2],
                day=r[3],
                reserved_usd=float(r[4]),
                actual_usd=None if r[5] is None else float(r[5]),
                status=r[6],
                created_at=float(r[7]),
                settled_at=None if r[8] is None else float(r[8]),
                note=r[9] or "",
                pid=None if r[10] is None else int(r[10]),
                host=r[11],
                started_at=None if r[12] is None else float(r[12]),
                ttl_s=None if r[13] is None else float(r[13]),
            )
            for r in rows
        ]

    def open_reservations(self) -> list[LedgerEntry]:
        return [e for e in self.entries() if e.status == "reserved"]

    # -- mutations -------------------------------------------------------------
    def reserve(
        self, *, key: str, provider: str, usd: float, note: str = "", ttl_s: float | None = None
    ) -> Reservation:
        """Reserve `usd` before spending it; raises BudgetExceeded past the daily cap.

        `ttl_s` bounds how long the reservation may stay open (default `default_ttl_s`): past it,
        `reconcile()` releases it even if its owner process still runs.
        """
        if usd < 0:
            raise ValueError("usd must be >= 0")
        ttl = self.default_ttl_s if ttl_s is None else float(ttl_s)
        if ttl <= 0:
            raise ValueError("ttl_s must be > 0")
        now = self._clock()
        day = self._day(now)
        rid = f"r-{uuid.uuid4().hex[:16]}"
        with self._lock, self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                spent = float(
                    con.execute(
                        "SELECT COALESCE(SUM(actual_usd), 0) FROM spend WHERE day = ? AND status = 'settled'",
                        (day,),
                    ).fetchone()[0]
                )
                open_res = float(
                    con.execute(
                        "SELECT COALESCE(SUM(reserved_usd), 0) FROM spend WHERE status = 'reserved'"
                    ).fetchone()[0]
                )
                if spent + open_res + usd > self.daily_cap_usd + 1e-9:
                    con.execute("ROLLBACK")
                    raise BudgetExceeded(
                        f"reserve ${usd:.2f} for {key!r} refused: spent ${spent:.2f} + open ${open_res:.2f} "
                        f"> daily cap ${self.daily_cap_usd:.2f}",
                        may_free=spent + usd <= self.daily_cap_usd + 1e-9,
                    )
                con.execute(
                    "INSERT INTO spend (reservation_id, key, provider, day, reserved_usd, actual_usd, "
                    "status, created_at, settled_at, note, pid, host, started_at, ttl_s) "
                    "VALUES (?, ?, ?, ?, ?, NULL, 'reserved', ?, NULL, ?, ?, ?, ?, ?)",
                    (
                        rid,
                        key,
                        provider,
                        day,
                        float(usd),
                        now,
                        note,
                        self._pid,
                        self._host,
                        self._started_at,
                        ttl,
                    ),
                )
                con.execute("COMMIT")
            except BudgetExceeded:
                raise
            except Exception:
                con.execute("ROLLBACK")
                raise
        return Reservation(
            reservation_id=rid, key=key, provider=provider, usd=float(usd), day=day, created_at=now
        )

    def reduce(self, reservation_id: str, usd: float) -> None:
        """Lower an open reservation once the real price is known: it holds no more than the run can cost."""
        with self._lock, self._connect() as con:
            con.execute(
                "UPDATE spend SET reserved_usd = MIN(reserved_usd, ?) "
                "WHERE reservation_id = ? AND status = 'reserved'",
                (max(0.0, float(usd)), reservation_id),
            )

    def settle(self, reservation_id: str, *, actual_usd: float | None, note: str = "") -> None:
        """Close a reservation with the actual cost; None = unknown → the reserved amount is booked."""
        with self._lock, self._connect() as con:
            row = con.execute(
                "SELECT reserved_usd, status, note FROM spend WHERE reservation_id = ?", (reservation_id,)
            ).fetchone()
            if row is None:
                raise KeyError(reservation_id)
            if row[1] != "reserved":
                return  # idempotent
            actual = float(row[0]) if actual_usd is None else max(0.0, float(actual_usd))
            con.execute(
                "UPDATE spend SET actual_usd = ?, status = 'settled', settled_at = ?, note = ? "
                "WHERE reservation_id = ?",
                (actual, self._clock(), _join_note(row[2], note), reservation_id),
            )

    def release(self, reservation_id: str, note: str = "") -> None:
        """Cancel a reservation that never turned into spend (e.g. the rental failed before creation)."""
        with self._lock, self._connect() as con:
            row = con.execute(
                "SELECT status, note FROM spend WHERE reservation_id = ?", (reservation_id,)
            ).fetchone()
            if row is None:
                raise KeyError(reservation_id)
            if row[0] != "reserved":
                return
            con.execute(
                "UPDATE spend SET actual_usd = 0, status = 'released', settled_at = ?, note = ? "
                "WHERE reservation_id = ?",
                (self._clock(), _join_note(row[1], note), reservation_id),
            )

    def reconcile(
        self,
        *,
        dry_run: bool = False,
        is_alive: Callable[[int, float | None], bool] = owner_alive,
    ) -> list[LedgerEntry]:
        """Release open reservations left behind by a dead process or past their TTL; return them.

        Owner liveness is only checked on this host (a pid means nothing elsewhere); reservations of other
        hosts and legacy rows without an owner are released only when their TTL (`default_ttl_s` if unset)
        expired. `dry_run` reports without changing anything.
        """
        now = self._clock()
        stale: list[tuple[LedgerEntry, str]] = []
        for e in self.open_reservations():
            if now >= e.expires_at():
                ttl = e.ttl_s if e.ttl_s is not None else self.default_ttl_s
                stale.append((e, f"reconciled: TTL {ttl:.0f} s expired"))
            elif (
                e.pid is not None
                and e.host == self._host
                and e.pid != self._pid
                and not is_alive(e.pid, e.started_at)
            ):
                stale.append((e, f"reconciled: owner process {e.pid}@{e.host} is gone"))
        if not dry_run:
            for e, why in stale:
                self.release(e.reservation_id, note=why)
        return [e for e, _ in stale]

    def record(self, *, key: str, provider: str, usd: float, note: str = "") -> str:
        """Book a spend that was not reserved (e.g. the reaper found an orphan pod); bypasses the cap."""
        now = self._clock()
        rid = f"x-{uuid.uuid4().hex[:16]}"
        with self._lock, self._connect() as con:
            con.execute(
                "INSERT INTO spend (reservation_id, key, provider, day, reserved_usd, actual_usd, status, "
                "created_at, settled_at, note) VALUES (?, ?, ?, ?, 0, ?, 'settled', ?, ?, ?)",
                (rid, key, provider, self._day(now), max(0.0, float(usd)), now, now, note),
            )
        return rid


def _join_note(old: str | None, new: str) -> str:
    if not new:
        return old or ""
    return f"{old}; {new}" if old else new
