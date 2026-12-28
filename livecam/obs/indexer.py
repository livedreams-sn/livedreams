"""WP16 local SQLite chain indexer and commitment registry (Postgres-compatible schema)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from livecam.common.ids import utc_now_iso

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS blocks (
    block INTEGER PRIMARY KEY,
    netuid INTEGER NOT NULL,
    indexed_at TEXT NOT NULL,
    neurons_count INTEGER NOT NULL,
    commitments_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS neuron_snapshots (
    block INTEGER NOT NULL,
    netuid INTEGER NOT NULL,
    uid INTEGER NOT NULL,
    hotkey TEXT NOT NULL,
    coldkey TEXT NOT NULL,
    stake_tao REAL NOT NULL,
    incentive REAL NOT NULL,
    dividends REAL NOT NULL,
    PRIMARY KEY (block, netuid, uid)
);

CREATE TABLE IF NOT EXISTS commitments (
    hotkey TEXT PRIMARY KEY,
    netuid INTEGER NOT NULL,
    block INTEGER NOT NULL,
    window_id INTEGER NOT NULL,
    artifact_hash TEXT NOT NULL,
    hf_repo TEXT NOT NULL,
    hf_revision TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_commitments_hash ON commitments(artifact_hash);
CREATE INDEX IF NOT EXISTS idx_commitments_window ON commitments(window_id, status);
"""


@dataclass(frozen=True)
class IndexedNeuron:
    uid: int
    hotkey: str
    coldkey: str
    stake_tao: float
    incentive: float
    dividends: float


@dataclass(frozen=True)
class IndexedCommitment:
    hotkey: str
    netuid: int
    block: int
    window_id: int
    artifact_hash: str
    hf_repo: str
    hf_revision: str
    status: str
    reason: str
    raw_json: str


class ChainIndexerStore:
    """SQLite persistence for WP16 chain indexer and WP1 commitment deduplication."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ChainIndexerStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def record_block(
        self,
        *,
        block: int,
        netuid: int,
        neurons: list[IndexedNeuron],
        commitments_count: int,
    ) -> None:
        now = utc_now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO blocks (block, netuid, indexed_at, neurons_count, commitments_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (block, netuid, now, len(neurons), commitments_count),
        )
        cur.executemany(
            """
            INSERT OR REPLACE INTO neuron_snapshots
                (block, netuid, uid, hotkey, coldkey, stake_tao, incentive, dividends)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (block, netuid, n.uid, n.hotkey, n.coldkey, n.stake_tao, n.incentive, n.dividends)
                for n in neurons
            ],
        )
        self._conn.commit()

    def has_hotkey(self, hotkey: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM commitments WHERE hotkey = ? AND status = 'accepted' LIMIT 1",
            (hotkey,),
        ).fetchone()
        return row is not None

    def has_artifact_hash(self, artifact_hash: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM commitments WHERE artifact_hash = ? AND status = 'accepted' LIMIT 1",
            (artifact_hash,),
        ).fetchone()
        return row is not None

    def record_accepted_commitment(self, rec: IndexedCommitment) -> None:
        self._conn.execute(
            """
            INSERT OR IGNORE INTO commitments
                (hotkey, netuid, block, window_id, artifact_hash, hf_repo, hf_revision,
                 status, reason, raw_json, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.hotkey,
                rec.netuid,
                rec.block,
                rec.window_id,
                rec.artifact_hash,
                rec.hf_repo,
                rec.hf_revision,
                rec.status,
                rec.reason,
                rec.raw_json,
                utc_now_iso(),
            ),
        )
        self._conn.commit()

    def latest_block(self) -> int | None:
        row = self._conn.execute("SELECT MAX(block) AS b FROM blocks").fetchone()
        if row is None or row["b"] is None:
            return None
        return int(row["b"])

    def list_accepted_commitments(self, *, window_id: int | None = None) -> list[IndexedCommitment]:
        if window_id is None:
            rows = self._conn.execute(
                "SELECT * FROM commitments WHERE status = 'accepted' ORDER BY block ASC, hotkey ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM commitments
                WHERE status = 'accepted' AND window_id = ?
                ORDER BY block ASC, hotkey ASC
                """,
                (window_id,),
            ).fetchall()
        return [
            IndexedCommitment(
                hotkey=str(r["hotkey"]),
                netuid=int(r["netuid"]),
                block=int(r["block"]),
                window_id=int(r["window_id"]),
                artifact_hash=str(r["artifact_hash"]),
                hf_repo=str(r["hf_repo"]),
                hf_revision=str(r["hf_revision"]),
                status=str(r["status"]),
                reason=str(r["reason"]),
                raw_json=str(r["raw_json"]),
            )
            for r in rows
        ]
