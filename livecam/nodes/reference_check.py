"""The validator's reference artifact replays a tape on the validator itself (A4).

When a miner's session failed on a GPU node, the validator replays the same tape against its own
protocol-correct reference artifact (`miner_kit.dummy_artifact`: parses every harness message and audio
chunk strictly, answers `model_error` on anything malformed) with the same harness code, on the validator
host. Nothing here runs on, or reads from, the miner's node, so a miner cannot influence it.

- The reference session fails (a typed session fault or any exception) → the tape or our harness breaks a
  protocol-correct artifact: the miner's failed session on that tape is ours (infra), never counted.
- It completes → the tape is sound; the miner's failure stands.

Only completion counts: frame-rate gates of a reference run on a small validator host measure that host,
not the tape (node capability is checked by the canary on the clean node, see `LiumRemoteEvaluator`).
"""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
from pathlib import Path

from livecam.harness.runner import run_replay_session
from livecam.scheduler.faults import classify_exception


async def _reference_session(tape_dir: Path, work: Path, *, window_id: int, timeout_s: float) -> str:
    from miner_kit.dummy_artifact.server import serve  # validator code; imported lazily (websockets server)

    sock, shm = work / "ref.sock", work / "shm"
    shm.mkdir(parents=True, exist_ok=True)
    stop = asyncio.Event()
    server = asyncio.create_task(serve(socket_path=sock, shm_dir=shm, stop_signal=stop))
    try:
        for _ in range(100):
            if sock.exists():
                break
            await asyncio.sleep(0.05)
        await asyncio.wait_for(
            run_replay_session(socket_path=sock, shm_dir=shm, tape_dir=tape_dir, window_id=window_id),
            timeout=timeout_s,
        )
        return ""
    finally:
        stop.set()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(server, timeout=10)


def reference_replay(tape_dir: Path, *, window_id: int = 0, timeout_s: float = 300.0) -> tuple[bool, str]:
    """`(completed, why)`: replay `tape_dir` against the reference artifact on this host. `why` names the
    fault when the reference could not complete the tape."""
    with tempfile.TemporaryDirectory(prefix="lcref-") as tmp:
        try:
            asyncio.run(_reference_session(tape_dir, Path(tmp), window_id=window_id, timeout_s=timeout_s))
        except Exception as exc:
            code = getattr(exc, "code", None) or type(exc).__name__
            return False, f"fault={classify_exception(exc, untyped='infra')} code={code}: {exc}"[:300]
    return True, ""
