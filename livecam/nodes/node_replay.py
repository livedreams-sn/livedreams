"""Runs ON the GPU node: replay tapes against the miner's model socket and record the results.

  python -m livecam.nodes.node_replay --socket /root/sim/model.sock --tapes /root/sim/tapes \
      --out /root/sim/out/replay
  python -m livecam.nodes.node_replay ... --streams 4 --only screen_01      # concurrent-stream check (P0-1)

Per tape directory (has tape.json): `<out>/<tape>/session_result.json` + `recording.mp4`, or `error.txt` when
the model crashed / timed out / broke the protocol (recorded, never aborts the run). The first line of
`error.txt` is `fault=<miner|infra|no_capacity> code=<code>` (`SessionFault` / `HarnessFault` codes of
`livecam.harness.runner`), then the traceback. `--ring-uid/--ring-gid` hand the frame rings to a sandboxed
model's uid (the harness runs as root on the node). `--streams N` runs N
concurrent streams of the selected tape(s) through `run_multistream_replay` and writes `stream_check.json`
(per-stream effective fps, gate results and the cross-stream frame-copy overlap). GPU utilisation is sampled
every second into `<out>/gpu_samples.csv`. Port of sim/remote_replay.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
import traceback
from pathlib import Path

from livecam.harness.runner import run_multistream_replay, run_replay_session
from livecam.scheduler.faults import classify_exception, is_typed


def fault_header(exc: BaseException) -> str:
    """First line of error.txt: who is at fault and the typed code. The model's failures are typed by the
    harness (`SessionFault`); a session that outlives its backstop deadline is a hang (`TimeoutError`,
    replayed once by the validator before it counts, C1); any other untyped exception is our harness's (A2:
    infra, the session is replayed once and never counted against the miner)."""
    code = getattr(exc, "code", None) or type(exc).__name__
    kind = "miner" if isinstance(exc, TimeoutError) and not is_typed(exc) else None
    return f"fault={kind or classify_exception(exc, untyped='infra')} code={code}"


def _ring_owner(args: argparse.Namespace) -> tuple[int, int] | None:
    if args.ring_uid is None:
        return None
    return int(args.ring_uid), int(args.ring_gid if args.ring_gid is not None else args.ring_uid)


def _start_gpu_sampler(out: Path) -> subprocess.Popen[bytes] | None:
    try:
        return subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
                "--format=csv,noheader,nounits",
                "-l",
                "1",
            ],
            stdout=(out / "gpu_samples.csv").open("wb"),
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return None


def _tape_dirs(tapes: Path, only: list[str] | None) -> list[Path]:
    dirs = sorted(p.parent for p in tapes.glob("*/tape.json"))
    return [d for d in dirs if not only or d.name in only]


def replay_all(args: argparse.Namespace) -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for tape_dir in _tape_dirs(args.tapes, args.only):
        dst = args.out / tape_dir.name
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        row: dict[str, object] = {"tape": tape_dir.name, "started": t0}
        try:
            res = asyncio.run(
                asyncio.wait_for(
                    run_replay_session(
                        socket_path=args.socket,
                        shm_dir=args.shm_dir,
                        tape_dir=tape_dir,
                        window_id=args.window_id,
                        record_mp4_path=dst / "recording.mp4",
                        connect_timeout_s=args.connect_timeout,
                        ring_owner=_ring_owner(args),
                        pixfmt=getattr(args, "pixfmt", "RGB24"),  # validators always ask for RGB24
                    ),
                    timeout=args.session_timeout,
                )
            )
            (dst / "session_result.json").write_text(res.model_dump_json(indent=2))
            row["ok"] = True
        except Exception as exc:  # model crash, timeout, protocol violation: a failed session, not a crash
            (dst / "error.txt").write_text(fault_header(exc) + "\n" + traceback.format_exc())
            row["ok"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"[:500]
        row["wall_s"] = round(time.time() - t0, 1)
        summary.append(row)
        print(json.dumps(row), flush=True)
    return summary


def multistream(args: argparse.Namespace) -> dict[str, object]:
    tape_dirs = _tape_dirs(args.tapes, args.only)
    if not tape_dirs:
        return {"declared": args.streams, "verified": False, "passed": False, "reason": "no tapes"}
    if not 1 < args.streams <= 8:
        reason = "streams must be 2..8"
        return {"declared": args.streams, "verified": False, "passed": False, "reason": reason}
    dirs = [tape_dirs[i % len(tape_dirs)] for i in range(args.streams)]
    rec_dir = args.out / "multistream"
    rec_dir.mkdir(parents=True, exist_ok=True)
    try:
        results, overlap = asyncio.run(
            asyncio.wait_for(
                run_multistream_replay(
                    socket_path=args.socket,
                    shm_dir=args.shm_dir,
                    tape_dirs=dirs,
                    seed=f"multistream:{args.window_id}",
                    record_dir=rec_dir,
                    window_id=args.window_id,
                    ring_owner=_ring_owner(args),
                ),
                timeout=args.session_timeout,
            )
        )
    except Exception as exc:
        return {
            "declared": args.streams,
            "verified": True,
            "passed": False,
            "reason": f"concurrent run failed: {type(exc).__name__}: {exc}"[:300],
        }
    per_fps = [round(r.effective_fps, 2) for r in results]
    failed = sorted({g.name for r in results for g in r.gates if not g.passed})
    passed = (
        len(results) == args.streams
        and all(f >= args.min_stream_fps for f in per_fps)
        and overlap <= args.max_overlap
        and not (set(failed) & {"max_gap_ms_300", "no_black_frames", "fps_min_24"})
    )
    for i, r in enumerate(results):
        (rec_dir / f"stream_{i}.session_result.json").write_text(r.model_dump_json(indent=2))
    return {
        "declared": args.streams,
        "verified": True,
        "passed": passed,
        "per_stream_fps": per_fps,
        "overlap_ratio": overlap,
        "reason": (
            f"{len(results)} concurrent streams, min fps {min(per_fps) if per_fps else 0:.1f}, "
            f"overlap {overlap:.3f}" + (f", failed gates {failed}" if failed else "")
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", type=Path, required=True)
    ap.add_argument("--shm-dir", type=Path, default=Path("/dev/shm"))
    ap.add_argument("--tapes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window-id", type=int, default=0)
    ap.add_argument("--connect-timeout", type=float, default=120.0)
    ap.add_argument("--session-timeout", type=float, default=600.0)
    ap.add_argument("--only", nargs="*", default=None, help="tape dir names to run")
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--min-stream-fps", type=float, default=20.0)
    ap.add_argument("--max-overlap", type=float, default=0.05)
    ap.add_argument("--ring-uid", type=int, default=None, help="chown frame rings to this uid (sandbox)")
    ap.add_argument("--ring-gid", type=int, default=None)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    sampler = _start_gpu_sampler(args.out)
    try:
        if args.streams > 1:
            check = multistream(args)
            (args.out / "stream_check.json").write_text(json.dumps(check, indent=2))
            print(json.dumps(check), flush=True)
        else:
            summary = replay_all(args)
            (args.out / "replay_summary.json").write_text(json.dumps(summary, indent=2))
    finally:
        if sampler is not None:
            sampler.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
