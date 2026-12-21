#!/usr/bin/env python3
"""Node side of the validator's artifact mirror (stdlib only: runs with any python3 >= 3.9 on a GPU node).

The validator keeps a copy of every miner artifact it evaluates in its own bucket, once per content hash
(`livecam.nodes.asset_mirror`): a manifest plus content-addressed chunks `<prefix>/chunks/<sha256>`. GPU nodes
never get bucket credentials; they get a spec file with short-lived presigned URLs, one per chunk.

  scan  --root DIR --include REL [REL ...] [--chunk-size N] [--exclude GLOB ...]
        → manifest JSON on stdout: every file under the included paths with size, sha256 and chunk sha256s
  push  --root DIR --spec SPEC [--streams N]
        upload the chunks named in SPEC["urls"] (presigned PUT) from the files of SPEC["manifest"]
  fetch --dest DIR --spec SPEC [--streams N]
        download every chunk (presigned GET, many parallel keep-alive streams), verify each chunk's
        sha256 while writing it into `<file>.partial`, rename a file into place only when all its chunks
        verified, then write `<DIR>/.assets/<name>.complete` (the content hash). Nothing partial is ever
        trusted: a chunk that fails its hash is fetched again, a file with a missing chunk never gets its
        final name, and the marker is written last. A re-run skips files already recorded as verified in
        `<DIR>/.assets/<name>.state.json`. Each file gets the mode and mtime it had when it was scanned
        (engines key caches on a file's path, size and mtime, e.g. LightX2V's AdaLN cache).

SPEC = {"manifest": {...}, "urls": {"<chunk sha256>": "<presigned url>", ...}}
Last stdout line of push/fetch: `ASSETS_DONE {"bytes": ..., "seconds": ..., "mb_s": ...}`; exit 0 only then.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import http.client
import json
import os
import queue
import sys
import threading
import time
import urllib.parse
import zlib
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_CHUNK = 64 << 20
BLOCK = 4 << 20
RETRIES = 6
TIMEOUT_S = 30.0  # per socket operation
MIN_CHUNK_DEADLINE_S = 45.0  # a chunk slower than max(this, 5x the median chunk) is dropped and fetched again


META_DIR = ".assets"


def safe_rel(rel: str) -> str:
    """A manifest path may only name a file below its destination: relative, no `..`/`.`/empty parts, no
    backslash, and never inside the fetcher's own `.assets/` bookkeeping directory."""
    parts = rel.split("/")
    if (
        not rel
        or "\\" in rel
        or rel.startswith("/")
        or any(p in ("", ".", "..") for p in parts)
        or parts[0] == META_DIR
    ):
        raise ValueError(f"unsafe manifest path: {rel!r}")
    return PurePosixPath(rel).as_posix()


# ---------------------------------------------------------------------------------------------------------
# scan
# ---------------------------------------------------------------------------------------------------------
def _hash_file(path: Path, chunk: int) -> tuple[str, list[str]]:
    whole = hashlib.sha256()
    chunks: list[str] = []
    with path.open("rb") as f:
        while True:
            h = hashlib.sha256()
            left = chunk
            got = 0
            while left:
                buf = f.read(min(BLOCK, left))
                if not buf:
                    break
                h.update(buf)
                whole.update(buf)
                left -= len(buf)
                got += len(buf)
            if got == 0:
                break
            chunks.append(h.hexdigest())
            if got < chunk:
                break
    if not chunks:  # empty file: one empty chunk keeps the format uniform
        chunks.append(hashlib.sha256(b"").hexdigest())
    return whole.hexdigest(), chunks


def scan(root: Path, include: list[str], exclude: list[str], chunk: int, workers: int) -> dict[str, Any]:
    files: list[Path] = []
    for inc in include:
        base = root / safe_rel(inc)
        if base.is_file():
            files.append(base)
        elif base.is_dir():
            files.extend(p for p in sorted(base.rglob("*")) if p.is_file() and not p.is_symlink())
        else:
            raise FileNotFoundError(base)
    rels = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        if any(fnmatch.fnmatch(rel, g) for g in exclude):
            continue
        rels.append(rel)
    rels = sorted(set(rels))
    out: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()
    q: queue.Queue[str] = queue.Queue()
    for r in sorted(rels, key=lambda r: -(root / r).stat().st_size):  # biggest first: balance the pool
        q.put(r)
    errors: list[BaseException] = []

    def work() -> None:
        while True:
            try:
                rel = q.get_nowait()
            except queue.Empty:
                return
            try:
                p = root / rel
                st = p.stat()
                sha, chunks = _hash_file(p, chunk)
                with lock:
                    out[rel] = {
                        "path": rel,
                        "size": st.st_size,
                        "sha256": sha,
                        "chunks": chunks,
                        "mode": st.st_mode & 0o777,
                        "mtime_ns": st.st_mtime_ns,
                    }
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

    ts = [threading.Thread(target=work, daemon=True) for _ in range(max(1, workers))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errors:
        raise errors[0]
    return {"version": 1, "chunk_size": chunk, "files": [out[r] for r in sorted(out)]}


# ---------------------------------------------------------------------------------------------------------
# HTTP with one keep-alive connection per thread and host
# ---------------------------------------------------------------------------------------------------------
class _Conns(threading.local):
    def __init__(self) -> None:
        self.by_host: dict[tuple[str, str], http.client.HTTPConnection] = {}


_CONNS = _Conns()


def _conn(scheme: str, netloc: str) -> http.client.HTTPConnection:
    key = (scheme, netloc)
    c = _CONNS.by_host.get(key)
    if c is None:
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        c = cls(netloc, timeout=TIMEOUT_S)
        _CONNS.by_host[key] = c
    return c


def _drop(scheme: str, netloc: str) -> None:
    c = _CONNS.by_host.pop((scheme, netloc), None)
    if c is not None:
        with contextlib.suppress(OSError):
            c.close()


_datasync = getattr(os, "fdatasync", os.fsync)  # macOS (tests) has no fdatasync


class ChunkError(Exception):
    pass


def _check(data: bytes, length: int, want_sha: str) -> None:
    if len(data) != length:
        raise ChunkError(f"chunk {want_sha[:12]}: {len(data)} bytes, want {length}")
    if hashlib.sha256(data).hexdigest() != want_sha:
        raise ChunkError(f"chunk {want_sha[:12]}: sha256 mismatch")


def _decode(data: bytes, codec: str | None, want_sha: str) -> bytes:
    if not codec:
        return data
    if codec == "zlib":
        try:
            return zlib.decompress(data)
        except zlib.error as exc:
            raise ChunkError(f"chunk {want_sha[:12]}: zlib: {exc}") from exc
    raise ChunkError(f"chunk {want_sha[:12]}: unknown codec {codec!r}")


class ChunkClock:
    """Recent chunk durations: a chunk that takes far longer than its peers is on a stalled connection
    (seen on Lium JP: one image chunk held the image back for ~280 s); dropping it and fetching again on a
    fresh connection costs one chunk, waiting for it can stall the consumer of a `first` file."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.recent: list[float] = []

    def deadline(self) -> float:
        with self.lock:
            xs = sorted(self.recent[-64:])
        med = xs[len(xs) // 2] if len(xs) >= 8 else 0.0
        return time.monotonic() + max(MIN_CHUNK_DEADLINE_S, 5.0 * med)

    def add(self, seconds: float) -> None:
        with self.lock:
            self.recent.append(seconds)
            del self.recent[:-256]


def _get_into(
    url: str,
    fd: int,
    offset: int,
    length: int,
    want_sha: str,
    codec: str | None = None,
    deadline: float | None = None,
) -> None:
    """GET one chunk and pwrite it at offset; raise ChunkError unless its (decoded) bytes match want_sha, or
    when it is not complete by `deadline` (monotonic). Raw chunks stream to disk while hashing; encoded
    (zlib) chunks are decoded in memory first."""
    u = urllib.parse.urlsplit(url)
    if u.scheme == "file":  # local stores (tests, dev): same verification
        data = _decode(Path(urllib.parse.unquote(u.path)).read_bytes(), codec, want_sha)
        _check(data, length, want_sha)
        os.pwrite(fd, data, offset)
        return
    path = u.path + ("?" + u.query if u.query else "")
    c = _conn(u.scheme, u.netloc)
    try:
        c.request("GET", path, headers={"User-Agent": "livecam-asset-node/1", "Accept-Encoding": "identity"})
        r = c.getresponse()
        if r.status != 200:
            body = r.read(300)
            raise ChunkError(f"chunk {want_sha[:12]}: HTTP {r.status} {body[:200]!r}")
        h = hashlib.sha256()
        packed = bytearray()
        pos = 0
        while True:
            buf = r.read1(BLOCK)  # returns what arrived: the deadline is checked even on a trickle
            if not buf:
                break
            if deadline is not None and time.monotonic() > deadline:
                raise ChunkError(f"chunk {want_sha[:12]}: stalled ({pos} B), fetching it again")
            if codec:
                packed += buf
                if len(packed) > length + (1 << 20):
                    raise ChunkError(f"chunk {want_sha[:12]}: encoded body larger than the chunk")
                continue
            if pos + len(buf) > length:
                raise ChunkError(f"chunk {want_sha[:12]}: longer than {length}")
            h.update(buf)
            os.pwrite(fd, buf, offset + pos)
            pos += len(buf)
        if codec:
            data = _decode(bytes(packed), codec, want_sha)
            _check(data, length, want_sha)
            os.pwrite(fd, data, offset)
            return
        if pos != length:
            raise ChunkError(f"chunk {want_sha[:12]}: short read {pos}/{length}")
        if h.hexdigest() != want_sha:
            raise ChunkError(f"chunk {want_sha[:12]}: sha256 mismatch")
    except (OSError, http.client.HTTPException, ChunkError):
        _drop(u.scheme, u.netloc)
        raise


def _put_from(url: str, data: bytes) -> None:
    u = urllib.parse.urlsplit(url)
    if u.scheme == "file":
        p = Path(urllib.parse.unquote(u.path))
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
        return
    path = u.path + ("?" + u.query if u.query else "")
    c = _conn(u.scheme, u.netloc)
    try:
        c.request(
            "PUT",
            path,
            body=data,
            headers={"Content-Length": str(len(data)), "User-Agent": "livecam-asset-node/1"},
        )
        r = c.getresponse()
        body = r.read()
        if r.status not in (200, 201, 204):
            raise ChunkError(f"PUT HTTP {r.status} {body[:200]!r}")
    except (OSError, http.client.HTTPException, ChunkError):
        _drop(u.scheme, u.netloc)
        raise


def _run_pool(
    jobs: list[Any],
    fn: Any,
    streams: int,
    total_bytes: int,
    label: str,
    on_done: Any = None,
) -> tuple[int, list[str]]:
    """Run fn(job) -> bytes over a thread pool with retries, in job order; on_done(job) after each success.
    A job that still fails after RETRIES attempts stops the pool (no point fetching the rest)."""
    q: queue.Queue[Any] = queue.Queue()
    for j in jobs:
        q.put(j)
    done_bytes = [0]
    errors: list[str] = []
    lock = threading.Lock()
    t0 = time.monotonic()
    stop = threading.Event()
    failed = threading.Event()

    def progress() -> None:
        while not stop.wait(10.0):
            with lock:
                b = done_bytes[0]
            dt = time.monotonic() - t0
            print(
                f"[{label}] {b / 1e9:7.2f}/{total_bytes / 1e9:.2f} GB  {b / 1e6 / max(dt, 1e-6):7.1f} MB/s  "
                f"{dt:6.0f} s",
                flush=True,
            )

    def work() -> None:
        while not failed.is_set():
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            last = ""
            for attempt in range(RETRIES):
                try:
                    n = fn(job)
                    with lock:
                        done_bytes[0] += n
                    if on_done is not None:
                        on_done(job)
                    break
                except Exception as exc:  # noqa: BLE001 - retried, then reported
                    last = f"{type(exc).__name__}: {exc}"
                    if failed.is_set():
                        return
                    time.sleep(min(30.0, 1.5 * 2**attempt))
            else:
                with lock:
                    errors.append(last)
                failed.set()

    pt = threading.Thread(target=progress, daemon=True)
    pt.start()
    ts = [threading.Thread(target=work, daemon=True) for _ in range(max(1, streams))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stop.set()
    return done_bytes[0], errors


# ---------------------------------------------------------------------------------------------------------
# fetch / push
# ---------------------------------------------------------------------------------------------------------
def _layout(manifest: dict[str, Any]) -> list[tuple[dict[str, Any], int, int, str]]:
    """(file, offset, length, chunk sha) for every chunk of every file."""
    cs = int(manifest["chunk_size"])
    out = []
    for f in manifest["files"]:
        size = int(f["size"])
        for i, sha in enumerate(f["chunks"]):
            off = i * cs
            out.append((f, off, max(0, min(cs, size - off)), sha))
    return out


def _first_rank(rel: str, first: list[str]) -> int:
    for i, p in enumerate(first):
        if rel == p or rel.startswith(p.rstrip("/") + "/"):
            return i
    return len(first)


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def fetch(
    dest: Path, spec: dict[str, Any], streams: int, first: list[str] | None = None, sync: bool = False
) -> dict[str, Any]:
    """Fetch every file of the manifest into dest (see the module docstring for the guarantees).

    Files listed in `first` (paths or directory prefixes) are fetched before the rest. Each file is renamed
    into place as soon as its own chunks verified, so a consumer may start on it while the rest streams in:
    while `<dest>/.assets/<name>.fetching` exists, a file at its final path is complete and verified;
    `<name>.complete` = all files, `<name>.failed` = the transfer failed (reason inside)."""
    man = spec["manifest"]
    urls: dict[str, str] = spec["urls"]
    name = str(man.get("name") or "assets")
    content_hash = str(man.get("content_hash") or "")
    first = first or []
    meta = dest / META_DIR
    meta.mkdir(parents=True, exist_ok=True)
    marker, fetching, failed = (meta / f"{name}.{x}" for x in ("complete", "fetching", "failed"))
    state_path = meta / f"{name}.state.json"
    marker.unlink(missing_ok=True)  # never trusted while (re)fetching
    failed.unlink(missing_ok=True)
    state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text())
        except ValueError:
            state = {}
    if state.get("content_hash") != content_hash:
        state = {"content_hash": content_hash, "files": {}}
    t0 = time.monotonic()
    todo: list[dict[str, Any]] = []
    skipped = 0
    for f in man["files"]:
        rel = safe_rel(f["path"])
        final = dest / rel
        rec = state["files"].get(rel)
        if (
            rec
            and final.is_file()
            and final.stat().st_size == int(f["size"])
            and rec.get("sha256") == f["sha256"]
            and int(rec.get("mtime_ns", -1)) == final.stat().st_mtime_ns
        ):
            skipped += 1
            continue
        missing = [c for c in f["chunks"] if c not in urls]
        if missing:
            raise SystemExit(f"spec has no URL for {len(missing)} chunk(s) of {rel}")
        todo.append(f)
    todo.sort(key=lambda f: _first_rank(f["path"], first))  # stable: manifest order otherwise
    fds: dict[str, int] = {}
    left: dict[str, int] = {}
    for f in todo:
        rel = safe_rel(f["path"])
        final = dest / rel
        if final.is_symlink() or final.exists():  # a stale copy must never pass for a verified one
            final.unlink()
        part = dest / (rel + ".partial")
        part.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(part, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(fd, int(f["size"]))
        fds[rel] = fd
        left[rel] = len(f["chunks"])
    _atomic_write(fetching, content_hash + "\n")
    flock = threading.Lock()

    def finalize(f: dict[str, Any]) -> None:
        rel = safe_rel(f["path"])
        final = dest / rel
        os.close(fds.pop(rel))
        os.replace(dest / (rel + ".partial"), final)
        os.chmod(final, int(f.get("mode", 0o644)) | 0o444)  # readable by the sandbox uid
        if f.get("mtime_ns") is not None:  # file identity (size + mtime) survives: caches keyed on it
            os.utime(final, ns=(int(f["mtime_ns"]), int(f["mtime_ns"])))
        state["files"][rel] = {"sha256": f["sha256"], "mtime_ns": final.stat().st_mtime_ns}
        _atomic_write(state_path, json.dumps(state))

    def on_done(job: tuple[dict[str, Any], int, int, str]) -> None:
        f = job[0]
        rel = safe_rel(f["path"])
        with flock:
            left[rel] -= 1
            if left[rel] == 0:
                finalize(f)

    jobs = _layout({**man, "files": todo})
    total = sum(j[2] for j in jobs)

    encodings: dict[str, str] = dict(man.get("encodings") or {})

    clock = ChunkClock()

    def one(job: tuple[dict[str, Any], int, int, str]) -> int:
        f, off, ln, sha = job
        t = time.monotonic()
        fd = fds[safe_rel(f["path"])]
        _get_into(urls[sha], fd, off, ln, sha, encodings.get(sha), clock.deadline())
        if (
            sync
        ):  # tried against slow concurrent `docker load`s: it did not speed them up, it slowed the fetch
            _datasync(fd)
        clock.add(time.monotonic() - t)
        return ln

    try:
        got, errors = _run_pool(jobs, one, streams, total, "fetch", on_done=on_done)
        if errors:
            raise ChunkError(f"{len(errors)} chunk(s) failed: {errors[:3]}")
    except BaseException as exc:
        _atomic_write(failed, f"{type(exc).__name__}: {exc}"[:2000] + "\n")
        fetching.unlink(missing_ok=True)
        print(f"FETCH_FAILED {exc}", flush=True)
        raise SystemExit(2) from exc
    finally:
        for fd in fds.values():
            os.close(fd)
    _atomic_write(marker, content_hash + "\n")
    fetching.unlink(missing_ok=True)
    dt = time.monotonic() - t0
    return {
        "name": name,
        "content_hash": content_hash,
        "files": len(man["files"]),
        "fetched_files": len(todo),
        "skipped_files": skipped,
        "bytes": got,
        "seconds": round(dt, 1),
        "mb_s": round(got / 1e6 / max(dt, 1e-6), 1),
        "streams": streams,
    }


def push(root: Path, spec: dict[str, Any], streams: int, codec: str = "") -> dict[str, Any]:
    """Upload the chunks named in spec["urls"]. With codec "zlib" a chunk is stored zlib-compressed when that
    saves >= 5 % (FP8 weights: ~17 %); the object is then smaller than the chunk, which is how the mirror tool
    records the chunk's encoding in the manifest."""
    man = spec["manifest"]
    urls: dict[str, str] = spec["urls"]
    t0 = time.monotonic()
    seen: set[str] = set()
    jobs = []
    for f, off, ln, sha in _layout(man):
        if sha in urls and sha not in seen:
            seen.add(sha)
            jobs.append((root / safe_rel(f["path"]), off, ln, sha))
    total = sum(j[2] for j in jobs)
    sent = [0]
    lock = threading.Lock()

    def one(job: tuple[Path, int, int, str]) -> int:
        path, off, ln, sha = job
        with path.open("rb") as fh:
            fh.seek(off)
            data = fh.read(ln)
        if len(data) != ln or hashlib.sha256(data).hexdigest() != sha:
            raise ChunkError(f"{path} changed since the scan (chunk {sha[:12]})")
        if codec == "zlib" and ln:
            packed = zlib.compress(data, 6)
            if len(packed) < 0.95 * ln:
                data = packed
        _put_from(urls[sha], data)
        with lock:
            sent[0] += len(data)
        return ln

    got, errors = _run_pool(jobs, one, streams, total, "push")
    if errors:
        print(f"PUSH_FAILED {len(errors)} chunk(s): {errors[:3]}", flush=True)
        raise SystemExit(2)
    dt = time.monotonic() - t0
    return {
        "chunks": len(jobs),
        "bytes": got,
        "sent_bytes": sent[0],
        "seconds": round(dt, 1),
        "mb_s": round(got / 1e6 / max(dt, 1e-6), 1),
        "streams": streams,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--root", required=True)
    s.add_argument("--include", nargs="+", required=True)
    s.add_argument("--exclude", nargs="*", default=[])
    s.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK)
    s.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("push")
    p.add_argument("--root", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--streams", type=int, default=16)
    p.add_argument("--codec", choices=["", "zlib"], default="")
    f = sub.add_parser("fetch")
    f.add_argument("--dest", required=True)
    f.add_argument("--spec", required=True)
    f.add_argument("--streams", type=int, default=32)
    f.add_argument("--first", nargs="*", default=[], help="paths/prefixes to fetch before the rest")
    f.add_argument("--sync", action="store_true", help="fdatasync every chunk (bounded dirty cache)")
    a = ap.parse_args(argv)
    if a.cmd == "scan":
        man = scan(Path(a.root), a.include, a.exclude, a.chunk_size, a.workers)
        json.dump(man, sys.stdout)
        sys.stdout.write("\n")
        return 0
    spec = json.loads(Path(a.spec).read_text())
    res = (
        push(Path(a.root), spec, a.streams, a.codec)
        if a.cmd == "push"
        else fetch(Path(a.dest), spec, a.streams, a.first, a.sync)
    )
    print("ASSETS_DONE " + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
