"""Validator host health check (what `livecam-status` prints): code imports, `.env` keys and mode, CV assets,
system binaries, the three buckets reachable, the service user's pod SSH key, our Lium pods, validator timers.

  python -m livecam.validator.health [--short | --json]

Exit code 1 when a required check fails: keys missing, imports broken, storage unreachable, no CV assets.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

APP_DIR = Path(os.environ.get("LIVECAM_APP_DIR", Path(__file__).resolve().parents[2]))
REQUIRED_KEYS = (
    "VENICE_API_KEY",
    "ELEVENLABS_API_KEY",
    "LIUM_API_KEY",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
)
OUR_POD_PREFIXES = ("livecam-eval", "livecam-sim")
TIMERS = ("livecam-chainloop.timer", "livecam-guard.timer", "livecam-follow.timer", "livecam-signer.timer")


def check() -> dict[str, Any]:
    out: dict[str, Any] = {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ok": True, "checks": {}}

    def put(name: str, ok: bool, detail: Any, required: bool = True) -> None:
        out["checks"][name] = {"ok": ok, "detail": detail}
        if required and not ok:
            out["ok"] = False

    env = APP_DIR / ".env"
    keys: set[str] = set()
    if env.is_file():
        keys = {
            ln.split("=", 1)[0].strip()
            for ln in env.read_text().splitlines()
            if "=" in ln and not ln.lstrip().startswith("#") and ln.split("=", 1)[1].strip()
        }
        mode = oct(env.stat().st_mode & 0o777)
        put("env_file", mode == "0o600", f"mode {mode}")
    else:
        put("env_file", False, "missing")
    missing = [k for k in REQUIRED_KEYS if k not in keys]
    put("env_keys", not missing, "all present" if not missing else f"missing {missing}")

    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        import pyiqa  # noqa: F401
        import torch

        put("imports", True, f"torch {torch.__version__}")
    except Exception as exc:  # noqa: BLE001 - report, never raise
        put("imports", False, repr(exc)[:200])

    try:
        from livecam.metrics.assets import resolve_cv_assets

        assets = resolve_cv_assets()
        miss = assets.missing()
        hint = f"missing {miss} (scripts/fetch-cv-assets.sh)"
        put("cv_assets", not miss, str(assets.root) if not miss else hint)
    except Exception as exc:  # noqa: BLE001
        put("cv_assets", False, repr(exc)[:200])

    for b in ("ffmpeg", "ffprobe", "rsync", "ssh"):
        if not shutil.which(b):
            put(f"bin_{b}", False, "not on PATH")

    try:
        from livecam.common.config import load_settings
        from livecam.storage.store import make_object_store

        s = load_settings()
        res = {}
        for kind in ("artifacts", "public", "archive"):
            t0 = time.monotonic()
            make_object_store(s, bucket_kind=kind).list_prefix("health-check-nonexistent/")
            res[kind] = f"{(time.monotonic() - t0) * 1000:.0f} ms"
        put("storage", True, res)
    except Exception as exc:  # noqa: BLE001
        put("storage", False, repr(exc)[:200])

    try:
        from livecam.common.config import load_settings
        from livecam.nodes.lium import LiumClient

        with LiumClient(load_settings().lium_api_key.get_secret_value()) as lc:
            pods = [p for p in lc.list_pods() if p.name.startswith(OUR_POD_PREFIXES)]
        rows = [f"{p.name} {p.gpu_count}x{p.gpu_type} {p.status}" for p in pods]
        put("lium_pods", True, rows, required=False)
    except Exception as exc:  # noqa: BLE001
        put("lium_pods", False, repr(exc)[:200], required=False)

    key = Path(os.path.expanduser("~")) / ".ssh" / "id_ed25519.pub"
    put("pod_ssh_key", key.is_file(), str(key))

    if shutil.which("systemctl"):
        states = {}
        for t in TIMERS:
            r = subprocess.run(["systemctl", "is-active", t], capture_output=True, text=True, check=False)
            states[t] = r.stdout.strip() or "unknown"
        put("timers", True, states, required=False)

    state = APP_DIR / "sim" / "runs" / "campaign-state.json"  # internal test campaigns only
    if state.is_file():
        put("campaign", True, json.loads(state.read_text()), required=False)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = check()
    if a.json:
        print(json.dumps(r, indent=1, default=str))
    elif a.short:
        bad = [k for k, v in r["checks"].items() if not v["ok"]]
        pods = r["checks"].get("lium_pods", {}).get("detail")
        timers = r["checks"].get("timers", {}).get("detail") or {}
        active = [t.split(".")[0].removeprefix("livecam-") for t, st in timers.items() if st == "active"]
        n_pods = len(pods) if isinstance(pods, list) else "?"
        status = "OK" if r["ok"] else "UNHEALTHY"
        print(f"{status} failed={bad} pods={n_pods} timers={','.join(active) or '-'}")
    else:
        for k, v in r["checks"].items():
            d = v["detail"]
            shown = d if not isinstance(d, (dict, list)) else json.dumps(d, default=str)[:300]
            print(f"  {'ok ' if v['ok'] else 'BAD'} {k:16s} {shown}")
        print(f"  overall: {'OK' if r['ok'] else 'UNHEALTHY'}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
