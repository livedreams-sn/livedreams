"""Test one model exactly like a window does, without touching production (`livecam window test-model`).

The model comes from a Hugging Face repository (pinned revision) or a local directory. It goes through the
same steps as a miner's commitment: adapter checks, a rented node that fits it, the sandbox, the calls, the
analysis, the judge and the launch policy. What differs: its own state directory, spend ledger, pod names and
publish namespace, `-dev` buckets, and every call is recorded even when the model fails the screening.

The run directory keeps `config.json` (enough to clean up after a crash: `cleanup_test`), `summary.json`,
`summary.md` and `videos/<tape>.mp4`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from livecam.miner.adapter_repo import (
    AdapterError,
    HuggingFaceRepoFiles,
    adapter_advice,
    fetch_adapter,
    files_not_fetched,
    lint_adapter,
    read_local_adapter,
)

DEV_SUFFIX = "-dev"
NAMESPACE = "modeltest"
REQUEST_DONE = 6.0  # judge score from which a request counts (livecam.scoring.inputs)
_REPO = re.compile(r"^(?:https://huggingface\.co/)?([\w.-]+/[\w.-]+?)(?:(?:@|/tree/)([\w.-]+))?/?$")


@dataclass
class ModelSource:
    name: str
    directory: Path
    origin: str
    model: dict[str, Any]
    problems: list[str] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)


class ModelTestError(Exception):
    """The test cannot start as asked (budget, calls): nothing was rented."""


def safe_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:28] or "model"


def load_model(source: str, dest_root: Path, *, name: str | None = None) -> ModelSource:
    """Fetch the adapter files (never weights, nothing is executed) and check them like a commitment."""
    local = Path(source).expanduser()
    if local.is_dir():
        name = safe_name(name or local.resolve().name)
        files, origin = read_local_adapter(local), str(local.resolve())
        dest = _fresh(dest_root / name)
        for path, data in files.items():
            (dest / path).parent.mkdir(parents=True, exist_ok=True)
            (dest / path).write_bytes(data)
    else:
        m = _REPO.match(source)
        if m is None:
            raise AdapterError(f"{source!r} is neither a directory nor <owner>/<repo>[@<revision>]")
        repo, revision = m.group(1), m.group(2)
        if revision is None or not re.fullmatch(r"[0-9a-f]{40}", revision):
            from huggingface_hub import HfApi

            revision = str(HfApi().model_info(repo, revision=revision).sha)
        name = safe_name(name or repo.split("/")[1])
        dest, origin = _fresh(dest_root / name), f"{repo}@{revision}"
        files = fetch_adapter(HuggingFaceRepoFiles(), repo, revision, dest).files
    advice = adapter_advice(files)
    if local.is_dir() and (lost := files_not_fetched(local)):
        names = ", ".join(lost[:8])
        advice.append(f"validators do not fetch these files, download them in setup.sh: {names}")
    problems = lint_adapter(files)
    try:
        model = json.loads(files.get("model.json", b"{}"))
    except ValueError:
        model = {}
    return ModelSource(name, dest, origin, model, problems, advice)


def _fresh(d: Path) -> Path:
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d


def dev_buckets(env: Mapping[str, str]) -> dict[str, str]:
    """The `-dev` twin of every configured bucket: a test never writes to a production one."""
    out = {}
    for key in ("R2_BUCKET_ARTIFACTS", "R2_BUCKET_PUBLIC", "R2_BUCKET_ARCHIVE"):
        if name := env.get(key, ""):
            out[key] = name if name.endswith(DEV_SUFFIX) else name + DEV_SUFFIX
    return out


def test_config(
    src: ModelSource,
    *,
    tapes: Path,
    root: Path,
    window_id: int,
    budget_usd: float,
    store: str,
    judge: str,
    nodes: Sequence[str] = (),
) -> dict[str, Any]:
    """The `WindowRunConfig` of the test. All state files live under `root`."""
    from livecam.scoring.policy import policy_for_new_models

    state = root / "state"
    return {
        "name": f"w{window_id}",
        "window_id": window_id,
        "tapes": str(tapes),
        "runs_root": str(root / "runs"),
        "models_root": str(src.directory.parent),
        "store": store,
        "judge": judge,
        "evaluator": "lium",
        "namespace": f"{NAMESPACE}-{src.name}",
        "policy": {
            "base": policy_for_new_models().version,
            "suffix": "modeltest",
            "overrides": {  # record and score every call, also of a model that fails the screening
                "gates.screen_min_clean_session_share": 0.0,
                "eligibility.screen_min_non_action_quality": 0.0,
                "eligibility.idle_stop_calls": None,
            },
        },
        "daily_budget_usd": budget_usd,
        "lium": {
            "pod_prefix": f"livecam-test-{src.name}",
            "daily_cap_usd": budget_usd,
            "only_nodes": list(nodes),
            "ledger_path": str(state / "spend.sqlite"),
            "heartbeat_path": str(state / "validator.heartbeat"),
            "latch_path": str(state / "watchdog.latch"),
            "artifact_failures_path": str(state / "artifact_failures.json"),
            "node_probe": {"slow_nodes_path": str(state / "slow_nodes.json")},
        },
        "candidates": [
            {
                "name": src.name,
                "model": src.directory.name,
                "gpu_model": str(src.model.get("gpu_type", "RTX 5090")),
                "gpu_count": int(src.model.get("gpu_count", 1)),
            }
        ],
    }


def free_nodes(model_dir: Path) -> list[dict[str, Any]]:
    """Nodes on Lium right now that this adapter could be rented on, best first (nothing is rented)."""
    from livecam.common.config import load_settings
    from livecam.nodes.lium import LiumClient, RentSpec
    from livecam.nodes.remote_eval import MinerAdapter, listed_ram_gb, rank_listed_nodes

    a = MinerAdapter.from_dir(model_dir)
    with LiumClient(load_settings().lium_api_key.get_secret_value()) as client:
        rows = client.list_executors()
    out = []
    for count in a.rent_counts():
        spec = RentSpec(
            gpu_type=a.gpu_type, gpu_count=count, max_price_per_gpu_hour=a.max_price_per_gpu_hour,
            country=a.country, min_disk_gb=a.min_disk_gb, min_ram_gb=a.min_ram_gb,
        )  # fmt: skip
        ranked = rank_listed_nodes(
            rows, spec, exclude=frozenset(), avoid_drivers=frozenset(), min_mbytes_s=25.0,
            min_vcpus=8.0, min_cuda=None, want_ram_gb=a.ram_floor_gb(), cpu_flags=a.cpu_flags,
        )  # fmt: skip
        for ex, misfits in ranked:
            ram = listed_ram_gb(ex, count)
            out.append(
                {
                    "node": str(ex["id"])[:8],
                    "gpus": count,
                    "usd_per_h": round(float(ex["price_per_gpu"]) * count, 2),
                    "ram_gb": None if ram is None else round(ram),
                    "misfits": misfits,
                }
            )
    return out


def cleanup_test(root: Path) -> list[dict[str, Any]]:
    """Terminate the pods of this test (also after a crash or a kill) and settle its ledger."""
    from dataclasses import asdict

    from livecam.common.config import load_settings
    from livecam.nodes.ledger import SpendLedger
    from livecam.nodes.lium import LiumClient
    from livecam.nodes.reaper import reap_pods

    path = root / "config.json"
    if not path.is_file():
        return []  # stopped before anything was rented
    cfg = json.loads(path.read_text(encoding="utf-8"))
    ledger = SpendLedger(
        Path(cfg["lium"]["ledger_path"]), daily_cap_usd=cfg["daily_budget_usd"], reconcile_on_open=False
    )
    prefix = f"{cfg['lium']['pod_prefix']}-{cfg['name']}-"
    with LiumClient(load_settings().lium_api_key.get_secret_value()) as client:
        acts = reap_pods(client, prefix=prefix, max_age_h=0, dry_run=False, ledger=ledger, kill_all=True)
    ledger.reconcile()
    return [asdict(a) for a in acts]


# ------------------------------------------------------------------------------------- the report


def session_row(s: Mapping[str, Any]) -> dict[str, Any]:
    scores = [v for v in (s.get("directive_scores") or {}).values() if v is not None]
    return {
        "tape": s["tape_id"],
        "phase": s.get("phase"),
        "clean": s.get("status") == "ok" and not s.get("failed_gates") and not s.get("error"),
        "failed_gates": list(s.get("failed_gates") or []),
        "error": str(s.get("error") or "")[:300],
        "requests_done": sum(v >= REQUEST_DONE for v in scores),
        "requests": len(scores),
        "unique_fps": s.get("unique_fps"),
        "av_lag_ms": s.get("av_lag_ms"),
        "live_start_ms": s.get("live_start_ms"),
        "face_quality": s.get("face_quality_rel"),
    }


def summarize_card(card: Mapping[str, Any]) -> dict[str, Any]:
    rows = [session_row(s) for s in card.get("sessions") or []]
    setup = card.get("setup") or {}
    return {
        "outcome": card.get("outcome"),
        "reason": card.get("outcome_reason"),
        "clean_calls": sum(r["clean"] for r in rows),
        "calls": len(rows),
        "requests_done": sum(r["requests_done"] for r in rows),
        "requests": sum(r["requests"] for r in rows),
        "rank_value": card.get("rank_value"),
        "usd_per_h": setup.get("cost_per_stream_usd_hr"),
        "what_to_fix": list(card.get("what_to_fix") or []),
        "sessions": rows,
    }


def summary_markdown(src_name: str, origin: str, s: Mapping[str, Any]) -> str:
    def num(v: Any, digits: int = 1, scale: float = 1.0) -> str:
        return "—" if v is None else f"{float(v) / scale:.{digits}f}"

    lines = [
        f"# Test of {src_name}",
        "",
        f"- Source: `{origin}`",
        f"- Outcome: **{s.get('outcome')}** — {s.get('reason') or 'no remarks'}",
        f"- Clean calls: {s.get('clean_calls')} of {s.get('calls')}; requests done: "
        f"{s.get('requests_done')} of {s.get('requests')}; cost: ${num(s.get('usd_per_h'), 2)} per hour",
        "",
        "| Call | Clean | Requests | New frames/s | Lag, s | Start, s | Face | Failed checks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['tape']} | {'yes' if r['clean'] else 'no'} | {r['requests_done']}/{r['requests']} | "
        f"{num(r['unique_fps'])} | {num(r['av_lag_ms'], 1, 1000)} | {num(r['live_start_ms'], 1, 1000)} | "
        f"{num(r['face_quality'], 2)} | {', '.join(r['failed_gates']) or r['error'] or '—'} |"
        for r in s.get("sessions") or []
    ]
    if s.get("what_to_fix"):
        lines += ["", "## What to fix", "", *(f"- {x}" for x in s["what_to_fix"])]
    return "\n".join(lines) + "\n"


def collect_videos(work: Path, out: Path) -> list[str]:
    """`videos/<tape>.mp4` for every recorded call (hard links: no second copy on the disk)."""
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for mp4 in sorted(work.glob("pods/*/pod_out/replay/*/recording.mp4")):
        dest = out / f"{mp4.parent.name}.mp4"
        dest.unlink(missing_ok=True)
        try:
            os.link(mp4, dest)
        except OSError:
            shutil.copy2(mp4, dest)
        names.append(dest.name)
    return names


def node_problems(work: Path) -> list[dict[str, Any]]:
    """Why nodes were replaced or the model never ran, from the per-pod failure files."""
    out: list[dict[str, Any]] = []
    for f in sorted(work.glob("pods/*/node_failures.json")):
        out += json.loads(f.read_text(encoding="utf-8"))
    return out


def run_model_test(
    source: str,
    *,
    tapes: Path,
    root: Path,
    name: str | None = None,
    budget_usd: float = 25.0,
    store: str = "r2",
    judge: str = "v3",
    known_slow_nodes: Path | None = None,
    window_id: int | None = None,
    nodes: Sequence[str] = (),
) -> dict[str, Any]:
    """Fetch, check, run and report. Raises `AdapterError` when the adapter would be rejected at commit,
    `ModelTestError` when the test cannot start."""
    from livecam.nodes.remote_eval import MinerAdapter

    src = load_model(source, _fresh(root / "models"), name=name)
    if src.problems:
        raise AdapterError("; ".join(src.problems))
    if (need := MinerAdapter.from_dir(src.directory).reserve_usd(pinned=bool(nodes))) > budget_usd:
        raise ModelTestError(f"one run may cost up to ${need:.2f} (its time limits): raise --budget-usd")
    if 2 * need > budget_usd:  # each run reserves its worst case, so a repeat may be refused
        src.advice.append(
            f"--budget-usd {budget_usd:g} may not cover a repeat on another machine: {2 * need:.0f} does"
        )
    if not list(tapes.glob("*/tape.json")):
        raise ModelTestError(f"no test calls in {tapes} (livecam tapes generate, or --tapes)")
    os.environ.update(dev_buckets(os.environ))
    os.environ["LIVECAM_STATE_DIR"] = str(root / "state")
    (root / "state").mkdir(parents=True, exist_ok=True)
    (root / "runs").mkdir(exist_ok=True)
    if known_slow_nodes is not None and known_slow_nodes.is_file():
        shutil.copy2(known_slow_nodes, root / "state" / "slow_nodes.json")

    from livecam.common.config import load_settings
    from livecam.obs.logger import ObsLogger
    from livecam.scheduler.window_config import WindowRunConfig, run_window_from_config
    from livecam.storage.store import make_object_store

    wid = window_id or 900_000 + int(time.time() // 60) % 100_000
    cfg = test_config(
        src,
        tapes=tapes,
        root=root,
        window_id=wid,
        budget_usd=budget_usd,
        store=store,
        judge=judge,
        nodes=nodes,
    )
    (root / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    settings, work = load_settings(), root / "window"
    logger = ObsLogger(log_file=root / "window.jsonl", known_secrets=settings.secret_values())
    result = run_window_from_config(WindowRunConfig.model_validate(cfg), out_dir=work, logger=logger)
    card: dict[str, Any] = {}
    if store == "r2":
        public = make_object_store(settings, bucket_kind="public", backend_override="r2")
        keys = public.list_prefix(f"{cfg['namespace']}/windows/{wid}/report_cards/")
        if key := next((k for k in keys if k.endswith(".json")), None):
            card = json.loads(public.get_bytes(key))
            (root / "report_card.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    summary = {
        "name": src.name,
        "source": src.origin,
        "window_outcome": result.bundle.outcome,
        **summarize_card(card),
        "advice": src.advice,
        "node_problems": node_problems(work),
        "videos": collect_videos(work, root / "videos"),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (root / "summary.md").write_text(summary_markdown(src.name, src.origin, summary), encoding="utf-8")
    return summary
