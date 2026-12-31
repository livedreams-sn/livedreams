"""`livecam miner …`: check an adapter, then commit its pinned Hugging Face revision on chain.

  livecam miner pack ./my-adapter        # lint + the manifest hash validators will compute
  livecam miner commit --hf-repo me/my-livecam --revision <40-hex> --wallet w --hotkey h --network finney
                                         # dry run (plan); add --execute to submit
One artifact per hotkey, forever: a second commitment from the same hotkey is ignored by validators. To
submit a new model, register a new hotkey.
"""

from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError

from livecam.common.hashing import canonical_json

miner_app = typer.Typer(
    help="Miner tools: adapter contract check and on-chain commitment.", no_args_is_help=True
)


NO_HOTKEY = 'model.json needs "hotkey", the SS58 address you commit from (without it you are last in line)'


def _echo(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


@miner_app.command("pack")
def pack_cmd(
    directory: Annotated[Path, typer.Argument(help="Local adapter directory (repository root).")],
) -> None:
    """Lint the adapter and print the manifest hash validators will recompute from your repository."""
    from livecam.miner.adapter_repo import (
        AdapterError,
        adapter_advice,
        adapter_manifest,
        declared_hotkey,
        files_not_fetched,
        lint_adapter,
        manifest_sha256,
        read_local_adapter,
    )

    if not directory.is_dir():
        typer.echo(f"Error: adapter directory not found: {directory}", err=True)
        raise typer.Exit(code=2)
    try:
        files = read_local_adapter(directory)
    except AdapterError as exc:
        _echo({"ok": False, "problems": [str(exc)]})
        raise typer.Exit(code=1) from exc
    problems = lint_adapter(files)
    if not declared_hotkey(files.get("model.json")):
        problems.append(NO_HOTKEY)
    manifest = adapter_manifest(files)
    _echo(
        {
            "files": sorted(files),
            "manifest_sha256": manifest_sha256(manifest),
            "ok": not problems,
            "problems": problems,
            "advice": adapter_advice(files),
            "not_fetched": files_not_fetched(directory),
            "note": "validators do not fetch the files in not_fetched (weights, media, over 10 MB): download "
            "them in setup.sh",
        }
    )
    if problems:
        raise typer.Exit(code=1)


@miner_app.command("commit")
def commit_cmd(
    hf_repo: Annotated[str, typer.Option("--hf-repo", help="Public Hugging Face repo, e.g. me/my-livecam")],
    revision: Annotated[str, typer.Option("--revision", help="The 40-hex commit of that repo to evaluate")],
    wallet: Annotated[str, typer.Option("--wallet")],
    hotkey: Annotated[str, typer.Option("--hotkey")],
    network: Annotated[str, typer.Option("--network")] = "finney",
    netuid: Annotated[int, typer.Option("--netuid")] = 136,
    n_streams: Annotated[int, typer.Option("--n-streams", help="Concurrent sessions claimed per node")] = 1,
    gpu_model: Annotated[str, typer.Option("--gpu-model")] = "RTX 5090",
    wallet_path: Annotated[str | None, typer.Option("--wallet-path")] = None,
    execute: Annotated[bool, typer.Option("--execute", help="Submit (default: plan only)")] = False,
) -> None:
    """Fetch the adapter files of the pinned revision exactly as a validator does, lint them, and commit."""
    import bittensor as bt

    from livecam.chain.commit import submit_artifact_commit
    from livecam.common.schemas import ChainCommitV2, GpuSetup
    from livecam.miner.adapter_repo import (
        AdapterError,
        HuggingFaceRepoFiles,
        artifact_hash_for,
        declared_hotkey,
        fetch_adapter,
        lint_adapter,
    )

    with tempfile.TemporaryDirectory() as tmp:
        try:
            fetched = fetch_adapter(HuggingFaceRepoFiles(), hf_repo, revision, Path(tmp) / "adapter")
        except AdapterError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    cfg = json.loads(fetched.files["model.json"]) if "model.json" in fetched.files else {}
    gpu_count = int(cfg.get("gpu_count", 1))
    kwargs: dict[str, Any] = {"name": wallet, "hotkey": hotkey}
    if wallet_path:
        kwargs["path"] = wallet_path
    w = bt.Wallet(**kwargs)
    ss58 = str(w.hotkey.ss58_address)
    problems = lint_adapter(fetched.files, declared_gpu_count=gpu_count, hotkey=ss58)
    if not declared_hotkey(fetched.files.get("model.json")):
        problems.append(f"{NO_HOTKEY}: {ss58}")
    if problems:
        _echo({"ok": False, "problems": problems})
        raise typer.Exit(code=1)
    unsigned = {
        "hf_repo": hf_repo,
        "hf_revision": revision,
        "manifest_sha256": fetched.manifest_sha256,
        "gpu_count": gpu_count,
        "n_streams": n_streams,
    }
    # base64, not hex: the chain limits a commitment to 512 bytes and the repository name has to fit too
    sig = base64.b64encode(w.hotkey.sign(canonical_json(unsigned))).decode()
    try:
        commit = ChainCommitV2(
            hf_repo=hf_repo,
            hf_revision=revision,
            manifest_sha256=fetched.manifest_sha256,
            artifact_hash=artifact_hash_for(hf_repo, revision, fetched.manifest_sha256),
            setup=GpuSetup(gpu_model=gpu_model, gpu_count=gpu_count),
            payload_sig=sig,
            n_streams=n_streams,
        )
    except ValidationError as exc:
        why = "; ".join(str(e["msg"]) for e in exc.errors())
        typer.echo(
            f"Error: the commitment is not valid: {why}. If it is too large, use a shorter Hugging Face "
            f"repository name (this one: {len(hf_repo)} characters).",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    with bt.Subtensor(network) as sub:
        res = submit_artifact_commit(sub, w, netuid=netuid, commit=commit, dry_run=not execute)
    _echo(
        {
            "commit": json.loads(commit.to_chain_bytes()),
            "payload_bytes": res.payload_bytes,
            "planned_ok": res.planned_ok,
            "executed": res.executed,
            "success": res.success,
            "tx_hash": res.tx_hash,
            "reason": res.reason,
            "warning": "one artifact per hotkey forever: a second commitment from this hotkey is ignored",
        }
    )
    if not res.success:
        raise typer.Exit(code=1)
