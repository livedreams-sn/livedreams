"""`livecam validator ...`: manifest, follower mode, primary bundle anchoring.

    livecam validator manifest [--check] [--stack] [--env] [--json]
    livecam validator follow --primary-hotkey <ss58> [--bundle-url URL] [--execute] [--interval-s 1200]
    livecam validator head --hotkey <ss58>
    livecam validator commit-bundle --window-id N [--execute] [--proxy-for <validator ss58>]

Everything chain-related is a dry run unless `--execute` is given (finney writes only on an explicit request).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

validator_app = typer.Typer(
    help="Validator setup: model manifest, follower (auditor) mode, primary bundle anchoring.",
    no_args_is_help=True,
)

DEFAULT_STATE_DIR = Path.home() / ".livecam"


def _echo(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _network(network: str | None) -> str:
    from livecam.common.config import load_settings

    settings = load_settings()
    return network or settings.chain_endpoint or settings.network


def _wallet(name: str, hotkey: str, path: str | None) -> Any:
    import bittensor as bt

    kwargs: dict[str, Any] = {"name": name, "hotkey": hotkey}
    if path:
        kwargs["path"] = path
    return bt.Wallet(**kwargs)


@validator_app.command("manifest")
def manifest_cmd(
    path: Annotated[Path | None, typer.Option("--path", help="Manifest file (default: packaged).")] = None,
    check: Annotated[
        bool, typer.Option("--check", help="Compare with the code defaults; exit 1 on drift.")
    ] = False,
    env: Annotated[bool, typer.Option("--env", help="Show which key/endpoint variables are set.")] = False,
    stack: Annotated[
        bool,
        typer.Option(
            "--stack", help="Full validators: check the installed scoring stack and CV asset hashes (exit 1)."
        ),
    ] = False,
    full: Annotated[bool, typer.Option("--json", help="Print the whole manifest.")] = False,
) -> None:
    """Every model, version, precision and component a full validator needs (models, not providers)."""
    from livecam.validator.manifest import (
        check_against_code,
        check_stack,
        env_status,
        load_manifest,
        manifest_path,
        summary_rows,
    )

    m = load_manifest(path)
    if full:
        _echo(m.model_dump(mode="json"))
        return
    out: dict[str, Any] = {
        "manifest": str(manifest_path(path)),
        "manifest_sha256": m.sha256(),
        "policy": {"version": m.policy.version, "sha256": m.policy.sha256},
        "models": summary_rows(m),
        "cv_models": [{"name": a.name, "file": a.file, "sha256": a.sha256} for a in m.cv_models.assets],
        "node_probe": {
            "version": m.node_probe.probe_version,
            "min_ratio": m.node_probe.min_ratio,
            "reference": m.node_probe.reference,
            "net_floors": m.node_probe.net_floors,
            "cpu_floors": m.node_probe.cpu_floors,
        },
        "storage": m.storage.get("requirement"),
        "compute": m.compute.get("requirement"),
    }
    problems: list[str] = []
    if check:
        problems = check_against_code(m)
        out["code_check"] = {"ok": not problems, "problems": problems}
    if stack:
        stack_problems = check_stack(m)
        out["stack_check"] = {"ok": not stack_problems, "problems": stack_problems}
        problems = problems + stack_problems
    if env:
        out["env"] = env_status(m)
    _echo(out)
    if problems:
        raise typer.Exit(code=1)


@validator_app.command("head")
def head_cmd(
    hotkey: Annotated[str, typer.Option("--hotkey", envvar="LIVECAM_PRIMARY_HOTKEY", help="Validator SS58.")],
    network: Annotated[str | None, typer.Option("--network")] = None,
    netuid: Annotated[int, typer.Option("--netuid", envvar="LIVECAM_NETUID")] = 136,
    backend: Annotated[Literal["legacy", "channel"], typer.Option("--backend")] = "legacy",
) -> None:
    """Read a validator's on-chain bundle anchor (read-only)."""
    import bittensor as bt

    from livecam.chain.bundle_commit import SubtensorCommitmentReader, read_bundle_commitment

    with bt.Subtensor(_network(network)) as sub:
        c = read_bundle_commitment(SubtensorCommitmentReader(sub, backend=backend), netuid, hotkey)
    _echo(asdict(c) if c is not None else {"commitment": None})


@validator_app.command("follow")
def follow_cmd(
    primary_hotkey: Annotated[
        str | None,
        typer.Option(
            "--primary-hotkey",
            envvar="LIVECAM_PRIMARY_HOTKEY",
            help="Primary validator SS58 (default: the manifest's follower.primary_hotkey).",
        ),
    ] = None,
    bundle_url: Annotated[
        str,
        typer.Option(
            "--bundle-url",
            envvar="LIVECAM_BUNDLE_BASE_URL",
            help="Public base URL (or local mirror dir) of the primary's windows/<id>/ files.",
        ),
    ] = "https://arena.livedreams.ai",
    namespace: Annotated[str | None, typer.Option("--namespace", help="Non-production namespace.")] = None,
    network: Annotated[str | None, typer.Option("--network")] = None,
    netuid: Annotated[int, typer.Option("--netuid", envvar="LIVECAM_NETUID")] = 136,
    backend: Annotated[Literal["legacy", "channel"], typer.Option("--backend")] = "legacy",
    wallet_name: Annotated[str, typer.Option("--wallet", envvar="BT_WALLET")] = "default",
    wallet_hotkey: Annotated[str, typer.Option("--hotkey", envvar="BT_WALLET_HOTKEY")] = "default",
    wallet_path: Annotated[str | None, typer.Option("--wallet-path", envvar="BT_WALLET_PATH")] = None,
    validator_hotkey: Annotated[
        str | None, typer.Option("--validator-hotkey", help="Our weight-row owner SS58 (proxied validator).")
    ] = None,
    proxy_for: Annotated[str | None, typer.Option("--proxy-for", envvar="LIVECAM_PROXY_FOR")] = None,
    proxy_type: Annotated[str | None, typer.Option("--proxy-type")] = None,
    owner_hotkey: Annotated[list[str] | None, typer.Option("--owner-hotkey")] = None,
    version_key: Annotated[int | None, typer.Option("--version-key")] = None,
    manifest: Annotated[
        Path | None, typer.Option("--manifest", help="Manifest (accepted policy hashes).")
    ] = None,
    state_dir: Annotated[Path, typer.Option("--state-dir", envvar="LIVECAM_FOLLOWER_STATE_DIR")] = (
        DEFAULT_STATE_DIR / "follower"
    ),
    execute: Annotated[
        bool,
        typer.Option(
            "--execute",
            envvar="LIVECAM_FOLLOW_EXECUTE",
            help="Send real weight extrinsics (default: dry run).",
        ),
    ] = False,
    verify_only: Annotated[
        bool, typer.Option("--verify-only", help="Verify the head; no wallet, no weights.")
    ] = False,
    interval_s: Annotated[
        float, typer.Option("--interval-s", help="Repeat every N seconds (0 = once).")
    ] = 0.0,
    timeout: Annotated[float, typer.Option("--timeout", help="Hard timeout per pass (s).")] = 600.0,
    max_bundle_mb: Annotated[int, typer.Option("--max-bundle-mb")] = 512,
) -> None:
    """Follower (auditor) validator: verify the primary's bundle on CPU, set own weights, fail closed."""
    import bittensor as bt

    from livecam.chain.bundle_commit import SubtensorCommitmentReader
    from livecam.chain.weights_cmd import WeightSetterConfig, WriterLocked, exclusive_lock, hard_timeout
    from livecam.scoring.policy import SN136_BURN_HOTKEY
    from livecam.validator.follow import FollowerConfig, HttpFetcher, evaluate_head, follow_once
    from livecam.validator.manifest import load_manifest

    m = load_manifest(manifest)
    primary = primary_hotkey or str(m.follower.get("primary_hotkey") or "")
    if not primary:
        raise typer.BadParameter("no primary hotkey: pass --primary-hotkey or set LIVECAM_PRIMARY_HOTKEY")
    cfg = FollowerConfig(
        netuid=netuid,
        primary_hotkey=primary,
        accepted_policy_sha256=tuple(m.policy.accepted_sha256),
        state_dir=state_dir,
        namespace=namespace,
    )
    fetch = HttpFetcher(bundle_url, max_bytes=max_bundle_mb * 1024 * 1024)
    net = _network(network)
    wallet: Any = None if verify_only else _wallet(wallet_name, wallet_hotkey, wallet_path)
    lock = state_dir / "follower.lock"
    exit_code = 0
    while True:
        try:
            with exclusive_lock(lock), hard_timeout(timeout), bt.Subtensor(net) as sub:
                reader = SubtensorCommitmentReader(sub, backend=backend)
                if verify_only:
                    from livecam.validator.follow import chain_block_hash, load_follower_state

                    decision = evaluate_head(
                        reader, fetch, cfg, state=load_follower_state(cfg.state_path),
                        block_hash=chain_block_hash(sub),
                    )  # fmt: skip
                    _echo({"decision": decision.to_dict(), "weights_action": "verify_only"})
                    exit_code = 0 if decision.verified else 2
                else:
                    row_owner = validator_hotkey or proxy_for or str(wallet.hotkey.ss58_address)
                    setter_cfg = WeightSetterConfig(
                        netuid=netuid,
                        validator_hotkey=row_owner,
                        burn_hotkey=SN136_BURN_HOTKEY,
                        owner_hotkeys=tuple(owner_hotkey or ()),
                        local_version_key=version_key,
                        dry_run=not execute,
                        state_path=state_dir / "weights_state.json",
                        proxy_for=proxy_for,
                        proxy_type=proxy_type,
                    )
                    out = follow_once(sub, wallet, reader=reader, fetch=fetch, cfg=cfg, setter_cfg=setter_cfg)
                    _echo(out.to_dict())
                    exit_code = 1 if out.weights_action == "failed" else 0
        except WriterLocked as exc:
            _echo({"action": "locked", "reason": str(exc)})
            exit_code = 3
        except TimeoutError as exc:
            _echo({"action": "timeout", "reason": str(exc)})
            exit_code = 4
        except Exception as exc:  # RPC down etc.: report and keep the loop alive
            _echo({"action": "error", "reason": f"{type(exc).__name__}: {exc}"[:500]})
            exit_code = 1
        if interval_s <= 0:
            break
        time.sleep(interval_s)
    if exit_code:
        raise typer.Exit(code=exit_code)


@validator_app.command("commit-bundle")
def commit_bundle_cmd(
    window_id: Annotated[int, typer.Option("--window-id", "-w")],
    namespace: Annotated[str | None, typer.Option("--namespace")] = None,
    store_backend: Annotated[Literal["local", "r2"] | None, typer.Option("--store")] = None,
    network: Annotated[str | None, typer.Option("--network")] = None,
    netuid: Annotated[int, typer.Option("--netuid", envvar="LIVECAM_NETUID")] = 136,
    backend: Annotated[Literal["legacy", "channel"], typer.Option("--backend")] = "legacy",
    wallet_name: Annotated[str, typer.Option("--wallet", envvar="BT_WALLET")] = "default",
    wallet_hotkey: Annotated[str, typer.Option("--hotkey", envvar="BT_WALLET_HOTKEY")] = "default",
    wallet_path: Annotated[str | None, typer.Option("--wallet-path", envvar="BT_WALLET_PATH")] = None,
    proxy_for: Annotated[
        str | None,
        typer.Option("--proxy-for", help="Validator hotkey when the wallet is its Validate proxy."),
    ] = None,
    signer: Annotated[Literal["hotkey", "coldkey"], typer.Option("--signer")] = "hotkey",
    state: Annotated[Path, typer.Option("--state")] = DEFAULT_STATE_DIR / "anchor_state.json",
    execute: Annotated[
        bool, typer.Option("--execute", help="Write the link and commit (default: dry run).")
    ] = False,
) -> None:
    """Primary side: anchor a published window bundle (bundle link + on-chain sha256 + previous hash)."""
    import bittensor as bt

    from livecam.chain.bundle_commit import SubtensorCommitmentReader
    from livecam.common.config import load_settings
    from livecam.storage.store import make_object_store
    from livecam.validator.primary import anchor_window

    settings = load_settings()
    store = make_object_store(settings, bucket_kind="public", backend_override=store_backend)
    wallet = _wallet(wallet_name, wallet_hotkey, wallet_path)
    owner = proxy_for or str(wallet.hotkey.ss58_address)
    with bt.Subtensor(_network(network)) as sub:
        res = anchor_window(
            store,
            sub,
            wallet,
            window_id=window_id,
            netuid=netuid,
            validator_hotkey=owner,
            reader=SubtensorCommitmentReader(sub, backend=backend),
            state_path=state,
            namespace=namespace,
            backend=backend,
            execute=execute,
            proxy_for=proxy_for,
            signer=signer,
        )
    _echo(res.to_dict())
    if res.action in ("refused", "failed"):
        raise typer.Exit(code=1)


@validator_app.command("sign")
def sign_cmd(
    validator_hotkey: Annotated[
        str, typer.Option("--validator-hotkey", envvar="LIVECAM_PRIMARY_HOTKEY", help="Our validator SS58.")
    ],
    window_id: Annotated[
        int | None, typer.Option("--window-id", "-w", help="Default: windows/latest.json of the bucket.")
    ] = None,
    namespace: Annotated[str | None, typer.Option("--namespace")] = None,
    network: Annotated[str | None, typer.Option("--network")] = None,
    netuid: Annotated[int, typer.Option("--netuid", envvar="LIVECAM_NETUID")] = 136,
    backend: Annotated[Literal["legacy", "channel"], typer.Option("--backend")] = "legacy",
    wallet_name: Annotated[str, typer.Option("--wallet", envvar="BT_WALLET")] = "default",
    wallet_hotkey: Annotated[str, typer.Option("--hotkey", envvar="BT_WALLET_HOTKEY")] = "default",
    wallet_path: Annotated[str | None, typer.Option("--wallet-path", envvar="BT_WALLET_PATH")] = None,
    bundle_url: Annotated[
        str,
        typer.Option(
            "--bundle-url", envvar="LIVECAM_BUNDLE_BASE_URL", help="HTTPS address of YOUR public bucket."
        ),
    ] = "",
    owner_hotkey: Annotated[list[str] | None, typer.Option("--owner-hotkey")] = None,
    manifest: Annotated[Path | None, typer.Option("--manifest")] = None,
    state_dir: Annotated[Path, typer.Option("--state-dir", envvar="LIVECAM_SIGNER_STATE_DIR")] = (
        DEFAULT_STATE_DIR / "signer"
    ),
    execute: Annotated[
        bool,
        typer.Option(
            "--execute", envvar="LIVECAM_SIGN_EXECUTE", help="Commit and set weights (default: dry run)."
        ),
    ] = False,
    timeout: Annotated[float, typer.Option("--timeout")] = 900.0,
) -> None:
    """The signer (a host with the ops key, never the evaluation server): anchor the newest published window
    and set our weights from its recomputation, both through the validator hotkey's `Validate` proxy. A signer
    holding the validator hotkey itself (the owner's machine) signs directly, without a proxy.

    It trusts nothing from the evaluation server: the bundle must recompute bit-for-bit from its audit inputs
    (`anchor_window`), and the weights are those of the recomputation (`follow_once`, fail closed)."""
    if not bundle_url.strip():
        raise typer.BadParameter("set LIVECAM_BUNDLE_BASE_URL to the HTTPS address of your own public bucket")
    import bittensor as bt

    from livecam.chain.bundle_commit import SubtensorCommitmentReader
    from livecam.chain.weights_cmd import WeightSetterConfig, WriterLocked, exclusive_lock, hard_timeout
    from livecam.common.config import load_settings
    from livecam.scheduler.chain_loop import latest_key
    from livecam.scoring.policy import SN136_BURN_HOTKEY
    from livecam.storage.store import make_object_store
    from livecam.validator.follow import FollowerConfig, HttpFetcher, follow_once
    from livecam.validator.manifest import load_manifest
    from livecam.validator.primary import anchor_window

    store = make_object_store(load_settings(), bucket_kind="public", backend_override="r2")
    if window_id is None:
        try:
            window_id = int(json.loads(store.get_bytes(latest_key(namespace)))["window_id"])
        except (FileNotFoundError, KeyError, ValueError) as exc:
            _echo({"action": "nothing_to_sign", "reason": f"no windows/latest.json: {exc}"})
            raise typer.Exit(code=0) from exc
    m = load_manifest(manifest)
    wallet = _wallet(wallet_name, wallet_hotkey, wallet_path)
    proxy_for, proxy_type = signer_route(str(wallet.hotkey.ss58_address), validator_hotkey)
    mode = "proxy" if proxy_for else "direct"
    out: dict[str, Any] = {"window_id": window_id, "execute": execute, "mode": mode}
    try:
        with (
            exclusive_lock(state_dir / "signer.lock"),
            hard_timeout(timeout),
            bt.Subtensor(_network(network)) as sub,
        ):
            reader = SubtensorCommitmentReader(sub, backend=backend)
            anchor = anchor_window(
                store, sub, wallet, window_id=window_id, netuid=netuid, validator_hotkey=validator_hotkey,
                reader=reader, state_path=state_dir / "anchor_state.json", namespace=namespace,
                backend=backend, execute=execute, proxy_for=proxy_for,
            )  # fmt: skip
            out["anchor"] = anchor.to_dict()
            cfg = FollowerConfig(
                netuid=netuid, primary_hotkey=validator_hotkey,
                accepted_policy_sha256=tuple(m.policy.accepted_sha256), state_dir=state_dir,
                namespace=namespace,
            )  # fmt: skip
            setter_cfg = WeightSetterConfig(
                netuid=netuid, validator_hotkey=validator_hotkey, burn_hotkey=SN136_BURN_HOTKEY,
                owner_hotkeys=tuple(owner_hotkey or ()), dry_run=not execute,
                state_path=state_dir / "weights_state.json", proxy_for=proxy_for, proxy_type=proxy_type,
            )  # fmt: skip
            if anchor.action == "dry_run":
                out["weights"] = "skipped: the anchor is a dry run, there is no on-chain head to verify yet"
            else:
                # also when the new window was refused: the on-chain head is then still the last good window
                # (or fails closed to our last vector), so our weights do not expire while we look into it
                fetch = HttpFetcher(bundle_url, max_bytes=512 * 1024 * 1024)
                res = follow_once(sub, wallet, reader=reader, fetch=fetch, cfg=cfg, setter_cfg=setter_cfg)
                out["weights"] = res.to_dict()
    except WriterLocked as exc:
        out["action"] = f"locked: {exc}"
    except TimeoutError as exc:
        out["action"] = f"timeout: {exc}"
    _echo(out)
    weights = out.get("weights")
    weights_failed = isinstance(weights, dict) and weights["weights_action"] == "failed"
    if "action" in out or out["anchor"]["action"] in ("refused", "failed") or weights_failed:
        raise typer.Exit(code=1)


def signer_route(signer_hotkey: str, validator_hotkey: str) -> tuple[str | None, str | None]:
    """(proxy_for, proxy_type): direct when the signer holds the validator hotkey, else via `Validate`."""
    if signer_hotkey == validator_hotkey:
        return None, None
    return validator_hotkey, "Validate"


__all__ = ["signer_route", "validator_app"]
