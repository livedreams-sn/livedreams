"""Launch-policy WindowBundle: deterministic build, publish (bundle, audit, cards, leaderboard), verify.

The bundle carries the payout vector (`pay` per hotkey, `burned` to the burn hotkey, `weights` = both),
the policy version and SHA-256, and `audit_sha256` binding the published audit inputs to the signed bundle.
`verify_launch_bundle` recomputes the whole decision (gates → axes → ranking → duels → crown → payout)
from the audit inputs with the frozen price table and compares king, pay, burned and weights bit-for-bit,
then rebuilds the bundle's report cards (clean-session share, per-gate pass share, failed sessions) and the
per-session gates / axes / segment scores and compares them too.

Published under `windows/<id>/` (production) or `<namespace>/windows/<id>/` (`window_prefix`): a
non-production run namespace keeps reruns of the same window id from overwriting each other.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from livecam.common.hashing import canonical_json, sha256_bytes, sha256_prefixed
from livecam.common.schemas import GpuSetup, PriceTable, ReportCard, SessionResult, WindowBundle
from livecam.obs.logger import ObsLogger
from livecam.publish.bundle import (
    BundleVerificationResult,
    WindowAuditInputs,
    derive_window_seed,
    make_seed_commitment,
    verify_window_bundle,
)
from livecam.publish.report_cards import (
    Leaderboard,
    MinerReportCard,
    build_leaderboard,
    build_report_card,
    render_markdown,
)
from livecam.scoring.launch import (
    CandidateStanding,
    DecisionContext,
    LaunchAuditInputs,
    WindowDecision,
    decide_window,
)
from livecam.scoring.policy import action_term
from livecam.storage.store import ObjectStore

PHASE_ORDER = {"king": 0, "seat": 1, "screen": 2, "duel": 3, "confirm": 4, "replica": 5}
ALL_GROUPS = {"screen", "duel", "confirm", "replica"}
_NAMESPACE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def validate_namespace(namespace: str | None) -> str | None:
    """A run namespace is one path segment (letters, digits, `._-`, at most 64); None/"" = production."""
    if not namespace:
        return None
    if not _NAMESPACE_RE.fullmatch(namespace) or namespace in {".", ".."} or ".." in namespace:
        raise ValueError(f"invalid run namespace {namespace!r}: use [A-Za-z0-9._-], at most 64 characters")
    return namespace


def window_prefix(window_id: int, namespace: str | None = None) -> str:
    """Public-store prefix of a window: `windows/<id>` in production, `<namespace>/windows/<id>` otherwise."""
    ns = validate_namespace(namespace)
    return f"{ns}/windows/{window_id}" if ns else f"windows/{window_id}"


def audit_sha256(audit: LaunchAuditInputs) -> str:
    return sha256_bytes(canonical_json(audit.model_dump(mode="json")))


def _signable(bundle: WindowBundle) -> bytes:
    data = bundle.model_dump(mode="json")
    data["signature"] = ""
    return canonical_json(data)


def decision_context(audit: LaunchAuditInputs, price_table: PriceTable, window_seed: str) -> DecisionContext:
    return DecisionContext(
        policy=audit.policy,
        price_table=price_table,
        window_id=audit.window_id,
        window_seed=window_seed,
        ladder_before=audit.ladder_before,
        n_resamples=audit.n_resamples,
        registered=audit.registered_at_close,
        owner_hotkeys=audit.owner_hotkeys,
        banned_hotkeys=audit.banned_hotkeys,
        confirm_tapes=audit.confirm_tapes,
    )


def _legacy_outcome(st: CandidateStanding) -> str:
    o = st.outcome
    if o in ("crowned", "king_retained"):
        return "crowned"
    if o == "judge_unavailable":
        return "judge_unavailable"
    if o == "rejected":
        return "rejected"
    agg = st.main or st.screen
    if o == "failed_gate" or (agg is not None and not agg.gates_ok):
        return "failed_gate"
    if o in ("won_not_crowned", "seat", "not_scheduled", "below_screen_floor"):
        return "passed_screen"
    return "lost_duel"


def _session_key(phase: str, tape_id: str, stream: int) -> str:
    return f"{phase}:{tape_id}" + (f"#{stream}" if stream else "")


def legacy_report_cards(
    audit: LaunchAuditInputs, decision: WindowDecision, ctx: DecisionContext
) -> list[ReportCard]:
    cards: list[ReportCard] = []
    for rec in sorted(audit.candidates, key=lambda r: r.hotkey):
        st = decision.standings[rec.hotkey]
        agg = st.main or st.screen
        gates_ok = bool(st.overall is not None and st.overall.n_counted > 0 and st.overall.gates_ok)
        every = ctx.aggregate(rec, ALL_GROUPS, 0.0)
        cards.append(
            ReportCard(
                window_id=audit.window_id,
                hotkey=rec.hotkey,
                artifact_hash=rec.artifact_hash,
                setup=GpuSetup(gpu_model=rec.gpu_model, gpu_count=rec.gpu_count),
                n_streams=st.setup.credited_streams,
                e_factor=st.setup.e_factor,
                gates_passed=gates_ok,
                axes=dict(agg.axes) if agg is not None and gates_ok else ({k: 0.0 for k in "ABCDEF"}),
                score_quality=round(agg.q_non_action, 6) if agg is not None and gates_ok else 0.0,
                score_total=round(agg.rank, 6) if agg is not None and gates_ok else 0.0,
                outcome=_legacy_outcome(st),  # type: ignore[arg-type]
                reason=st.outcome_reason[:500],
                clean_session_share=agg.clean_share if agg is not None and agg.n_counted else None,
                min_clean_session_share=audit.policy.gates.min_clean_session_share,
                gate_pass_share=dict(agg.gate_pass_share) if agg is not None else {},
                safety_failed_gates=list(every.safety_failed_gates) if every is not None else [],
                failed_sessions=(
                    {
                        _session_key(f.phase, f.tape_id, f.stream): list(f.failed_gates)
                        for f in every.failed_sessions
                    }
                    if every is not None
                    else {}
                ),
            )
        )
    return cards


def scored_session_results(
    audit: LaunchAuditInputs, ctx: DecisionContext, raw: Sequence[SessionResult]
) -> list[SessionResult]:
    """Session results with the policy's gates, axes and per-segment ranking values (not `[q]*4`)."""
    by_key: dict[tuple[str, str, str], SessionResult] = {}
    for r in raw:
        hk = str(r.node_info.get("hotkey", ""))
        by_key[(hk, str(r.node_info.get("phase", "")), r.tape_id)] = r
    w_d = audit.policy.axes.w_action
    out: list[SessionResult] = []
    for rec in sorted(audit.candidates, key=lambda r: r.hotkey):
        for ev in sorted(rec.sessions, key=lambda e: (PHASE_ORDER.get(e.phase, 9), e.tape_id, e.stream)):
            sc = ctx.score(ev)
            base = by_key.get((rec.hotkey, ev.phase, ev.tape_id))
            if base is None:
                base = SessionResult(
                    session_id=ev.session_id,
                    window_id=audit.window_id,
                    tape_id=ev.tape_id,
                    artifact_hash=rec.artifact_hash,
                    frames_received=ev.frames_received,
                    duration_s=ev.duration_s,
                    effective_fps=0.0,
                    max_gap_ms=float(ev.duration_ms),
                    chunk_merkle_root="0" * 64,
                    node_info={"hotkey": rec.hotkey, "phase": ev.phase},
                )
            segs = [
                round((1.0 - w_d) * q + w_d * action_term(a, audit.policy), 6)
                for q, a in zip(sc.segment_q_non_action, sc.segment_action, strict=True)
            ]
            if sc.status != "ok":
                segs = [0.0] * len(segs)
            out.append(
                base.model_copy(
                    update={
                        "gates": list(sc.gates),
                        "axes": dict(sc.axes),
                        "segment_scores": segs,
                        "node_info": {
                            **base.node_info,
                            "hotkey": rec.hotkey,
                            "phase": ev.phase,
                            "status": sc.status,
                            "evaluator": base.node_info.get("evaluator", "launch-policy"),
                        },
                    }
                )
            )
    return out


def build_launch_bundle(
    *,
    window_id: int,
    cutoff_block: int,
    revealed_secret: str,
    price_table: PriceTable,
    audit: LaunchAuditInputs,
    decision: WindowDecision,
    raw_session_results: Sequence[SessionResult],
    validator_hotkey: str,
) -> tuple[WindowBundle, list[MinerReportCard], Leaderboard]:
    window_seed = derive_window_seed(audit.cutoff_block_hash, revealed_secret)
    ctx = decision_context(audit, price_table, window_seed)
    sessions = scored_session_results(audit, ctx, raw_session_results)
    bundle = WindowBundle(
        window_id=window_id,
        cutoff_block=cutoff_block,
        seed_commitment=make_seed_commitment(revealed_secret),
        revealed_secret=revealed_secret,
        price_table=price_table,
        session_results=sessions,
        report_cards=legacy_report_cards(audit, decision, ctx),
        king_hotkey=decision.king,
        weights=dict(decision.weights),
        validator_hotkey=validator_hotkey,
        outcome=decision.outcome,
        pay=dict(decision.pay),
        burned=decision.burned,
        burn_hotkey=decision.burn_hotkey,
        policy_version=audit.policy.version,
        policy_sha256=audit.policy.sha256(),
        audit_sha256=audit_sha256(audit),
    )
    cards = [
        build_report_card(ctx=ctx, audit=audit, decision=decision, rec=rec)
        for rec in sorted(audit.candidates, key=lambda r: r.hotkey)
    ]
    return bundle, cards, build_leaderboard(audit, decision, cards)


def sign_bundle(bundle: WindowBundle, signer: Callable[[bytes], str] | None = None) -> WindowBundle:
    data = _signable(bundle)
    return bundle.model_copy(
        update={"signature": signer(data) if signer is not None else sha256_prefixed(data)}
    )


def publish_launch_window(
    store: ObjectStore,
    bundle: WindowBundle,
    audit: LaunchAuditInputs,
    cards: Sequence[MinerReportCard],
    leaderboard: Leaderboard,
    *,
    logger: ObsLogger | None = None,
    namespace: str | None = None,
) -> str:
    """Write audit inputs, report cards (JSON + Markdown), leaderboard, then the bundle; return its sha256.

    `namespace` (non-production runs only) publishes under `<namespace>/windows/<id>/`.
    """
    prefix = window_prefix(bundle.window_id, namespace)
    bundle_bytes = canonical_json(bundle.model_dump(mode="json"))
    store.put_bytes(
        f"{prefix}/audit_inputs.json",
        canonical_json(audit.model_dump(mode="json")),
        content_type="application/json",
    )
    for card in cards:
        store.put_bytes(
            f"{prefix}/report_cards/{card.hotkey}.json",
            json.dumps(card.model_dump(mode="json"), indent=2, sort_keys=True).encode("utf-8"),
            content_type="application/json",
        )
        store.put_bytes(
            f"{prefix}/report_cards/{card.hotkey}.md",
            render_markdown(card).encode("utf-8"),
            content_type="text/markdown; charset=utf-8",
        )
    # a window published again (a repeated evaluation) must not keep cards of miners who are no longer in it
    current = {f"{prefix}/report_cards/{c.hotkey}.{ext}" for c in cards for ext in ("json", "md")}
    for key in store.list_prefix(f"{prefix}/report_cards/"):
        if key not in current:
            store.delete(key)
    store.put_bytes(
        f"{prefix}/leaderboard.json",
        json.dumps(leaderboard.model_dump(mode="json"), indent=2, sort_keys=True).encode("utf-8"),
        content_type="application/json",
    )
    # bundle last: its presence marks a complete window
    store.put_bytes(f"{prefix}/window_bundle.json", bundle_bytes, content_type="application/json")
    sha = sha256_bytes(bundle_bytes)
    if logger is not None:
        logger.log(
            "publish",
            "publish.bundle.written",
            window_id=bundle.window_id,
            block=bundle.cutoff_block,
            hotkey=bundle.king_hotkey,
            reason=f"published launch-policy bundle for window {bundle.window_id} ({bundle.outcome})",
            inputs={
                "bundle_sha256": sha,
                "report_cards_count": len(cards),
                "king_hotkey": bundle.king_hotkey,
                "prefix": prefix,
            },
        )
    return sha


def verify_launch_bundle(
    bundle: WindowBundle,
    audit: LaunchAuditInputs,
    *,
    verifier: Callable[[bytes, str], bool] | None = None,
    published: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None,
) -> BundleVerificationResult:
    """`published` = the JSON of (window_bundle, audit_inputs) as read from the files. The hashes are then
    taken over what was published: re-serialising the models adds every field that exists only in the reader's
    version, and an older window (or a validator one release apart) would no longer match its own hash."""
    errors: list[str] = []
    if published is None:
        published = bundle.model_dump(mode="json"), audit.model_dump(mode="json")
    raw_bundle, raw_audit = published
    if bundle.seed_commitment != make_seed_commitment(bundle.revealed_secret):
        errors.append("seed commitment mismatch")
    signable = canonical_json({**raw_bundle, "signature": ""})
    if verifier is not None:
        if not verifier(signable, bundle.signature):
            errors.append("bundle cryptographic signature verification failed")
    elif bundle.signature != sha256_prefixed(signable):
        errors.append("bundle integrity hash mismatch")
    if bundle.audit_sha256 != sha256_bytes(canonical_json(raw_audit)):
        errors.append("audit_sha256 does not match the audit inputs")
    if bundle.policy_sha256 not in (audit.policy.sha256(), sha256_bytes(canonical_json(raw_audit["policy"]))):
        errors.append("policy_sha256 does not match the policy in the audit inputs")
    if bundle.window_id != audit.window_id:
        errors.append("window id mismatch")
    window_seed = derive_window_seed(audit.cutoff_block_hash, bundle.revealed_secret)
    try:
        dec = decide_window(audit, bundle.price_table, window_seed)
    except Exception as exc:  # a malformed audit must fail verification, not crash the verifier
        return BundleVerificationResult(
            ok=False,
            recomputed_king=None,
            recomputed_weights={},
            errors=(*errors, f"recompute failed: {type(exc).__name__}: {exc}"),
        )
    if dec.king != bundle.king_hotkey:
        errors.append(f"king mismatch: recomputed={dec.king} vs bundle={bundle.king_hotkey}")
    if dec.weights != bundle.weights:
        errors.append(f"weights mismatch: recomputed={dec.weights} vs bundle={bundle.weights}")
    if dec.pay != bundle.pay or abs(dec.burned - bundle.burned) > 1e-9:
        errors.append(f"payout mismatch: recomputed pay={dec.pay} burned={dec.burned}")
    if dec.outcome != bundle.outcome:
        errors.append(f"outcome mismatch: recomputed={dec.outcome} vs bundle={bundle.outcome}")
    errors.extend(_verify_derived(bundle, audit, dec, window_seed))
    return BundleVerificationResult(
        ok=not errors, recomputed_king=dec.king, recomputed_weights=dict(dec.weights), errors=tuple(errors)
    )


def _verify_derived(
    bundle: WindowBundle, audit: LaunchAuditInputs, dec: WindowDecision, window_seed: str
) -> list[str]:
    """Recompute what the bundle publishes beside the payout: report cards (clean-session share, per-gate pass
    share, failed sessions) and every session's gates, axes, segment scores and status."""
    errors: list[str] = []
    ctx = decision_context(audit, bundle.price_table, window_seed)
    want_cards = [c.model_dump(mode="json") for c in legacy_report_cards(audit, dec, ctx)]
    have_cards = [c.model_dump(mode="json") for c in bundle.report_cards]
    if want_cards != have_cards:
        bad = sorted(
            {str(c.get("hotkey")) for c in want_cards if c not in have_cards}
            | {str(c.get("hotkey")) for c in have_cards if c not in want_cards}
        )
        errors.append(f"report cards mismatch for {bad[:5]}")
    want_sessions = scored_session_results(audit, ctx, bundle.session_results)
    if len(want_sessions) != len(bundle.session_results):
        errors.append(
            f"session results mismatch: recomputed {len(want_sessions)} "
            f"vs bundle {len(bundle.session_results)}"
        )
    else:
        for w, h in zip(want_sessions, bundle.session_results, strict=True):
            w_gates = [g.model_dump(mode="json") for g in w.gates]
            h_gates = [g.model_dump(mode="json") for g in h.gates]
            if (
                w.tape_id != h.tape_id
                or w_gates != h_gates
                or w.axes != h.axes
                or w.segment_scores != h.segment_scores
                or w.node_info.get("status") != h.node_info.get("status")
            ):
                errors.append(f"session result mismatch: {h.session_id} ({h.tape_id})")
                break
    return errors


def load_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_bundle_dir(bundle_dir: Path | str) -> tuple[WindowBundle, dict[str, Any]]:
    root = Path(bundle_dir)
    bundle = WindowBundle.model_validate(load_json(root / "window_bundle.json"))
    audit_path = root / "audit_inputs.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    return bundle, audit


def verify_any_bundle(
    bundle_dir: Path | str, *, verifier: Callable[[bytes, str], bool] | None = None
) -> tuple[WindowBundle, bool, list[str]]:
    """Verify a published window directory (launch-v1 or the developer's legacy audit format)."""
    bundle, raw = load_bundle_dir(bundle_dir)
    if not raw:
        return bundle, False, ["audit_inputs.json missing"]
    if raw.get("format") == "launch-v1":
        res = verify_launch_bundle(
            bundle,
            LaunchAuditInputs.model_validate(raw),
            verifier=verifier,
            published=(load_json(Path(bundle_dir) / "window_bundle.json"), raw),
        )
    else:
        res = verify_window_bundle(bundle, WindowAuditInputs.model_validate(raw), verifier=verifier)
    return bundle, res.ok, list(res.errors)
