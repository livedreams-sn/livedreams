# LiveCam Observability Event Catalog (WP16)

> Auto-generated from `livecam/obs/schema.py`. Do not edit manually; run `livecam obs generate-catalog`.

| Event | Component | When | Key `inputs` | Dashboards | Alerts |
|---|---|---|---|---|---|
| `artifact.preflight.failed` | `artifact` | Unreachable repo, manifest hash mismatch, size > 150 GB, or invalid DEK | `error_code`, `total_bytes` | `window-live` | — |
| `artifact.preflight.passed` | `artifact` | Manifest hash, shard sizes, and DEK unwrap all succeed | `total_bytes`, `shard_count`, `hf_repo`, `hf_revision` | `window-live` | — |
| `artifact.unsealed` | `artifact` | Node finishes downloading and unsealing an artifact | `total_bytes`, `duration_s` | `lium-nodes` | — |
| `chain.artifact.committed` | `chain` | Watcher sees a valid first-time ChainCommitV2 for a registered hotkey | `hf_repo`, `hf_revision`, `gpu_model`, `gpu_count`, `n_streams` | `chain-consensus`, `window-live` | — |
| `chain.artifact.rejected` | `chain` | Schema invalid, duplicate hotkey commit, or duplicate artifact_hash | `error_code`, `raw_size_bytes` | `chain-consensus` | — |
| `chain.indexer.block_indexed` | `obs` | Each new block processed by the chain indexer | `neurons_count`, `commitments_count`, `lag_blocks` | `chain-consensus` | `indexer-lag-gt-2-blocks` |
| `chain.weights.planned` | `chain` | Before executing CommitWeights or SetWeights for a tempo | `version_key`, `uids_count`, `king_uid`, `mode` | `chain-consensus` | — |
| `chain.weights.rejected` | `chain` | version_key < WeightsVersionKey, owner UID detected, or extrinsic error | `error_code`, `version_key` | `chain-consensus` | `weights-missed-2-tempos` |
| `chain.weights.submitted` | `chain` | CommitWeights/RevealWeights/SetWeights execution completes | `version_key`, `mode`, `success` | `chain-consensus` | `weights-missed-2-tempos` |
| `harness.session.completed` | `harness` | Tape playback ends and session_result is finalized | `frames_received`, `effective_fps`, `max_gap_ms`, `merkle_root` | `window-live`, `metrics-gates` | — |
| `harness.session.failed` | `harness` | Artifact disconnects, times out, or breaks §5.3 schema | `error_code`, `frames_received` | `window-live`, `metrics-gates` | `harness-crash` |
| `harness.session.started` | `harness` | Artifact returns ready after session_start handshake | `width`, `height`, `target_fps`, `pixfmt`, `duration_s` | `window-live`, `metrics-gates` | — |
| `judges.call.completed` | `judges` | Tier 1 or Tier 2 judge returns a parsed or unparsed response | `tier`, `model_actual`, `accept`, `critical_fails`, `latency_s`, `cost_usd` | `judges`, `costs` | — |
| `judges.cascade.escalated` | `judges` | Critical fail, unparsed Tier 1, king/challenger disagreement, or 10% audit | `escalation_reason`, `tier1_accept`, `tier2_accept` | `judges` | — |
| `judges.winks.failed` | `judges` | The eye landmarks of a recording cannot be read | — | `judges` | — |
| `metrics.session.evaluated` | `metrics` | After harness recording finishes and metrics run | `gates_passed`, `failed_gates`, `effective_fps`, `lip_sync_lag_ms` | `metrics-gates` | — |
| `nodes.eval.step` | `nodes` | LiumRemoteEvaluator finishes a step | `step`, `pod_id`, `seconds` | `window-live`, `nodes` | — |
| `nodes.gpu.mismatch` | `nodes` | GPU model, count, VRAM, or interconnect does not match commit | `expected_model`, `expected_count`, `actual_models`, `actual_count` | `lium-nodes` | `node-gpu-mismatch` |
| `nodes.gpu.verified` | `nodes` | verify_gpu_against_setup succeeds on evaluation node | `gpu_model`, `gpu_count`, `interconnect`, `driver_version` | `lium-nodes` | — |
| `nodes.pod.rented` | `nodes` | LiumClient.rent_by_spec succeeds | `pod_id`, `gpu_type`, `gpu_count`, `price_per_gpu_hour`, `dry_run` | `lium-nodes`, `costs` | — |
| `nodes.pod.terminated` | `nodes` | LiumClient.terminate_pod completes | `pod_id`, `already_gone` | `lium-nodes`, `costs` | — |
| `obs.event.unregistered` | `obs` | ObsLogger.log receives an unknown event | `original_event` | `obs` | — |
| `pricing.oracle.ask_divergence` | `pricing` | P_lium < 0.8 * P_ask during price table freeze | `gpu_model`, `p_lium`, `p_ask`, `snapshots_used` | `lium-nodes`, `costs` | `pricing-ask-divergence` |
| `pricing.quote.computed` | `pricing` | Quote requested via CLI or window price table freeze | `gpu_model`, `gpu_count`, `n_streams`, `cost_per_stream_hr`, `e_factor` | `costs` | — |
| `pricing.snapshot.failed` | `pricing` | HTTP timeout, non-200 response, or storage failure | `feed`, `status_code`, `error` | `lium-nodes` | `pricing-oracle-stale-6h` |
| `pricing.snapshot.saved` | `pricing` | Archiver fetches both feeds and verifies SHA-256 persistence | `stats_sha256`, `nodes_sha256`, `models_count`, `nodes_count` | `lium-nodes`, `costs` | `pricing-oracle-stale-6h` |
| `pricing.table.frozen` | `pricing` | Window transitions to PRICES_FROZEN | `ref_price_usd_hr`, `eligible_models`, `total_models`, `snapshots_used` | `window-live`, `costs` | — |
| `publish.bundle.written` | `publish` | Window closes and all public artifacts are committed to ObjectStore | `bundle_sha256`, `report_cards_count`, `king_hotkey` | `window-live` | — |
| `scheduler.candidate.error` | `scheduler` | Per-candidate isolation catches an exception | `hotkey`, `phase` | `window-live` | — |
| `scheduler.candidate.idle` | `scheduler` | SCREENING: `eligibility.idle_stop_calls` judged calls show no performed request | `hotkey` | `window-live` | — |
| `scheduler.candidate.reclassified` | `scheduler` | CLOSING: the evaluator reports a shared cause for a candidate's adapter miner fault | `hotkey` | `window-live` | — |
| `scheduler.coldkey.banned` | `scheduler` | Policy gate reports a hard-ban violation | `hotkey`, `coldkey`, `windows` | `window-live`, `safety` | — |
| `scheduler.history.unreadable` | `scheduler` | Private store read or JSON decode fails | `hotkey` | `window-live` | — |
| `scheduler.history.unwritable` | `scheduler` | Private store write fails | `hotkey` | `window-live` | — |
| `scheduler.prefetch.error` | `scheduler` | Prefetch thread catches an exception for one candidate | `hotkey` | `window-live` | — |
| `scheduler.verdict.unwritable` | `scheduler` | Private store write fails | `hotkey`, `tape_id` | `window-live` | — |
| `scheduler.window.transition` | `scheduler` | Window moves between OPEN, CUT_OFF, PRICES_FROZEN, ..., CLOSED | `from_state`, `to_state`, `queue_size` | `window-live` | `window-stalled` |
| `scoring.crown.decided` | `scoring` | At window close after confirmation checks | `new_king`, `previous_king`, `changed`, `confirmed_winners` | `window-live`, `artifact-explain` | — |
| `scoring.duel.decision` | `scoring` | After screening, early-stop checkpoint, or full duel bootstrap | `lcb95`, `ucb95`, `tapes`, `outcome` | `artifact-explain` | — |
