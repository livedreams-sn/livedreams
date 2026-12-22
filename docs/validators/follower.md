# Follower (auditor) validator

A follower validates SN136 without GPUs and without any model API keys. It does not re-run the miners; it checks
that the primary validator's published decision is exactly what the published evidence and the pinned policy
produce, and sets its own weights from its own recomputation. Pattern: SN56 G.O.D auditor + an on-chain bundle hash
(SN64 chutes-audit, without its fail-open) + a hash chain of bundles (SN20 Witness).

## What the primary publishes

After every window the primary validator:

1. publishes `windows/<id>/` to its public bucket (served over HTTPS; ours: `https://arena.livedreams.ai`):
   `audit_inputs.json` (every session's CV measurements, judge verdicts, the policy, the ladder, the price table),
   `report_cards/`, `leaderboard.json`, then `window_bundle.json` (decision, weights, policy SHA-256, audit
   SHA-256);
2. runs `livecam validator commit-bundle --window-id <id>`, which re-verifies its own bundle, writes
   `windows/<id>/bundle_link.json` (`window_id`, `bundle_sha256`, `prev_window_id`, `prev_bundle_sha256`) and
   commits on chain, as the validator hotkey's commitment on netuid 136:

   ```
   lcb1|<window_id>|<sha256 of window_bundle.json bytes>|<sha256 of the previous anchored bundle, or ->
   ```

The commitment uses `Commitments.set_commitment` (free, hotkey-signed, allowed through a `Validate` proxy, so the
ops key on the server is enough and no coldkey is involved). An anchored window is immutable: re-anchoring the same
window with another hash, or an older window over a newer one, is refused.

## What the follower checks (`livecam validator follow`)

1. reads the primary hotkey's commitment from the chain;
2. downloads `window_bundle.json` and `audit_inputs.json` (size-capped, any HTTPS mirror works);
3. SHA-256 of the bundle bytes == the committed hash;
4. the bundle link matches the commitment, and the chain of previous hashes leads back to the last bundle this
   follower verified (each older bundle re-hashed); a replaced window or a head that does not descend from what
   the follower saw breaks the chain;
5. the bundle's window id and validator hotkey match; its policy SHA-256 is in the follower manifest's
   `policy.accepted_sha256` (a primary cannot switch to a policy the follower has not accepted);
6. recomputes the whole decision from the audit inputs (`verify_launch_bundle`: every gate, axis, duel, the crown,
   the payout, the report cards, every session's scores) and takes the weights from the recomputation;
7. sets weights through the shared weight setter: single-writer lock, hard timeout, inhibit file
   (`LIVECAM_WEIGHTS_INHIBIT`), live `WeightsVersionKey`, state written before the chain call, landing check.

**Fail closed.** A missing or malformed commitment, a download failure, any hash or chain mismatch, an unknown
policy or a recompute mismatch → the follower re-submits **its own** last on-chain vector (or sends nothing when it
has none). It never zeroes weights, never burns because of a failure, and never copies the primary's weight row.

**Verified, with a warning.** `decision.warnings` lists what a recomputation cannot settle: the ladder, the best
consolation record or the previous payout does not continue the previous anchored window, or that check was not
possible. The weights are still set, because the decision itself is correct for its inputs. Look at each warning: they
come from the primary's own state between two windows. A wrong hash is never a warning, it fails closed.

What each situation gives:

| Situation | Result |
|---|---|
| audit inputs, bundle or link changed by one digit | `fail_closed`: recompute, hash or chain mismatch |
| one of the three files is missing | `fail_closed`: download failed |
| a new window is published but not anchored yet | the last anchored window stays in force |
| no window for a long time | the last verified weights are sent again before they expire |
| the follower was off for more than 64 windows | `fail_closed`: the chain walk is too long; see below |

After more than 64 missed windows, delete `follower_state.json` in the state directory. The follower then trusts the
current anchored head as a new starting point, so first compare the hash in `livecam validator head` with another
follower's last verified hash.

The follower keeps its state in `LIVECAM_FOLLOWER_STATE_DIR` (`follower_state.json`: last verified window and hash,
history; `weights_state.json`; a cache of the last 8 verified bundles).

## Install

You need a hotkey registered on netuid 136 with a validator permit ([registration.md](registration.md)). Copy only the
hotkey file and `coldkeypub.txt` to the server, **never the coldkey** (do not copy the whole wallet folder). With an
ops key and a `Weights`/`Validate` proxy, set `LIVECAM_FOLLOW_FLAGS=--proxy-for <validator hotkey>` in the env file.

### Docker compose

```bash
cp deploy/env/follower.env.example deploy/docker/follower.env   # fill in; chmod 600
mkdir -p wallets/<name>/hotkeys
cp ~/.bittensor/wallets/<name>/hotkeys/<hotkey> wallets/<name>/hotkeys/
cp ~/.bittensor/wallets/<name>/coldkeypub.txt wallets/<name>/
sudo chown -R 10001:10001 wallets                                # the container runs as uid 10001 and must read them
docker compose -f deploy/docker/compose.follower.yml up -d --build
docker compose -f deploy/docker/compose.follower.yml logs -f     # one JSON report per pass (every 20 min)
```

`Permission denied: '/var/lib/livecam/follower/follower.lock'` after an update means that the state volume was made by
an older image with another user id. Give it to the current one once:

```bash
docker compose -f deploy/docker/compose.follower.yml run --rm --user root --cap-add CHOWN --cap-add DAC_OVERRIDE \
  follower "chown -R 10001:10001 /var/lib/livecam/follower"
```

### systemd on a VPS

```bash
deploy/install.sh --host <ip> --mode follower --env follower.env
# copy the hotkey (from your machine)
ssh root@<ip> install -d -o livecam -g livecam -m 700 /var/lib/livecam-validator/.bittensor/wallets/<name>/hotkeys
scp ~/.bittensor/wallets/<name>/coldkeypub.txt root@<ip>:/var/lib/livecam-validator/.bittensor/wallets/<name>/
scp ~/.bittensor/wallets/<name>/hotkeys/<hotkey> root@<ip>:/var/lib/livecam-validator/.bittensor/wallets/<name>/hotkeys/
ssh root@<ip> chown -R livecam:livecam /var/lib/livecam-validator/.bittensor
# on the server
systemctl start livecam-follow.service && tail -n 40 /var/log/livecam-validator/follow.log
systemctl list-timers livecam-follow.timer
```

### By hand

```bash
uv sync --frozen --no-dev                                    # core package only: no torch, no CV, no GPU
export LIVECAM_NETWORK=finney                                # the default is a local test chain
.venv/bin/livecam validator follow --verify-only             # check the current head, no wallet needed
.venv/bin/livecam validator follow --wallet <name> --hotkey <hotkey>              # dry run: shows the vector
.venv/bin/livecam validator follow --wallet <name> --hotkey <hotkey> --execute --interval-s 1200
```

Every pass prints `decision.status` (`verified` / `fail_closed`), the reason, the recomputed weights and the
weight action (`dry_run`, `submitted`, `skipped_recent`, `nothing`, `refused`, …). `--verify-only` exits with 0 when the
head is verified and 2 when it is not. Start with a dry run, compare the
recomputed vector with the primary's published `window_bundle.json`, then set `LIVECAM_FOLLOW_EXECUTE=1`.

## Options worth knowing

| Option / env | Default | Meaning |
|---|---|---|
| `--primary-hotkey` / `LIVECAM_PRIMARY_HOTKEY` | manifest `follower.primary_hotkey` (UID 0) | whose bundles to audit |
| `--bundle-url` / `LIVECAM_BUNDLE_BASE_URL` | `https://arena.livedreams.ai` | public base URL (or a local mirror directory) |
| `--proxy-for` / `LIVECAM_PROXY_FOR` | none | the validator hotkey whose weights the ops key sets |
| `--network` / `LIVECAM_NETWORK` | `local` | set it to `finney` |
| `--netuid` / `LIVECAM_NETUID` | 136 | the subnet |
| `--backend` | `legacy` | where the anchor lives: `legacy` commitment or a `channel` commitment (channel 7) |
| `--manifest` / `LIVECAM_VALIDATOR_MANIFEST` | packaged | accepted policy hashes |
| `--execute` / `LIVECAM_FOLLOW_EXECUTE` | off | real weight extrinsics |
| `--interval-s` | 0 (once) | loop period |
| `--max-bundle-mb` | 512 | download cap |

## Light mode (not implemented, not recommended)

Copying the primary's on-chain weight row without verification (SN126 "light") gives no audit and makes every
follower share the primary's mistakes. It is left out on purpose.
