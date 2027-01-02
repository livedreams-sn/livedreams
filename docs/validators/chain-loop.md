# Chain-driven windows and the signer

A validator runs as two parts on two machines:

| | evaluation server (`livecam window auto`) | signer (`livecam validator sign`) |
|---|---|---|
| does | reads miner commitments, fetches adapters, generates tapes, rents GPU nodes, runs the sandboxed window, publishes the bundle | anchors the published bundle on chain and sets weights from **its own recomputation** of it |
| holds | model API keys, Lium key, R2 token (writes the buckets) | the **ops key** (a `Validate` proxy of the validator hotkey) and an R2 token for the public bucket |
| never holds | any Bittensor key | model keys, Lium key |
| who has access | operators / developers | the validator owner only |

Anyone with root on the evaluation server can influence what the server measures, but cannot sign. The signer
refuses a bundle whose decision does not recompute bit-for-bit from its published audit inputs; it does not
re-measure those inputs. The recorded calls with both voices, the SHA-256 of every original recording, the report
cards and the intake list are public (`windows/<id>/…`), so anybody can compare a verdict with the call. A false
measurement on the evaluation server is still not blocked by the signer: it shows when somebody checks the calls or
another full validator measures the same miner.

## Cadence

Window `W` covers blocks `[F + (W−1)·21600, F + W·21600 − 1]` (72 h), F = 9,821,200, the block at which mining opens.

**Every 10 minutes** `livecam-queue.timer` (`livecam window queue`) indexes the commitments and publishes
`windows/queue.json`: who is in line, whose commitment is invalid and why. The chain keeps only the latest commitment of
a hotkey, so this pass is what makes the first valid one count. It also runs while a window is being evaluated.
A commitment's window follows from the block it was written in, never from the time we read it.

After a window's cut-off block is final, the evaluation server, run hourly by `livecam-chainloop.timer`:

1. indexes the commitments once more (one artifact per hotkey, ever);
2. plans: the king re-runs on the new tapes, former kings (seats) run the duel tapes for their ladder pay, the
   commitments made up to the cut-off that were never evaluated challenge, earliest first, at most 24 per window
   (the rest carry over); coldkeys on duel cooldown wait; owner hotkeys never run; from window 2 on one model per
   miner (below);
3. fetches each artifact's adapter from its pinned Hugging Face revision, checks the committed manifest hash and
   the adapter contract (a broken artifact is rejected before any rental) and copies it to the private bucket;
4. draws the window seed from the cut-off block hash and a fresh secret and generates the tapes. The secret stays on
   the server until the bundle reveals it; its hash is published while the window is still open
   (`windows/W/seed_commitment.json`), so nobody can choose the tapes afterwards;
5. runs the window (sandbox-v1 on Lium, judge, decision, audit) and publishes `windows/W/` plus
   `windows/W/intake.json` (considered / rejected / carried over / waiting, with reasons) and
   `windows/latest.json`.

**When the validator could not measure somebody.** A failure on our side (no node, judge down) never costs a miner:
a challenger stays in the queue, and the king or a former king keeps its place and its last pay. This holds for at
most 2 windows in a row; after that the crown is open again.

**One model per miner and window** (`livecam/scheduler/fair_queue.py`, from `FAIR_QUEUE_FROM_WINDOW` = 2 on; window 1
runs under the rules its commitments were made under). A miner is a coldkey or a Hugging Face account whose repository
names the committing hotkey in `model.json`.

| Case | What happens | Where it shows |
|---|---|---|
| several commitments of one coldkey | the newest one that is readable and valid runs; the older ones become `superseded` once it has a verdict | `intake.json` `superseded`, `queue.json` status |
| several coldkeys with one account | the first in line runs, the others wait | `intake.json` `waiting` |
| `model.json` names another hotkey | rejected before any rental | `intake.json` `rejected` |
| no hotkey in `model.json`; account under 30 days old, renamed or deleted | last in line, runs if a place is free | order of `challengers` |
| Hugging Face does not answer about an account | treated as an ordinary account | — |
| a measured model ranks less than 0.10 above the miner's best | the miner skips 1 window, then 2, then 4 | `queue.json` `first_window`, `intake.json` `waiting` |

The state file keeps the account data and each miner's best rank (`accounts`, `progress`). The age of an account comes
from its public id. These rules decide who runs, not who wins, so `verify-bundle` does not check them; everything they
use is public.

**Idle stop** (`eligibility.idle_stop_calls` = 3 in the policy, from window 2 on). A challenger that performed nothing on the
two screen calls plays duel calls one at a time until it performs a request or three judged calls show none; then it is
done (`no_action`). This is part of the decision, and `verify-bundle` recomputes it. The rental is not shorter: a node
records all calls at once. What it saves is the measuring and judging, which run one call after another.

**What the pass prints.** `action`, the window id and details. `ratchets_due_since_window` names policy steps
(stricter gates) whose condition the network has reached, with the window in which that happened. Nothing changes by
itself: the subnet team announces the new policy.

**Payout cap and launch ramp.** From window 2 every payout is multiplied by 15 % (`pay.ramp` has one step), so
`ladder.paid_windows` no longer changes what is paid. Window 1 and older bundles use the launch ramp: the position is
`ladder.paid_windows`. A window counts when its king was paid and performed at least `pay.ramp_min_action` (0.30) of the
requests. A validator that starts later has an empty ladder: its first own king is paid at the first step.

**Local disk.** Working files of the last 5 finished windows are kept, older ones are deleted. The bucket keeps
everything.

The signer, every 30 minutes, reads `windows/latest.json`, re-verifies and anchors that window
(`lcb1|W|<sha256>|<prev sha256>` on the validator hotkey's commitment channel), then verifies the on-chain head and
sets the weights of its recomputation (fail closed: on any mismatch it re-sends its last vector or nothing).

**Exit code 1 of `livecam validator sign`** means: look at it. The new window was refused or could not be anchored, or
the weights failed. When only the anchor was refused, the weights were still set from the last good anchored window,
so they do not expire while you look. The JSON output says which (`anchor.action`, `weights.weights_action`).

## Setting up the signer

The signer is a small VPS that only the validator owner can reach, or the owner's own machine.

**1. Install it.** Fill in `signer.env` (template: `deploy/env/signer.env.example`; never commit it).
`LIVECAM_BUNDLE_BASE_URL` is the HTTPS address of **your** public bucket; the signer refuses to start without it. The storage token needs write access to the public bucket only.

```bash
cp deploy/env/signer.env.example signer.env && chmod 600 signer.env
deploy/install.sh --host <signer-ip> --mode signer --env signer.env
```

**2. Create the ops key on the signer host.** It lives there and nowhere else.

```bash
livecam-run .venv/bin/btcli wallet new-coldkey --wallet livecam-signer --wallet-path /var/lib/livecam-validator/.bittensor/wallets
livecam-run .venv/bin/btcli wallet new-hotkey --wallet livecam-signer --wallet-hotkey default --wallet-path /var/lib/livecam-validator/.bittensor/wallets
```

**3. Authorise it** on the machine that holds the validator hotkey. Run each command with `--dry-run` first:

```bash
# ~1 TAO to the ops hotkey (fees), ~0.1 TAO to the validator hotkey (proxy deposit)
.venv/bin/btcli tx transfer --dest <ops-hotkey-ss58> --amount-tao 1 --wallet <owner-wallet> --network finney --dry-run
.venv/bin/btcli tx transfer --dest <validator-hotkey-ss58> --amount-tao 0.1 --wallet <owner-wallet> --network finney --dry-run
.venv/bin/btcli tx add-proxy --delegate <ops-hotkey-ss58> --proxy-type Validate --from-hotkey \
  --wallet <owner-wallet> --wallet-hotkey <validator-hotkey-name> --network finney --dry-run
```

**4. Try one pass, then switch it on.**

```bash
systemctl start livecam-signer.service && tail -n 40 /var/log/livecam-validator/signer.log   # dry run
# when it looks right: LIVECAM_SIGN_EXECUTE=1 in /opt/livecam-validator/signer.env
systemctl enable --now livecam-signer.timer
```

**On the owner's own machine**, where the validator hotkey already lives, the signer signs directly with it
(`BT_WALLET=<owner wallet>`, `BT_WALLET_HOTKEY=<validator hotkey>`): no ops key, no proxy. On a Mac put
`deploy/signer/ai.livedreams.livecam-signer.plist` into `~/Library/LaunchAgents/` (replace `REPO`) and
`launchctl load …`; the Mac must stay awake.

Once the signer sets weights, stop any other weight setter for the same hotkey, for example a cron job.

## What is published and anchored

`windows/<id>/` in the public bucket (ours: `https://arena.livedreams.ai`) holds `audit_inputs.json` (every session's
measurements and judge verdicts, the policy, the ladder, the price table), `report_cards/`, `leaderboard.json`,
`window_bundle.json` (decision, weights, hashes) and `bundle_link.json` (this bundle's hash and the previous one's).

The signer commits on chain, as the validator hotkey's commitment on netuid 136:

```
lcb1|<window_id>|<sha256 of window_bundle.json bytes>|<sha256 of the previous anchored bundle, or ->
```

It uses `Commitments.set_commitment` (free, hotkey-signed, allowed through a `Validate` proxy). An anchored window is
immutable: anchoring the same window with another hash, or an older window over a newer one, is refused.

If a verdict turns out to be the validator's own mistake, the window stays as published and the model is evaluated
again in the next one, without a new commitment. `--first` lets a model that would have won meet the king first; the
reason is shown in the public queue. A newer model of the same miner goes before it but does not drop it. Without
`--execute` it only prints what would change:

```
livecam window requeue <hotkey> --first --reason "window 1: ..." --execute
```

Before it sets weights the signer checks the hash against the chain, the chain of previous hashes back to the last window
it verified, the window id, the validator hotkey and the policy hash (`policy.accepted_sha256` in the manifest), and
recomputes the whole decision: gates, axes, duels, crown, payout, report cards. `warnings` in its output lists what a
recomputation cannot settle, for example a ladder that does not continue the previous window: look at each one.

After more than 64 missed windows the walk back is too long and the signer stops with `fail_closed`. Compare the hash in
`livecam validator head` with your own records, then delete `follower_state.json` in the signer's state directory: it
starts again from the current anchored window.

## Check a published window

Anybody can recompute a decision on a laptop, without keys or GPUs:

```bash
W=<window id>; B=https://arena.livedreams.ai/windows/$W; mkdir -p w$W && cd w$W
curl -fO $B/window_bundle.json && curl -fO $B/audit_inputs.json && shasum -a 256 window_bundle.json
cd .. && .venv/bin/livecam verify-bundle w$W                                      # recomputes gates, crown and pay
.venv/bin/livecam validator head --hotkey <validator hotkey> --network finney     # the hash on chain
```

This proves that the decision follows from the published measurements, not that the measurements are true. To judge
those, watch the calls: `windows/<id>/calls/index.json` lists them, `windows/<id>/calls/<hotkey>.json` has the lines, the
requests and the judges' notes on the call's clock, and https://subnet.livedreams.ai/miners plays them. Each video is the
recorded picture, unchanged, with both voices mixed in. A video is left out, with the reason, when the judge did not see a
person who is clearly an adult or something was written into the picture.

## Checked end to end

On a local subtensor: a miner commits an adapter → the loop indexes it, fetches and lints
it, generates tapes, runs the window and publishes → the signer, with only an ops key, anchors the bundle and sets
the weights through the `Validate` proxy; the weights land on chain (burn 0.2, king 0.8).
