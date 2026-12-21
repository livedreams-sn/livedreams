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
re-measure those inputs, but every recording reference, report card and intake list is public
(`windows/<id>/…`), so tampering on the evaluation server is visible, not blocked.

## Cadence

Window `W` covers blocks `[W·7200, (W+1)·7200 − 1]` (24 h). After its cut-off the evaluation server, run hourly
by `livecam-chainloop.timer`:

1. indexes the commitments (one artifact per hotkey, ever);
2. plans: the king re-runs on the new tapes, former kings (seats) run the duel tapes for their ladder pay, the
   commitments made up to the cut-off that were never evaluated challenge, earliest first, at most 8 per window
   (the rest carry over); coldkeys on duel cooldown wait; owner hotkeys never run;
3. fetches each artifact's adapter from its pinned Hugging Face revision, checks the committed manifest hash and
   the adapter contract (a broken artifact is rejected before any rental) and copies it to the private bucket;
4. draws the window seed from the cut-off block hash and a fresh secret (kept on the server, revealed in the bundle)
   and generates the tapes;
5. runs the window (sandbox-v1 on Lium, judge, decision, audit) and publishes `windows/W/` plus
   `windows/W/intake.json` (considered / rejected / carried over / waiting, with reasons) and
   `windows/latest.json`.

The signer, every 30 minutes, reads `windows/latest.json`, re-verifies and anchors that window
(`lcb1|W|<sha256>|<prev sha256>` on the validator hotkey's commitment channel), then verifies the on-chain head and
sets the weights of its recomputation (fail closed: on any mismatch it re-sends its last vector or nothing).

## Setting up the signer

On the owner's own machine, where the validator hotkey already lives, the signer signs directly with it
(`BT_WALLET=<owner wallet>`, `BT_WALLET_HOTKEY=<validator hotkey>`): no ops key, no proxy. Replace any other weight
setter for that hotkey (e.g. a burn-weights cron) once the first window is anchored. A separate host needs:

On the signer host (a small VPS only the owner can reach, or the owner's Mac):

```bash
# 1. code (CPU only): VPS → deploy/install.sh --host <signer> --mode follower ; Mac → this repository + uv sync
# 2. the ops key lives here and nowhere else
.venv/bin/btcli wallet new-coldkey --wallet livecam-signer
.venv/bin/btcli wallet new-hotkey  --wallet livecam-signer --wallet-hotkey default
```

On the owner's machine (where the validator hotkey lives), fund and authorise it, dry run first:

```bash
# ~1 TAO to the ops hotkey (fees), ~0.1 TAO to the validator hotkey (proxy deposit)
.venv/bin/btcli tx transfer --dest <ops-hotkey-ss58> --amount-tao 1 --wallet <owner-wallet> --network finney --dry-run
.venv/bin/btcli tx transfer --dest <validator-hotkey-ss58> --amount-tao 0.1 --wallet <owner-wallet> --network finney --dry-run
.venv/bin/btcli tx add-proxy --delegate <ops-hotkey-ss58> --proxy-type Validate --from-hotkey \
  --wallet <owner-wallet> --wallet-hotkey <validator-hotkey-name> --network finney --dry-run
```

`signer.env` next to the code (mode 600, never committed):

```bash
LIVECAM_NETWORK=finney
LIVECAM_PRIMARY_HOTKEY=<validator-hotkey-ss58>
BT_WALLET=livecam-signer
BT_WALLET_HOTKEY=default
BT_WALLET_PATH=/var/lib/livecam-validator/.bittensor/wallets   # Mac: ~/.bittensor/wallets
R2_ACCOUNT_ID=…            # a token scoped to the public bucket only
R2_ACCESS_KEY_ID=…
R2_SECRET_ACCESS_KEY=…
R2_BUCKET_PUBLIC=livecam-public
LIVECAM_SIGN_EXECUTE=0     # dry run until the first windows look right, then 1
```

Run it: VPS → copy `deploy/signer/livecam-signer.{service,timer}` to `/etc/systemd/system/`,
`systemctl enable --now livecam-signer.timer`; Mac → `deploy/signer/ai.livedreams.livecam-signer.plist` into
`~/Library/LaunchAgents/` (replace `REPO`), `launchctl load …` (the Mac must stay awake). Once the signer sets
weights, stop any other weight setter for the same hotkey (an old cron).

## Checked end to end

On a local subtensor: a miner commits an adapter → the loop indexes it, fetches and lints
it, generates tapes, runs the window and publishes → the signer, with only an ops key, anchors the bundle and sets
the weights through the `Validate` proxy; the weights land on chain (burn 0.2, king 0.8).
