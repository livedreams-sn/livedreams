# Becoming a validator on SN136 (LiveCam): chain steps

Everything here runs on **your own machine with your own keys**, never on the validator server. `btcli` ships with
`bittensor==11.3.14` (`uv sync` installs it into `.venv/bin/btcli`). Run every transaction with `--dry-run` first: it
prints the fee and the effects without sending anything.

Live SN136 state to check before you start (read-only):

```bash
.venv/bin/btcli query burn --netuid 136 --network finney --json           # registration burn (TAO)
.venv/bin/btcli query weights-rate-limit --netuid 136 --network finney --json
.venv/bin/btcli subnets show 136 --network finney                          # neurons, validator permits, stakes
```

On 2026-12-22: 43 neurons, 3 validator permits, `MaxAllowedValidators` 64, tempo 360, commit-reveal weights on
(reveal period 1), `WeightsVersionKey` 7.

**A permit needs a stake weight of at least 1000** (the chain's `StakeThreshold`). Stake weight = SN136 alpha + 0.18 ×
TAO staked on root, on the same hotkey. Below 1000 the hotkey gets no permit and its weights do not count, even
with free validator slots. At the alpha price of 2026-12-22 (0.0089 TAO) 1000 alpha cost about 9 TAO plus slippage.

## 1. Keys

```bash
.venv/bin/btcli wallet new-coldkey --wallet my-validator                     # offline machine; back up the mnemonic
.venv/bin/btcli wallet new-hotkey  --wallet my-validator --wallet-hotkey validator
.venv/bin/btcli wallet new-coldkey --wallet my-ops                           # the key the server will hold
.venv/bin/btcli wallet new-hotkey  --wallet my-ops --wallet-hotkey default
```

The validator's coldkey holds the stake and never leaves your machine. The server gets only the **ops** key, which
the validator hotkey authorises through a `Validate` proxy (weights, commitments, axon; no stake, transfers, keys,
child keys or take).

## 2. Register the validator hotkey on netuid 136

```bash
.venv/bin/btcli tx burned-register --netuid 136 --wallet my-validator --wallet-hotkey validator \
  --max-burn-tao <ceiling> --network finney --dry-run
```

Drop `--dry-run` once the plan shows the burn you expect. Registration is MEV-shielded by default; the coldkey needs a
little free TAO beyond the burn for the carrier fee.

## 3. Stake for the permit

```bash
.venv/bin/btcli tx add-stake --netuid 136 --hotkey <validator-hotkey-ss58> --amount-tao <tao> \
  --wallet my-validator --network finney --dry-run
```

The stake buys SN136 alpha (slippage protection is on by default). The permit follows at the next epoch
(`btcli subnets show 136` lists it) once the stake weight is 1000 or more.

## 4. Hand the weight calls to the ops key (Validate proxy)

Fund the validator **hotkey** with ~0.1 TAO first (proxy deposit + fee): the proxy is granted from the hotkey itself.

```bash
.venv/bin/btcli tx add-proxy --delegate <ops-hotkey-ss58> --proxy-type Validate --from-hotkey \
  --wallet my-validator --wallet-hotkey validator --network finney --dry-run
```

On the server only the ops wallet exists (`BT_WALLET=my-ops`, `BT_WALLET_HOTKEY=default`,
`BT_WALLET_PATH=/var/lib/livecam-validator/.bittensor/wallets`, owner `livecam`, mode 700). The validator sets weights
**for** your validator hotkey: `livecam weights set … --proxy-for <validator-hotkey-ss58>`.

## 5. Server, stack, follow

- Install the server: [install.md](install.md) (full validator) or [follower.md](follower.md) (CPU-only auditor).
- Prove your stack is the pinned one before you set any weight:
  `livecam validator manifest --check --stack` must print `"ok": true` for both checks (same models, policy, package
  versions, one OpenCV build, CV asset hashes). A drift there changes measurements, so your weights would drift too.
- Miner code runs only inside the node sandbox (`sandbox-v1`, see `docs/scoring-policy.md` §6d); the check
  refuses code that does not sandbox it.

## What you need from the subnet team

Nothing private. Miners commit public Hugging Face revisions, so every validator fetches the same artifacts itself.
The code, the policy hash and the models are in this repository. The primary's window bundles are served at
`https://arena.livedreams.ai/windows/<id>/`. Until the first window is anchored on chain a follower reports
`no bundle commitment by the primary` and sends nothing; that is expected.

Watch the repository releases: a new scoring policy is announced at least 14 days ahead with a new manifest. A
follower with an old manifest refuses the new policy and keeps its last weights until you update it.
