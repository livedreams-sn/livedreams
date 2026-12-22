# Consensus between validators

## Every full validator makes its own secret tapes

A full validator generates its own private tapes each window (dialogue, persona portraits, voices, directives) from
its own window seed, so miners cannot prepare for them. Two honest full validators therefore score the same miner on
different tapes, and their measurements differ slightly: a few frames per second, a lip-sync correlation near a
threshold, a judge score on a different directive. The launch policy is built to be robust to that noise:

- gates other than safety need ≥ 2/3 clean sessions, not all of them (a borderline session does not flip the king);
- the ranking uses one value with a fixed duel margin; the crown changes only when a challenger beats the king by
  that margin on the duel and confirmation tapes;
- the payout is a fixed ladder (king 80 % × max(0.25, action / 0.6), former kings up to 15 % and 5 %, the rest
  burned), so small score differences change little unless they change the king.

Validators may still disagree on close calls (for example one crowns a challenger that another keeps below the
margin). That is expected and resolved by Yuma.

## How weights converge (Yuma)

Each validator sets a weight row. Yuma consensus computes, per miner, the stake-weighted consensus weight: weights
above the consensus are clipped to it. Validators whose rows agree with the consensus keep high validator trust and
earn dividends; a validator that consistently disagrees (or sets random weights) loses trust and dividends. With
commit-reveal, rows are revealed only after the epoch, so validators cannot copy each other.

For LiveCam this means: when full validators agree on the king (the normal case for a clear winner), their rows are
nearly identical (same ladder, same burn hotkey). When they disagree on a close call, the stake-weighted majority
decides, and the outlier's extra weight is clipped. Followers add stake to the primary's verified decision without
running GPUs. They recompute it, so a primary whose decision does not follow from its own published evidence loses
its followers at once: they fall back to their own last vector.

## Where the network stands today

On 2026-12-22 the primary validator holds about 75 % of the subnet's alpha stake. Yuma's majority threshold is 50 %, so
the primary's row alone is the consensus. In practice:

- a validator that names another king is clipped to the primary's row and loses validator trust and dividends for the
  part that differs, even when its own measurement is right;
- several honest full validators do not yet outvote a wrong primary. They make the error visible: their own published
  windows show different measurements for the same public artifact;
- what followers can prove is that the decision follows from the published evidence. They cannot prove that the
  evidence is a true measurement: the recordings are not public.

This changes only when other validators hold more stake together than the primary.

## Several full validators at once

They do not get in each other's way:

- **Artifacts.** Everyone fetches the same public Hugging Face revision. No miner key and no shared mirror is involved.
- **Tapes, storage, nodes, chain state.** Each validator has its own secret, buckets, GPU account and on-chain
  commitment. Do not share a GPU account between two validators ([install.md](install.md#1-configure)).
- **CPU differences.** The CV metrics of the same recording can differ in the fourth decimal or later between CPUs. We
  measured 12 recordings on an AVX-512 server and again on an AVX2 machine: 7 values differed slightly, none of
  the 228 gate results changed. On 3 of these recordings an Intel and an AMD machine, both AVX2, gave identical
  values. This only matters for a value right at a threshold.

A **new** full validator needs time to agree with the others. It starts with an empty ladder, so it knows no king, and
it works through all past commitments, oldest first, 8 per day. Until it has measured the current king, its own first
king can be a different one. Its weights would then disagree with the consensus for days.

## Which mode to run

1. **Start as a follower.** Its weights are the verified decision of the primary, so it keeps full validator trust. It
   costs only a small VPS.
2. **Add a full validator without a signer.** Run the window loop on a second host and publish to your own bucket, while
   the follower keeps setting the weights of your hotkey. Compare your windows with the primary's.
3. **Let your own windows set the weights** (the signer instead of the follower, never both) once your king has been the
   same as the primary's for several windows. From then on you accept that a disagreement costs dividends.

## Why models, precision and policy are pinned

Scores come from three places, and all three must be identical across validators for scores to be comparable:

- **Judges** (`must_match`): the same model at a different quantisation (BF16 vs FP8 vs 4-bit), a different sampling
  setting or another provider's silently updated model gives different directive scores and visual verdicts.
  The manifest fixes model id, revision, precision and parameters (temperature 0, seed 7, JSON mode).
- **CV models** (`must_match`): the gates (face presence, full body, liveness, lip-sync, technical floor) are
  calibrated on the exact MediaPipe / YuNet / SFace / TOPIQ / MUSIQ files, pinned by SHA-256. Another file version
  moves gate values across thresholds.
- **Policy** (`must_match`): gate thresholds, axis weights, eligibility, ranking, pay and the ratchet schedule are
  one versioned config whose SHA-256 is in every bundle. A follower only accepts the hashes in its manifest; policy
  changes are announced at least 14 days ahead with a new manifest.
- **Node class** (`must_match`): the node-probe reference decides which rented GPU nodes are fast enough to score
  on. A validator that scored real-time models on slower nodes would fail miners that pass elsewhere.

Tape-generation models (`tape_generation`) only need to match for comparable difficulty, because tapes are secret
per validator anyway.

## Weights never move because of a validator's own failure

Every validator (full or follower) re-submits its last on-chain vector when it cannot produce a verified decision
(provider down, judge failure, storage error, missing anchor, hash mismatch). It never zeroes weights and never burns
the miner share because of its own blindness; burning happens only as a verified window decision ("no eligible
candidate").
