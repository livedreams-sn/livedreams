# Consensus between validators

## Every full validator makes its own secret tapes

A full validator generates its own private tapes each window (dialogue, persona portraits, voices, directives) from
its own window seed, so miners cannot prepare for them. Two honest full validators therefore score the same miner on
different tapes, and their measurements differ slightly: a few frames per second, a lip-sync correlation near a
threshold, a judge score on a different directive. The launch policy is built to be robust to that noise:

- gates other than safety need ≥ 2/3 clean sessions, not all of them (a borderline session does not flip the king);
- the ranking uses one value with a fixed duel margin; the crown changes only when a challenger beats the king by
  that margin on the duel and confirmation tapes;
- the payout is a fixed ladder (king 80 % × max(0.25, action / 0.6), the rest burned), so small score differences
  change little unless they change the king.

Validators may still disagree on close calls (for example one crowns a challenger that another keeps below the
margin). That is expected and resolved by Yuma.

## How weights converge (Yuma)

Each validator sets a weight row. Yuma consensus computes, per miner, the stake-weighted consensus weight: weights
above the consensus are clipped to it. Validators whose rows agree with the consensus keep high validator trust and
earn dividends; a validator that consistently disagrees (or sets random weights) loses trust and dividends. With
commit-reveal, rows are revealed only after the epoch, so validators cannot copy each other.

For LiveCam this means: when full validators agree on the king — the normal case for a clear winner — their rows are
nearly identical (same ladder, same burn hotkey). When they disagree on a close call, the stake-weighted majority
decides, and the outlier's extra weight is clipped. Followers add stake to the primary's verified decision without
running GPUs; because they recompute it, a primary that published a decision not supported by its own evidence
would lose its followers immediately (they fall back to their own last vector).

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
