"""Deterministic paired block bootstrap with Holm multiple-testing adjustment (TZ §7.5)."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_RESAMPLES = 10_000
DEFAULT_ALPHA = 0.05


@dataclass(frozen=True)
class BootstrapResult:
    """Paired difference confidence interval from two-level block bootstrap."""

    mean_diff: float
    lcb: float
    ucb: float
    alpha_effective: float
    n_resamples: int
    n_tapes: int
    n_segments: int


def _seed_to_int(seed: str) -> int:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "big")


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def paired_block_bootstrap(
    king_tapes: Sequence[Sequence[float]],
    challenger_tapes: Sequence[Sequence[float]],
    *,
    seed: str,
    n_resamples: int = DEFAULT_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    num_hypotheses: int = 1,
) -> BootstrapResult:
    """Two-level paired block bootstrap across tapes and 60-s segments.

    Resamples tapes with replacement, and within each drawn tape resamples its paired
    60-s segment diffs (challenger - king) with replacement. Uses Holm-Bonferroni
    adjusted confidence level `alpha / max(1, num_hypotheses)`.

    Implemented in pure Python stdlib (`random.Random` + SHA-256 seed) so audit replay
    is bit-for-bit identical across architectures without GPU or BLAS drift.
    """
    if len(king_tapes) != len(challenger_tapes):
        raise ValueError(f"Tape count mismatch: king={len(king_tapes)} vs challenger={len(challenger_tapes)}")
    if not king_tapes:
        raise ValueError("At least one tape is required for paired bootstrap")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    paired_diffs: list[list[float]] = []
    total_segments = 0
    for idx, (k_segs, c_segs) in enumerate(zip(king_tapes, challenger_tapes, strict=True)):
        if len(k_segs) != len(c_segs):
            raise ValueError(
                f"Segment count mismatch on tape {idx}: king={len(k_segs)} vs challenger={len(c_segs)}"
            )
        if not k_segs:
            raise ValueError(f"Tape {idx} has zero segments")
        diffs = [float(c) - float(k) for k, c in zip(k_segs, c_segs, strict=True)]
        paired_diffs.append(diffs)
        total_segments += len(diffs)

    n_tapes = len(paired_diffs)
    observed_mean = sum(sum(d) for d in paired_diffs) / total_segments

    rng = random.Random(_seed_to_int(seed))
    randrange = rng.randrange
    samples: list[float] = []
    append = samples.append

    for _ in range(n_resamples):
        acc = 0.0
        cnt = 0
        for _t in range(n_tapes):
            tape_diffs = paired_diffs[randrange(n_tapes)]
            m = len(tape_diffs)
            for _s in range(m):
                acc += tape_diffs[randrange(m)]
            cnt += m
        append(acc / cnt)

    samples.sort()
    alpha_eff = alpha / max(1, num_hypotheses)
    # Two-sided CI at (1 - alpha_eff) gives conservative 95%+ LCB/UCB with Holm adjustment
    lcb = _quantile(samples, alpha_eff / 2.0)
    ucb = _quantile(samples, 1.0 - alpha_eff / 2.0)

    return BootstrapResult(
        mean_diff=round(observed_mean, 6),
        lcb=round(lcb, 6),
        ucb=round(ucb, 6),
        alpha_effective=round(alpha_eff, 8),
        n_resamples=n_resamples,
        n_tapes=n_tapes,
        n_segments=total_segments,
    )
