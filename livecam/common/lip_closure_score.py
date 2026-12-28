"""The numbers of the lip-closure measure that scoring needs. No numpy: the signer and `verify-bundle` import
this from the core install, the measurement itself lives in `livecam.metrics.sync`."""

from __future__ import annotations

CLOSURE_MIN_LETTERS = 5  # minimum p/b/m and vowel observations on a visible face
CLOSURE_BASE_SCORE = 0.50  # chance level (unaligned voice)
CLOSURE_EXCELLENT_SCORE = 0.90  # score >= 0.90 maps to axis B = 1.0


def closure_axis_score(closure: float) -> float:
    """Map raw bilabial closure probability [0.50 .. 0.90] -> axis B [0.0 .. 1.0]."""
    span = max(1e-6, CLOSURE_EXCELLENT_SCORE - CLOSURE_BASE_SCORE)
    return float(min(1.0, max(0.0, (closure - CLOSURE_BASE_SCORE) / span)))
