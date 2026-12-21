"""Typed failure classes for evaluation (validator-best-practices §2.4, P0-3).

- `MinerFault`: the artifact crashed, hung, broke the protocol or produced garbage → counts against the
  miner.
- `InfraFault`: our side (Lium API/SSH, R2, Venice, validator bug before the artifact ran) → free retry, at
  most `MAX_INFRA_ATTEMPTS`, then held for a human; never a score.
- `NoCapacity`: the declared setup cannot be rented within the price cap right now → deferred, never a
  score.

Evaluators raise these explicitly at their stage boundaries. `classify_exception` maps anything else:
transport, timeouts, HTTP 5xx/408/429 and storage errors anywhere in the `__cause__` chain are infra;
everything else that escapes an evaluator while the miner's artifact is involved is treated as a miner
fault (closing the "refund-fraud" surface: a broken artifact cannot hide behind an exception), unless the
evaluator runs the artifact out of process and types every miner failure itself (`untyped="infra"`, A2).
"""

from __future__ import annotations

from typing import Literal

FaultKind = Literal["miner", "infra", "no_capacity"]
MAX_INFRA_ATTEMPTS = 3


class EvaluationFault(RuntimeError):
    kind: FaultKind = "miner"


class MinerFault(EvaluationFault):
    kind: FaultKind = "miner"


class InfraFault(EvaluationFault):
    kind: FaultKind = "infra"


class NoCapacity(EvaluationFault):
    kind: FaultKind = "no_capacity"


def _chain(exc: BaseException) -> list[BaseException]:
    out: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in out and len(out) < 16:
        out.append(cur)
        cur = cur.__cause__ or cur.__context__
    return out


def is_typed(exc: BaseException) -> bool:
    """Does the exception (or its cause chain) carry an explicit fault class?"""
    return any(isinstance(e, EvaluationFault) for e in _chain(exc))


def classify_exception(exc: BaseException, *, untyped: FaultKind = "miner") -> FaultKind:
    """Fault class of an exception; `untyped` for one that carries none and is no known infra error. An
    evaluator whose artifact never runs in-process (the Lium remote evaluator: every miner failure is typed on
    the node) passes "infra": an untyped exception there is our bug or a third party's (A2)."""
    for e in _chain(exc):
        if isinstance(e, EvaluationFault):
            return e.kind
    for e in _chain(exc):
        mod = type(e).__module__ or ""
        name = type(e).__name__
        if mod.startswith(("httpx", "botocore", "boto3", "urllib3", "requests")):
            return "infra"
        if name in ("JudgeUnavailableError", "R2Unavailable", "BudgetExceeded"):
            return "no_capacity" if name == "BudgetExceeded" else "infra"
        if name == "LiumApiError":
            lium_status = int(getattr(e, "status_code", 0) or 0)
            return "no_capacity" if lium_status == 409 else "infra"
        status = getattr(e, "status_code", None)
        if isinstance(status, int) and (status >= 500 or status in (408, 429)):
            return "infra"
    return untyped
