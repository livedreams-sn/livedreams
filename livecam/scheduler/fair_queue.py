"""One miner, one model a window (from `FAIR_QUEUE_FROM_WINDOW` on; owner, 2026-12-29).

A wallet is free and a Hugging Face account takes minutes, so neither identifies a miner on its own. What
these rules do is make a pile of small variations of one model pointless; the registration price is what
limits their number.

* **One model per window** for a coldkey and for a Hugging Face account. Of several commitments of one
  coldkey the newest one that can be read and passes the contract check is evaluated, and the older ones are
  dropped for good. Of several coldkeys that share an account the first in line runs, the others wait.
* **The repository names its miner**: `model.json` holds the committing `hotkey`. A commitment can name any
  repository, so an account counts as the miner's only with that proof. Without it anybody could take the
  turn of another miner by committing a repository of that miner's account.
* **End of the line** for repositories without that hotkey and for accounts (users and organisations) younger
  than `ACCOUNT_MIN_AGE_DAYS` or renamed since the commitment. They are evaluated like everybody else
  whenever the window has free places.
* **A pause without progress**: a measured model that does not beat the miner's best earlier rank by
  `MIN_PROGRESS` costs the miner 1 window, the next one in a row 2, every further one 4. The first model
  never does, nor one that won a duel, nor anything that we failed to measure.

Everything here comes from public data (chain, Hugging Face, published report cards), so another validator
arrives at the same line."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field

ACCOUNT_MIN_AGE_DAYS = 30
MIN_PROGRESS = 0.10  # in rank, as `ranking.tie_margin`: two runs of one model differ by about 0.06
PAUSES = (1, 2, 4)  # windows skipped after the 1st, 2nd, 3rd and every further model without progress
MAX_ACCOUNT_LOOKUPS = 100  # per pass
LOOKUP_BUDGET_S = 120.0


class Account(BaseModel):
    """What Hugging Face publishes about the owner of a repository."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["user", "org", "gone"]  # gone: no account has this name (renamed or deleted)
    id: str = ""  # survives a rename of the account
    created_at: float | None = None


class MinerProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    best_rank: float
    scale: float | None = None  # weight of the requests in that rank; other weights are not comparable
    without_progress: int = Field(default=0, ge=0)
    resumes_in: int = 0  # first window in which this miner is evaluated again


class AccountDirectory(Protocol):
    def get(self, name: str) -> Account | None:
        """None: no answer (an outage). Never a reason to hold a miner back."""
        ...


class HuggingFaceAccounts:
    """Public account data. The creation time is the first four bytes of the account id (a MongoDB ObjectId);
    for users it equals the published `createdAt`, for organisations nothing else is published."""

    def __init__(self, *, base_url: str = "https://huggingface.co", timeout_s: float = 10.0) -> None:
        self._base, self._timeout = base_url.rstrip("/"), timeout_s

    def get(self, name: str) -> Account | None:
        kinds: tuple[tuple[str, Literal["user", "org"]], ...] = (("users", "user"), ("organizations", "org"))
        try:
            for path, kind in kinds:
                url = f"{self._base}/api/{path}/{name}/overview"
                r = httpx.get(url, timeout=self._timeout, follow_redirects=True)
                if r.status_code == 404:
                    continue
                r.raise_for_status()
                oid = str(r.json()["_id"])
                return Account(kind=kind, id=oid, created_at=float(int(oid[:8], 16)))
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None
        return Account(kind="gone")


def account_name(hf_repo: str) -> str:
    """The account a repository belongs to (names are case-insensitive on the Hub)."""
    owner, _, name = hf_repo.partition("/")
    return owner.lower() if name else ""


def miner_keys(coldkey: str, hf_repo: str, accounts: Mapping[str, Account], *, proven: bool) -> list[str]:
    """What identifies the miner behind a commitment: its coldkey and, once its repository names its hotkey,
    the account of the repository."""
    keys = [f"ck:{coldkey}"] if coldkey else []
    name = account_name(hf_repo)
    if proven and name:
        keys.append(f"hf:{name}")
        known = accounts.get(name)
        if known is not None and known.id:
            keys.append(f"hf-id:{known.id}")
    return keys


def goes_last(hf_repo: str, accounts: Mapping[str, Account], *, at: float) -> bool:
    """Whether the account is new, or no longer exists under this name, at the window's cut-off."""
    known = accounts.get(account_name(hf_repo))
    if known is None:
        return False
    return known.created_at is None or at - known.created_at < ACCOUNT_MIN_AGE_DAYS * 86_400


def learn_accounts(names: Iterable[str], accounts: dict[str, Account], directory: AccountDirectory) -> None:
    """Look up the accounts not known yet (the creation time of an account never changes)."""
    until = time.monotonic() + LOOKUP_BUDGET_S
    todo = [n for n in dict.fromkeys(names) if n and (n not in accounts or accounts[n].kind == "gone")]
    for name in todo[:MAX_ACCOUNT_LOOKUPS]:
        if time.monotonic() > until:
            break
        found = directory.get(name)
        if found is not None:
            accounts[name] = found


# ------------------------------------------------------------------------------------- progress


def resumes_in(progress: Mapping[str, MinerProgress], keys: Iterable[str]) -> int:
    """First window in which the miner behind these keys is evaluated again; 0 = no pause."""
    return max((progress[k].resumes_in for k in keys if k in progress), default=0)


def measured_rank(card: Any) -> float | None:
    """The rank a report card proves: 0 for a model that failed the gates or performed nothing, None when no
    call of it was measured."""
    main, screen = getattr(card, "main", None), getattr(card, "screen", None)
    if main is None and screen is None:
        return None
    if main is None or not main.gates_ok or getattr(card, "outcome", "") == "no_action":
        return 0.0
    return float(getattr(card, "rank_value", None) or 0.0)


def note_progress(
    progress: dict[str, MinerProgress], keys: Iterable[str], *, window_id: int, rank: float, won: bool,
    scale: float | None = None,
) -> MinerProgress:  # fmt: skip
    """Take a measured model into the miner's record; the same record goes under every key of the miner.

    `scale`: the weight of the requests in this rank. When it has changed since the miner's last model, the
    record starts anew: a better model must not look worse because the formula changed."""
    keys = tuple(keys)
    before = [progress[k] for k in keys if k in progress and progress[k].scale == scale]
    best = max((p.best_rank for p in before), default=None)
    if best is None or won or rank + 1e-9 >= best + MIN_PROGRESS:
        now = MinerProgress(best_rank=max(rank, best or 0.0), scale=scale)
    else:
        n = max(p.without_progress for p in before) + 1
        now = MinerProgress(
            best_rank=max(best, rank),
            scale=scale,
            without_progress=n,
            resumes_in=window_id + 1 + PAUSES[min(n, len(PAUSES)) - 1],
        )
    for k in keys:
        progress[k] = now.model_copy()
    return now
