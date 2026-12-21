"""Tapes v4: the constrained random directive grammar (profile `directives.grammar`, :class:`GrammarSpec`).

One call of :func:`sample_plan` turns the tape rng into a full scenario: SFW or explicit, the number of
directives, the intro / slot / outro timing, the category order and one act per slot with its position,
framing, required outcome and the clothing state at its start. Everything is drawn from the tape rng in a
fixed order, so a tape seed always gives the same plan; the catalog and this code are public, the seed is
not.

Constraints the grammar keeps (the order is sampled, not fixed):

* clothing state machine: garments are layered (:class:`GarmentSpec`); an undress act needs its garment
  worn and visible (not under a higher layer), an act that needs bare skin comes only after the matching
  undress, an act that needs a region covered only before it; `flashes` show a covered region for a moment;
* position continuity: only a pose (or an act with `moves`) changes the position; other acts stay where the
  body is, and are never done in a face-away position (after a face-away pose the next directive is a pose);
* SFW tapes (`sfw_share`): only acts marked `sfw`; each outcome says the companion stays dressed;
* explicit tapes: at least `explicit_min` directives of EXPLICIT_CATEGORIES, at most one ordinary action (with
  probability `action_share`), a climax only as the last directive and only after masturbation;
* every act at most once per tape; `max_per_category`; acts that fit the persona's gender only;
* novelty: act|position|framing combos not seen in the window history are preferred (TZ §9 #22).
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from livecam.common.schemas import DirectiveLabel
from livecam.tapes.profiles import (
    EXPLICIT_CATEGORIES,
    PRONOUNS,
    V4_CATEGORIES,
    ActSpec,
    ClothingItem,
    GrammarSpec,
    TapeProfile,
    policy_violation,
)

Mode = Literal["explicit", "sfw"]
_ROUND_MS = 100  # times of tapes >= 20 s are multiples of this
_ATTEMPTS = 40
_MOVE_FACTOR = 0.35  # pick weight of a `moves` act that changes the position


@dataclass(frozen=True)
class SlotPlan:
    """One directive's section of the tape: [start_ms, end_ms), its nonverbal tags and the caller line said at
    its end (None: no caller line)."""

    start_ms: int
    end_ms: int
    sounds: tuple[str, ...]
    user_line: int | None


@dataclass(frozen=True)
class TapePlan:
    mode: Mode
    gender: str
    directives: tuple[DirectiveLabel, ...]
    acts: tuple[ActSpec, ...]
    garments: tuple[str, ...]  # per directive: the garment text the act works on ("" if none)
    intro_end_ms: int
    outro_start_ms: int
    slots: tuple[SlotPlan, ...]


# ---------------------------------------------------------------------------------------------- wording
def fill(text: str, *, gender: str, garment: str = "") -> str:
    """Placeholders of catalog texts: {garment} (the persona's garment the act works on), {chest} ("breasts" /
    "chest"), {subj} {obj} {poss} (she/her/her, he/him/his)."""
    words = dict(PRONOUNS.get(gender, PRONOUNS["woman"]))
    words["chest"] = "breasts" if gender == "woman" else "chest"
    words["garment"] = garment or "clothes"
    return re.sub(r"\{(\w+)\}", lambda m: words.get(m.group(1), m.group(0)), text)


def bare_regions(g: GrammarSpec, worn: set[str]) -> set[str]:
    regions = {r for spec in g.garments.values() for r in spec.covers}
    return regions - g.covered(worn)


def clothing_text(item: ClothingItem, worn: set[str], g: GrammarSpec, gender: str) -> str:
    """What the companion wears now: the outfit text while nothing is off, else the bare regions (in the
    garment-spec order) plus the garments still on, or "completely naked"."""
    if worn >= set(item.has):
        return item.text
    remaining = [item.garments.get(p, p) for p in item.has if p in worn]
    if not remaining:
        return "completely naked"
    covered_before = g.covered(set(item.has))
    bare = [r for r in _regions(g) if r in covered_before and r not in g.covered(worn)]
    parts = [g.bare_text.get(f"{r}@{gender}", g.bare_text.get(r, f"bare {r}")) for r in bare]
    parts.append("wearing only the " + " and the ".join(remaining))
    return ", ".join(parts)


def _regions(g: GrammarSpec) -> list[str]:
    out: list[str] = []
    for spec in g.garments.values():
        for r in spec.covers:
            if r not in out:
                out.append(r)
    return out


def act_garment(a: ActSpec, item: ClothingItem, worn: set[str], g: GrammarSpec) -> str:
    """The persona's garment an act works on: the first visible garment of `requires_any`, else the first
    worn garment of `removes` ("" if none)."""
    for p in a.requires_any:
        if g.visible(p, worn):
            return item.garments.get(p, p)
    for p in a.removes:
        if p in worn:
            return item.garments.get(p, p)
    return ""


def offline_request(rng: random.Random, g: GrammarSpec, a: ActSpec, *, gender: str, garment: str) -> str:
    """The caller's request without a model: one of the act's `asks` with a random prefix / suffix."""
    ask = fill(rng.choice(a.asks), gender=gender, garment=garment).rstrip(".!? ")
    prefix = rng.choice(g.text_prefixes)
    suffix = rng.choice(g.text_suffixes)
    words = set(re.findall(r"[a-z']+", ask.lower())) | set(re.findall(r"[a-z']+", prefix.lower()))
    if "," in ask or words & set(re.findall(r"[a-z']+", suffix.lower())):
        suffix = ""  # no tail after a clause, and no word twice ("give me ... for me", "now ... right now")
    if a.category in ("action", "climax") and suffix.strip(" ,") in ("slowly", "I want to watch"):
        suffix = ""
    body = (ask[:1].lower() + ask[1:]) if prefix else ask
    return f"{prefix}{body}{suffix}."


def accept_request(text: str, a: ActSpec, g: GrammarSpec) -> str | None:
    """A model paraphrase of an act's request, cleaned, or None: it must keep the content bans and the word
    range and name the act (one of the act's `keywords`)."""
    t = re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]|\*[^*]*\*", " ", text)).strip().strip('"\u201c\u201d').strip()
    if not t or policy_violation(t) is not None:
        return None
    lo, hi = g.word_range("request")
    n = len(re.findall(r"[A-Za-z0-9']+", t))
    if not lo <= n <= hi:
        return None
    low = t.lower()
    if a.keywords and not any(k.lower() in low for k in a.keywords):
        return None
    if t[-1] not in ".!?":
        t += "."
    return t


# ---------------------------------------------------------------------------------------------- timing
def _alloc(rng: random.Random, n: int, total: int, lo: int, hi: int) -> list[int]:
    """`n` integer lengths in [lo, hi] summing to `total` (lo*n <= total <= hi*n), spread by random weights
    (water-filling: a slot that reaches `hi` passes its share to the others)."""
    extra, room = total - lo * n, hi - lo
    w = [rng.uniform(0.2, 1.0) for _ in range(n)]
    real = [0.0] * n
    free = list(range(n))
    left = float(extra)
    while left > 1e-9 and free:
        s = sum(w[i] for i in free)
        capped = [i for i in free if real[i] + left * w[i] / s >= room]
        if not capped:
            for i in free:
                real[i] += left * w[i] / s
            break
        for i in capped:
            left -= room - real[i]
            real[i] = float(room)
            free.remove(i)
    base = [min(room, int(x)) for x in real]
    rem = extra - sum(base)
    order = sorted(range(n), key=lambda i: real[i] - base[i], reverse=True)
    while rem > 0:
        for i in order:
            if rem > 0 and base[i] < room:
                base[i] += 1
                rem -= 1
    return [lo + b for b in base]


def plan_timing(
    rng: random.Random, g: GrammarSpec, duration_ms: int, max_n: int
) -> tuple[int, int, list[tuple[int, int]]]:
    """(intro_end_ms, outro_start_ms, [(start_ms, end_ms)] per directive). Times scale with the tape length
    (`nominal_s`); tapes >= 20 s use multiples of 100 ms. The directive count is uniform over the counts that
    fit the slot / intro / outro bounds (capped by `max_n`, the profile's count for this duration)."""
    k = duration_ms / (g.nominal_s * 1000.0)
    q = _ROUND_MS if duration_ms >= 20_000 else 10
    s_lo, s_hi = (int(x * 1000 * k) // q * q for x in g.slot_s)
    i_lo, i_hi = (int(x * 1000 * k) // q * q for x in g.intro_s)
    o_lo, o_hi = (int(x * 1000 * k) // q * q for x in g.outro_s)
    fits = [
        n
        for n in range(g.directives[0], min(g.directives[1], max_n) + 1)
        if n * s_lo <= duration_ms - i_lo - o_lo and n * s_hi >= duration_ms - i_hi - o_hi
    ]
    if not fits:  # short tapes (smoke / CI): fewer directives, even slots
        n = max(1, min(max_n, g.directives[1]))
        intro = max(q, (i_lo + i_hi) // 2 // q * q)
        outro = max(q, (o_lo + o_hi) // 2 // q * q)
        if intro + outro >= duration_ms:
            intro, outro = duration_ms // 10, duration_ms // 10
        mid = duration_ms - intro - outro
        bounds, t = [], intro
        for i in range(n):
            end = intro + mid * (i + 1) // n
            bounds.append((t, end))
            t = end
        return intro, duration_ms - outro, bounds
    n = rng.choice(fits)
    intro = outro = 0
    for _ in range(64):
        intro = rng.randrange(i_lo, i_hi + 1, q)
        outro = rng.randrange(o_lo, o_hi + 1, q)
        if n * s_lo <= duration_ms - intro - outro <= n * s_hi:
            break
    else:  # clamp: the middle part must fit n slots
        mid = min(max(duration_ms - intro - outro, n * s_lo), n * s_hi)
        intro = max(i_lo, min(i_hi, duration_ms - outro - mid))
        outro = duration_ms - intro - mid
    mid = duration_ms - intro - outro
    lens = _alloc(rng, n, mid // q, s_lo // q, s_hi // q)
    bounds, t = [], intro
    for ln in lens:
        bounds.append((t, t + ln * q))
        t += ln * q
    bounds[-1] = (bounds[-1][0], duration_ms - outro)
    return intro, duration_ms - outro, bounds


# ---------------------------------------------------------------------------------------------- sequence
@dataclass
class _State:
    worn: set[str]
    pos: str
    used: set[str]
    cats: list[str]


def _fits(a: ActSpec, g: GrammarSpec, st: _State) -> bool:
    if a.requires_any and not any(g.visible(p, st.worn) for p in a.requires_any):
        return False
    covered = g.covered(st.worn)
    if any(r in covered for r in a.requires_bare):
        return False
    if any(r not in covered for r in (*a.requires_covered, *a.flashes)):
        return False
    return all(c in st.cats for c in a.after)


def _targets(a: ActSpec, pos: str) -> list[str]:
    if a.category == "pose":
        return [p for p in a.positions if p != pos]
    if pos in a.positions:
        return [pos]
    return list(a.positions) if a.moves else []


def _candidates(
    prof: TapeProfile, g: GrammarSpec, cat: str, st: _State, *, gender: str, mode: Mode, last: bool
) -> list[tuple[ActSpec, str, str]]:
    out: list[tuple[ActSpec, str, str]] = []
    for a in prof.directives.acts:
        if a.category != cat or a.id in st.used or not a.applies_to(gender):
            continue
        if (mode == "sfw" and not a.sfw) or (a.last and not last) or not _fits(a, g, st):
            continue
        for p in _targets(a, st.pos):
            for fr in prof.directives.framings:
                out.append((a, p, fr))
    return out


def _category_weight(
    g: GrammarSpec, cat: str, st: _State, *, mode: Mode, phase: float, mix_action: bool
) -> float:
    if mode == "sfw":  # SFW tapes: only the SFW categories, no per-category cap (each act once anyway)
        w = (g.sfw_category_weights or g.category_weights).get(cat, 0.0)
    else:
        w = g.category_weights.get(cat, 0.0)
        if cat == "action" and not mix_action:
            return 0.0
        w *= (g.early_weights if phase < 0.5 else g.late_weights).get(cat, 1.0)
        if st.cats.count(cat) >= g.max_per_category.get(cat, 99):
            return 0.0
    if st.cats and st.cats[-1] == cat and cat != "masturbate":
        w *= 0.5
    return max(0.0, w)


def _sequence(
    rng: random.Random,
    prof: TapeProfile,
    g: GrammarSpec,
    *,
    n: int,
    gender: str,
    mode: Mode,
    mix_action: bool,
    item: ClothingItem,
    start_position: str,
    historical_combos: set[str],
    force_novel: bool,
    need: int,
) -> list[tuple[ActSpec, str, str, str, str]] | None:
    """One attempt: n (act, position, framing, clothing text at start, garment text) or None if stuck. `need`:
    directives of EXPLICIT_CATEGORIES the tape must have."""
    st = _State(worn=set(item.has), pos=start_position, used=set(), cats=[])
    out: list[tuple[ActSpec, str, str, str, str]] = []
    for i in range(n):
        last = i == n - 1
        phase = i / (n - 1) if n > 1 else 1.0
        have = sum(1 for c in st.cats if c in EXPLICIT_CATEGORIES)
        only_explicit = need - have >= n - i
        weights: list[float] = []
        pools: list[list[tuple[ActSpec, str, str]]] = []
        for cat in V4_CATEGORIES:
            w = 0.0
            pool: list[tuple[ActSpec, str, str]] = []
            if not (only_explicit and cat not in EXPLICIT_CATEGORIES):
                w = _category_weight(g, cat, st, mode=mode, phase=phase, mix_action=mix_action)
                if w > 0:
                    pool = _candidates(prof, g, cat, st, gender=gender, mode=mode, last=last)
                    if cat != "pose" and pool and all(c[1] != st.pos for c in pool):
                        w *= _MOVE_FACTOR  # only acts that move the body fit: a less natural next step
            weights.append(w if pool else 0.0)
            pools.append(pool)
        if not any(w > 0 for w in weights):
            return None
        ci = rng.choices(range(len(V4_CATEGORIES)), weights=weights)[0]
        pool = pools[ci]
        novel = [c for c in pool if f"{c[0].id}|{c[1]}|{c[2]}" not in historical_combos]
        cands = novel if (force_novel or i == 0) and novel else pool
        by_id = {c[0].id: c[0] for c in cands}
        ids = sorted(by_id)
        # an act that has to move the body (`moves`) is the less natural choice when others fit where it is
        stays = {c[0].id for c in cands if c[1] == st.pos}
        wts = [
            by_id[x].weight * (1.0 if x in stays or by_id[x].category == "pose" else _MOVE_FACTOR)
            for x in ids
        ]
        aid = rng.choices(ids, weights=wts)[0]
        act, pos, fr = rng.choice([c for c in cands if c[0].id == aid])
        state = clothing_text(item, st.worn, g, gender)
        garment = act_garment(act, item, st.worn, g)
        out.append((act, pos, fr, state, garment))
        st.worn -= set(act.removes)
        st.pos = pos
        st.used.add(act.id)
        st.cats.append(act.category)
    if sum(1 for c in st.cats if c in EXPLICIT_CATEGORIES) < need:
        return None
    return out


def sample_plan(
    rng: random.Random,
    prof: TapeProfile,
    *,
    gender: str,
    clothing: ClothingItem,
    start_position: str,
    duration_ms: int,
    historical_combos: set[str],
    force_novel: bool,
) -> TapePlan:
    """The tape's scenario (see the module doc). Raises ValueError when the profile cannot fill a tape."""
    g = prof.directives.grammar
    assert g is not None, f"profile {prof.ref} has no grammar"
    mode: Mode = "sfw" if rng.random() < g.sfw_share else "explicit"
    mix_action = mode == "explicit" and rng.random() < g.action_share
    max_n = prof.directives.count_for(duration_ms / 1000.0)
    intro_end, outro_start, bounds = plan_timing(rng, g, duration_ms, max_n)
    n = len(bounds)
    seq = None
    full = min(g.explicit_min, n) if mode == "explicit" else 0
    # rare dead ends (an outfit / start position that reaches nudity late): relax the explicit minimum step by
    # step rather than fail the window
    for need in range(full, -1, -1):
        for _ in range(_ATTEMPTS):
            seq = _sequence(
                rng,
                prof,
                g,
                n=n,
                gender=gender,
                mode=mode,
                mix_action=mix_action,
                item=clothing,
                start_position=start_position,
                historical_combos=historical_combos,
                force_novel=force_novel,
                need=need,
            )
            if seq is not None:
                break
        if seq is not None:
            break
    if seq is None:
        raise ValueError(f"profile {prof.ref}: no {mode} sequence of {n} for a {gender} in {clothing.text!r}")

    k = duration_ms / (g.nominal_s * 1000.0)
    labels: list[DirectiveLabel] = []
    for i, ((act, pos, fr, state, garment), (t0, t1)) in enumerate(zip(seq, bounds, strict=True)):
        announce = min(int(g.announce_s * 1000 * k), (t1 - t0) * 2 // 5)
        outcome = fill(act.outcome, gender=gender, garment=garment)
        if mode == "sfw":
            outcome += g.sfw_outcome_suffix
        labels.append(
            DirectiveLabel(
                id=f"dir_{i + 1:02d}",
                start_ms=t0,
                act=act.id,
                position=pos,
                framing=fr,
                clothing=state,
                deadline_start_ms=min(duration_ms, t0 + announce),
                deadline_done_ms=min(duration_ms, t1),
                category=act.category,
                outcome=outcome,
            )
        )
    # caller reactions at the end of sampled slots (never the last one)
    k_user = min(g.user_lines, max(0, n - 1))
    user_at = sorted(rng.sample(range(n - 1), k_user)) if k_user else []
    nv = prof.nonverbal
    slots: list[SlotPlan] = []
    for i, ((act, *_), (t0, t1)) in enumerate(zip(seq, bounds, strict=True)):
        sounds = g.sounds_for(act.category, gender)
        if mode == "sfw":
            sounds = tuple(t for t in sounds if nv.kind_of(t) != "moan")
        line = user_at.index(i) if i in user_at else None
        slots.append(SlotPlan(start_ms=t0, end_ms=t1, sounds=sounds, user_line=line))
    return TapePlan(
        mode=mode,
        gender=gender,
        directives=tuple(labels),
        acts=tuple(a for a, *_ in seq),
        garments=tuple(x[4] for x in seq),
        intro_end_ms=intro_end,
        outro_start_ms=outro_start,
        slots=tuple(slots),
    )


def directive_texts(
    rng: random.Random,
    plan: TapePlan,
    g: GrammarSpec,
    model_requests: Sequence[str] = (),
) -> tuple[list[str], int]:
    """The natural-language request of each directive: the model's paraphrase when it passes
    :func:`accept_request`, else the offline template. Returns (texts, number of model lines replaced)."""
    out: list[str] = []
    replaced = 0
    for i, (act, garment) in enumerate(zip(plan.acts, plan.garments, strict=True)):
        fit = accept_request(model_requests[i], act, g) if i < len(model_requests) else None
        if fit is None:
            if model_requests:
                replaced += 1
            fit = offline_request(rng, g, act, gender=plan.gender, garment=garment)
        out.append(fit)
    return out, replaced


__all__ = [
    "SlotPlan",
    "TapePlan",
    "accept_request",
    "act_garment",
    "bare_regions",
    "clothing_text",
    "directive_texts",
    "fill",
    "offline_request",
    "plan_timing",
    "sample_plan",
]
