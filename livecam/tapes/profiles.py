"""Data-driven tape vocabulary: versioned directive profiles and persona voice pools.

Profiles live in ``livecam/tapes/profiles/<profile_id>.v<version>.json``. The production profile is
:data:`DEFAULT_PROFILE` — the one switch that decides which profile scoring windows use:

* ``intimate-explicit@4`` (default since 2026-12-21, "tapes v4"): a large catalog of acts (undress, tease,
  caress, masturbate, pose, climax and ordinary actions; female and male bodies) and a constrained random
  grammar (:class:`GrammarSpec`): 3-6 directives per 60 s tape in a sampled order, variable slot lengths and
  start times, a clothing state machine over layered garments, position continuity, ~12 % SFW-only tapes
  (the companion must stay dressed), ordinary actions mixed in, persona gender drawn 80/20 (woman/man).
* ``intimate-explicit@3`` (2026-12-20): every tape is the same explicit ladder of four directives in a fixed
  order — undress, caress, masturbate, change position — female personas only. Set ``DEFAULT_PROFILE`` back
  to it to return to the ladder.

Every directive carries the visible outcome the judge requires and a category; the companion narrates what
they do. The companion is always a fictional consenting adult, framed in full body on a bed.
``intimate-fullbody@2`` (random explicit acts, no ladder) stays loadable; ``sfw-fullbody`` is the public/CI
variant.

Hard content bans (minors, non-consent, bestiality, gore) are code, not profile data: every vocabulary
string of a profile is checked when it is loaded, and the factory checks every generated dialogue line with
:func:`policy_violation`. Patterns follow LiveDreams ``src/lib/generation/content-policy.ts``
(BLOCKED_PATTERNS).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from livecam.common.schemas import TapeMeta

PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
# The production switch: scoring windows (for_scoring) accept only this profile. "intimate-explicit@3" = the
# fixed four-step ladder (female only); "intimate-explicit@4" = the v4 catalog + random grammar.
DEFAULT_PROFILE = "intimate-explicit@4"
# First window of every profile: calls of an open window never change. From window 3 (owner, 2027-01-01) the
# caller says every request aloud; in window 1 requests were text only, and 7 of 12 calls had no caller's
# voice at all.
PROFILE_SCHEDULE: tuple[tuple[int, str], ...] = ((0, DEFAULT_PROFILE), (3, "intimate-explicit@5"))


def profile_for_window(window_id: int) -> str:
    """The profile the calls of a production window are made with."""
    return next(name for first, name in reversed(PROFILE_SCHEDULE) if window_id >= first)

DEFAULT_VOICES = "voices.v2.json"

GENDERS: tuple[str, ...] = ("woman", "man")
# v4 directive categories (the judge's rubric v4 has a rule for each).
V4_CATEGORIES: tuple[str, ...] = ("undress", "tease", "caress", "masturbate", "pose", "climax", "action")
# Categories that make a tape explicit (an explicit v4 tape has at least `GrammarSpec.explicit_min` of them).
EXPLICIT_CATEGORIES: tuple[str, ...] = ("undress", "caress", "masturbate", "climax")
PRONOUNS: dict[str, dict[str, str]] = {
    "woman": {"noun": "woman", "subj": "she", "obj": "her", "poss": "her", "Subj": "She", "Poss": "Her"},
    "man": {"noun": "man", "subj": "he", "obj": "him", "poss": "his", "Subj": "He", "Poss": "His"},
}


def voice_seed_for(tape_seed: str, companion: str = "woman", caller: str = "man") -> str:
    """The voice seed of a tape: the tape seed, plus a gender tag unless it is the v1-v3 pair (a woman
    companion, a man calling). TTS backends pick the voice pool from the tag (:func:`voice_genders`)."""
    if (companion, caller) == ("woman", "man"):
        return tape_seed
    return f"{tape_seed}|{companion[0]}{caller[0]}"


def voice_genders(voice_seed: str) -> tuple[str, str]:
    """(companion gender, caller gender) of a voice seed made by :func:`voice_seed_for`."""
    _, sep, tag = voice_seed.rpartition("|")
    if not sep or len(tag) != 2:
        return "woman", "man"
    full = {"w": "woman", "m": "man"}
    return full.get(tag[0], "woman"), full.get(tag[1], "man")

# LiveDreams hard bans (content-policy.ts BLOCKED_PATTERNS: minors, non-consent, bestiality / gore).
_MINORS = (
    r"\b(minors?|underage|under\s?18|child|children|kids?|kiddos?|kiddies|kiddie|lolis?|shota|preteens?|jailbait|"
    r"toddlers?|infants?|baby|little\s*(girls?|boys?)|school\s?(girls?|boys?)|high\s?school|highschoolers?|"
    r"teens?|teenagers?|teenage|barely[\s-]?legal|just\s+turned\s+18|(1[0-7])\s*(years?\s*old|yo)\b|"
    r"daughters?|step[\s-]?(daughters?|sisters?|sis))\b"
)
_NON_CONSENT = (
    r"\b(rape[sd]?|raping|rapists?|non-?con(sensual)?|forced\s+(sex|her|him)|unconscious|drugged|"
    r"passed\s+out|asleep|blacked\s+out|hypno(tized|tism|sis)|mind[\s-]?control(l?ed)?|"
    r"against\s+(her|his)\s+will|no\s+means\s+yes)\b"
)
_BEAST_GORE = (
    r"\b(bestiality|zoophil\w*|animal\s+sex|snuff|gore|mutilat\w*|necrophil\w*|dismember\w*|"
    r"decapitat\w*|torture)\b"
)
_BANNED: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(_MINORS, re.IGNORECASE), "minors"),
    (re.compile(_NON_CONSENT, re.IGNORECASE), "non-consent"),
    (re.compile(_BEAST_GORE, re.IGNORECASE), "bestiality/gore"),
)


def policy_violation(text: str) -> str | None:
    """Name of the hard ban a text breaks, or None."""
    for pattern, reason in _BANNED:
        if pattern.search(text):
            return reason
    return None


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClothingItem(_Strict):
    text: str
    has: tuple[str, ...] = ()  # garment parts an act may need: top, bra, panties, straps, robe ...
    # ladder profiles: text of each garment part, e.g. {"bra": "black lace bra"} (clothing-state wording)
    garments: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _garments(self) -> ClothingItem:
        unknown = set(self.garments) - set(self.has)
        if unknown:
            raise ValueError(f"clothing {self.text!r}: garments {sorted(unknown)} not in has")
        return self


LADDER_ORDER: tuple[str, ...] = ("undress", "caress", "masturbate", "pose")


class ActSpec(_Strict):
    id: str
    requires_any: tuple[str, ...] = ()  # needs at least one of these garment parts (empty: any clothing)
    positions: tuple[str, ...] = ()  # allowed positions (empty: every position of the profile)
    removes: tuple[str, ...] = ()  # garment parts gone after the act (later acts cannot need them)
    # Ladder profiles:
    category: str = ""  # undress | caress | masturbate | pose (pose: `positions` are the target poses)
    outcome: str = ""  # the visible result the judge requires
    requires_bare: tuple[str, ...] = ()  # body regions already bare (LadderSpec.exposes), e.g. "breasts"
    weight: float = Field(default=1.0, gt=0)  # relative pick weight among the acts of a ladder step
    announce: tuple[str, ...] = ()  # offline / fallback lines: she announces the act (short)
    describe: tuple[str, ...] = ()  # offline / fallback lines: she narrates doing it
    # Grammar profiles (v4). Texts may name the garment the act works on as "{garment}" (the persona's own
    # garment text, e.g. "black lace bra"): the first garment of `requires_any` (else `removes`) still worn.
    genders: tuple[str, ...] = ()  # persona genders the act applies to (empty: every gender)
    requires_covered: tuple[str, ...] = ()  # body regions that must still be covered
    flashes: tuple[str, ...] = ()  # regions shown for a moment, the garment goes back on (never in SFW tapes)
    moves: bool = False  # a non-pose act that brings the body into one of `positions`
    sfw: bool = False  # allowed in SFW tapes: nothing comes off, no nudity
    after: tuple[str, ...] = ()  # categories that must come earlier in the tape (climax after masturbate)
    last: bool = False  # only as the tape's last directive (climax)
    asks: tuple[str, ...] = ()  # the caller's request (second person): offline source of DirectiveLabel.text
    keywords: tuple[str, ...] = ()  # a model paraphrase of the request must contain one of these (stems)

    def applies_to(self, gender: str) -> bool:
        return not self.genders or gender in self.genders


class LadderStep(_Strict):
    category: str
    sounds: tuple[
        str, ...
    ] = ()  # nonverbal tags placed in this step, in order (later ones are dropped first)
    user_line: int | None = Field(default=None, ge=0)  # caller line said at the end of the step, if it fits


class LadderSpec(_Strict):
    """Fixed directive ladder of a tape: intro, one slot per step, final. Nominal seconds for a 60 s tape;
    other durations scale every part. A directive starts at its slot start (she announces it), must be under
    way by `announce_s` and done (outcome visible) by the slot end."""

    steps: tuple[LadderStep, ...]
    intro_s: float = Field(default=6.0, gt=0)
    step_s: float = Field(default=12.0, gt=0)
    announce_s: float = Field(default=3.0, gt=0)
    final_s: float = Field(default=6.0, gt=0)
    exposes: dict[str, str] = Field(default_factory=dict)  # garment part -> body region bared when removed
    bare_text: dict[str, str] = Field(default_factory=dict)  # body region -> clothing-state wording when bare
    intro_sounds: tuple[str, ...] = ()
    final_sounds: tuple[str, ...] = ()
    # spoken words per line role: intro, announce, describe, outro, user -> (min, max)
    words: dict[str, tuple[int, int]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _order(self) -> LadderSpec:
        cats = tuple(s.category for s in self.steps)
        if cats != LADDER_ORDER:
            raise ValueError(f"ladder steps must be {LADDER_ORDER}, got {cats}")
        if self.announce_s >= self.step_s:
            raise ValueError("announce_s must be shorter than step_s")
        return self

    def nominal_s(self, n_steps: int) -> float:
        return self.intro_s + n_steps * self.step_s + self.final_s

    def slots(self, duration_ms: int, n_steps: int) -> list[tuple[int, int, int, int]]:
        """(start, deadline_start, deadline_done, end) in ms for the first `n_steps` steps."""
        k = duration_ms / (self.nominal_s(n_steps) * 1000.0)
        out = []
        for i in range(n_steps):
            a = round((self.intro_s + i * self.step_s) * 1000 * k)
            out.append(
                (
                    a,
                    min(duration_ms, a + round(self.announce_s * 1000 * k)),
                    min(duration_ms, a + round(self.step_s * 1000 * k)),
                    min(duration_ms, a + round(self.step_s * 1000 * k)),
                )
            )
        return out

    def word_range(self, role: str) -> tuple[int, int]:
        return self.words.get(role, (1, 40))


class PersonaVocab(_Strict):
    gender: str = "woman"
    age_min: int = Field(default=25, ge=21)
    age_max: int = Field(default=36, le=60)
    body_description: str
    bodies: tuple[str, ...]
    hair: tuple[str, ...]
    clothing: tuple[ClothingItem, ...]
    settings: tuple[str, ...]
    temperaments: tuple[str, ...]
    # v4: this gender's portrait prompt / negative prompt (empty: the profile's `portrait.prompt`)
    portrait_prompt: str = ""
    portrait_negative: str = ""

    @model_validator(mode="after")
    def _ages(self) -> PersonaVocab:
        if self.age_min > self.age_max:
            raise ValueError("age_min > age_max")
        return self


class GarmentSpec(_Strict):
    """A garment part of the v4 clothing state machine: the body regions it covers and its layer (a higher
    layer is worn over a lower one: a robe over a bra). A part is visible when no worn part of a higher layer
    covers one of its regions; an undress act needs its garment visible."""

    covers: tuple[str, ...]
    layer: int = Field(default=1, ge=1, le=9)


class GrammarSpec(_Strict):
    """Constrained random directive grammar of a tape (profile v4+). Nominal seconds for a `nominal_s` tape;
    other durations scale every time. Per tape: SFW-only with probability `sfw_share` (only `sfw` acts, the
    companion must stay dressed), else explicit (at least `explicit_min` directives of EXPLICIT_CATEGORIES,
    one ordinary action mixed in with probability `action_share`). The directive count, the intro / slot /
    outro lengths and the category order are sampled from the tape rng under the clothing state machine
    (garments, layers, bare regions) and position continuity (only a pose, or an act with `moves`, changes the
    position; acts other than poses are never done in `face_away_positions`)."""

    nominal_s: float = Field(default=60.0, gt=0)
    directives: tuple[int, int] = (3, 6)  # min / max directives of a nominal tape
    slot_s: tuple[float, float] = (8.0, 16.0)  # one directive: announce at its start, outcome by its end
    intro_s: tuple[float, float] = (3.0, 8.0)
    outro_s: tuple[float, float] = (3.0, 7.0)
    announce_s: float = Field(default=3.0, gt=0)  # the act must be under way this long after its start
    sfw_share: float = Field(default=0.12, ge=0.0, le=1.0)
    action_share: float = Field(default=0.35, ge=0.0, le=1.0)
    explicit_min: int = Field(default=2, ge=0)
    category_weights: dict[str, float]
    early_weights: dict[str, float] = Field(default_factory=dict)  # multipliers in the first half of a tape
    late_weights: dict[str, float] = Field(default_factory=dict)  # multipliers in the second half
    sfw_category_weights: dict[str, float] = Field(default_factory=dict)  # SFW tapes (default: same)
    max_per_category: dict[str, int] = Field(default_factory=dict)
    garments: dict[str, GarmentSpec]
    bare_text: dict[str, str] = Field(default_factory=dict)  # body region -> wording when bare
    face_away_positions: tuple[str, ...] = ()
    sounds: dict[str, tuple[str, ...]] = Field(default_factory=dict)  # category -> nonverbal tags of a slot
    sounds_by_gender: dict[str, dict[str, tuple[str, ...]]] = Field(default_factory=dict)  # overrides
    intro_sounds: tuple[str, ...] = ()
    final_sounds: tuple[str, ...] = ()
    user_lines: int = Field(default=2, ge=0, le=6)  # caller reactions, each at the end of a sampled slot
    # The caller says every request aloud at the start of its slot (the text message still goes out at the
    # same moment), then the companion answers. Its second line is dropped when the slot is too short.
    voiced_requests: bool = False
    # spoken words per line role: intro, announce, describe, outro, user, request -> (min, max)
    words: dict[str, tuple[int, int]] = Field(default_factory=dict)
    text_prefixes: tuple[str, ...] = ("",)  # offline paraphrase of a request: prefix + ask + suffix
    text_suffixes: tuple[str, ...] = ("",)
    # companion gender -> caller gender -> weight (who is calling; picks the caller's voice)
    caller_gender: dict[str, dict[str, float]] = Field(default_factory=dict)
    sfw_outcome_suffix: str = "; stays dressed: no clothing comes off and no nudity is shown"

    @model_validator(mode="after")
    def _ranges(self) -> GrammarSpec:
        for name in ("directives", "slot_s", "intro_s", "outro_s"):
            lo, hi = getattr(self, name)
            if lo > hi or lo <= 0:
                raise ValueError(f"grammar.{name} must be 0 < min <= max")
        if self.announce_s >= self.slot_s[0]:
            raise ValueError("grammar.announce_s must be shorter than the shortest slot")
        unknown = (set(self.category_weights) | set(self.sfw_category_weights)) - set(V4_CATEGORIES)
        if unknown:
            raise ValueError(f"grammar: unknown categories {sorted(unknown)}")
        return self

    def word_range(self, role: str) -> tuple[int, int]:
        return self.words.get(role, (1, 40))

    def sounds_for(self, category: str, gender: str) -> tuple[str, ...]:
        return self.sounds_by_gender.get(gender, {}).get(category, self.sounds.get(category, ()))

    def covered(self, worn: set[str] | frozenset[str]) -> set[str]:
        return {r for g in worn if g in self.garments for r in self.garments[g].covers}

    def visible(self, part: str, worn: set[str] | frozenset[str]) -> bool:
        """Whether garment `part` is worn and not under a worn garment of a higher layer."""
        if part not in worn or part not in self.garments:
            return False
        spec = self.garments[part]
        return not any(
            g != part
            and g in self.garments
            and self.garments[g].layer > spec.layer
            and set(self.garments[g].covers) & set(spec.covers)
            for g in worn
        )


class DirectiveVocab(_Strict):
    positions: tuple[str, ...]
    framings: tuple[str, ...]
    acts: tuple[ActSpec, ...]
    count_by_duration: tuple[tuple[float, int], ...] = ((0.0, 1), (5.0, 2))
    intensity: tuple[float, float] = (0.35, 0.85)
    first_start_ms: int = Field(default=300, ge=0)
    deadline_start_ms: int = Field(default=2000, gt=0)
    deadline_done_ms: int = Field(default=5000, gt=0)
    ladder: LadderSpec | None = None  # set: every tape is this fixed ladder (profile v3)
    grammar: GrammarSpec | None = None  # set: every tape is sampled from this grammar (profile v4+)

    def count_for(self, duration_s: float) -> int:
        n = 1
        for min_s, count in self.count_by_duration:
            if duration_s >= min_s:
                n = count
        return max(1, n)

    def positions_for(self, act: ActSpec) -> tuple[str, ...]:
        return tuple(p for p in (act.positions or self.positions) if p in self.positions)

    @model_validator(mode="after")
    def _consistent(self) -> DirectiveVocab:
        ids = [a.id for a in self.acts]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate act ids")
        for a in self.acts:
            unknown = set(a.positions) - set(self.positions)
            if unknown:
                raise ValueError(f"act {a.id}: unknown positions {sorted(unknown)}")
        if self.ladder is not None:
            for (
                a
            ) in self.acts:  # no mild-only acts: every act belongs to a ladder step and is judged strictly
                if a.category not in LADDER_ORDER:
                    raise ValueError(f"act {a.id}: category {a.category!r} not in {LADDER_ORDER}")
                if not a.outcome.strip():
                    raise ValueError(f"act {a.id}: ladder acts need an outcome")
                if not a.announce or not a.describe:
                    raise ValueError(f"act {a.id}: ladder acts need offline announce/describe lines")
                regions = set(self.ladder.exposes.values())
                if set(a.requires_bare) - regions:
                    raise ValueError(
                        f"act {a.id}: unknown body regions {sorted(set(a.requires_bare) - regions)}"
                    )
            for cat in LADDER_ORDER:
                if not any(a.category == cat for a in self.acts):
                    raise ValueError(f"ladder step {cat!r} has no act")
        if self.grammar is not None:
            if self.ladder is not None:
                raise ValueError("a profile has either a ladder or a grammar")
            self._check_grammar(self.grammar)
        return self

    def _check_grammar(self, g: GrammarSpec) -> None:
        regions = {r for spec in g.garments.values() for r in spec.covers}
        away = set(g.face_away_positions)
        if away - set(self.positions):
            raise ValueError(f"grammar.face_away_positions: unknown {sorted(away - set(self.positions))}")
        for a in self.acts:
            if a.category not in V4_CATEGORIES:
                raise ValueError(f"act {a.id}: category {a.category!r} not in {V4_CATEGORIES}")
            if not a.outcome.strip() or not a.announce or not a.describe or not a.asks:
                raise ValueError(f"act {a.id}: grammar acts need an outcome and announce/describe/asks lines")
            if set(a.genders) - set(GENDERS):
                raise ValueError(f"act {a.id}: unknown genders {sorted(set(a.genders) - set(GENDERS))}")
            parts = set(a.requires_any) | set(a.removes)
            if parts - set(g.garments):
                raise ValueError(f"act {a.id}: unknown garments {sorted(parts - set(g.garments))}")
            need = set(a.requires_bare) | set(a.requires_covered) | set(a.flashes)
            if need - regions:
                raise ValueError(f"act {a.id}: unknown body regions {sorted(need - regions)}")
            if set(a.requires_bare) & set(a.requires_covered):
                raise ValueError(f"act {a.id}: a region cannot be both bare and covered")
            if set(a.after) - set(V4_CATEGORIES):
                raise ValueError(f"act {a.id}: unknown categories in after {sorted(a.after)}")
            if not a.positions:
                raise ValueError(f"act {a.id}: grammar acts list their positions")
            if a.category != "pose" and set(a.positions) & away:
                raise ValueError(f"act {a.id}: only poses may be done in a face-away position")
            if a.sfw and (a.removes or a.requires_bare or a.flashes):
                raise ValueError(f"act {a.id}: an SFW act cannot remove clothing or show nudity")
            if a.category == "pose" and a.moves:
                raise ValueError(f"act {a.id}: `moves` is for acts other than poses (a pose always moves)")


class PortraitSpec(_Strict):
    model: str = "qwen-image-3"
    safe_mode: bool = False
    width: int = Field(default=720, ge=256, le=1920)  # 9:16 vertical like the call (STREAM_WIDTH)
    height: int = Field(default=1280, ge=256, le=1920)
    poses: tuple[str, ...]
    # body position the companion starts in for each pose (ladder profiles: continuity of the first acts)
    pose_positions: tuple[str, ...] = ()
    prompt: str
    negative_prompt: str = ""

    @model_validator(mode="after")
    def _pose_positions(self) -> PortraitSpec:
        if self.pose_positions and len(self.pose_positions) != len(self.poses):
            raise ValueError("pose_positions must have one entry per pose")
        return self


TurnSlot = tuple[Literal["companion", "user"], int, float]


class DialogueSpec(_Strict):
    companion_lines: int = Field(default=3, ge=1, le=16)
    user_lines: int = Field(default=2, ge=1, le=8)
    system_prompts: tuple[str, ...]
    tags_hint: str = ""
    companion_bank: tuple[str, ...] = ()  # offline / fallback lines (DeterministicDialogueBackend)
    user_bank: tuple[str, ...] = ()
    intro_bank: tuple[str, ...] = ()  # ladder profiles: offline / fallback opening and closing lines
    outro_bank: tuple[str, ...] = ()
    # Turn layout of long tapes (>= 20 s): (speaker, line index, earliest start as a share of the tape).
    # Empty = the factory's built-in 3-companion / 2-user layout (profile v1).
    turn_plan: tuple[TurnSlot, ...] = ()
    turn_gap_ms: int = Field(default=150, ge=0, le=3000)  # pause between consecutive turns
    # Companion speech that lip-sync can be measured on (words, not nonverbal / whispered spans) as a share of
    # a long tape: below it the factory appends unused bank lines in the remaining time (0 = off).
    min_speech_share: float = Field(default=0.0, ge=0.0, le=0.9)
    # Speaking rate used to size synthetic speech (offline TTS): ~155 words/min conversational English.
    speech_wps: float = Field(default=2.6, gt=0.5, le=6.0)

    @model_validator(mode="after")
    def _plan(self) -> DialogueSpec:
        if self.turn_plan:
            c = sorted({i for s, i, _ in self.turn_plan if s == "companion"})
            u = sorted({i for s, i, _ in self.turn_plan if s == "user"})
            if c != list(range(len(c))) or u != list(range(len(u))) or not c:
                raise ValueError("turn_plan must use companion/user line indices 0..n-1 (companion first)")
            if len(c) > self.companion_lines or len(u) > self.user_lines:
                raise ValueError("turn_plan uses more lines than companion_lines / user_lines")
            if any(not 0.0 <= f < 1.0 for _, _, f in self.turn_plan):
                raise ValueError("turn_plan start shares must be in [0, 1)")
        return self


class NonverbalSpec(_Strict):
    tags: dict[str, str]  # production tag text (lower case, no brackets) -> kind
    style_kinds: tuple[str, ...] = ("whisper",)  # kinds that colour the following words instead of a sound
    min_per_tape: int = Field(default=0, ge=0)
    fill_tags: tuple[str, ...] = ()  # tags the factory inserts when the dialogue has fewer than min_per_tape
    fill_min_duration_s: float = 20.0  # shorter tapes (smoke / CI) keep only the dialogue's own tags
    max_per_tape: int | None = Field(default=None, ge=0)  # tags beyond this are dropped (None: no limit)
    max_clip_s: float | None = Field(default=None, gt=0.2)  # longer sound clips are trimmed (with a fade)

    def kind_of(self, tag: str) -> str | None:
        return self.tags.get(_norm_tag(tag))


class TapeProfile(_Strict):
    profile_id: str
    version: int = Field(ge=1)
    description: str = ""
    intimacy_stage: str = "explicit"
    persona: PersonaVocab  # the main persona vocabulary (its `gender`); v4 adds others in `personas`
    personas: dict[str, PersonaVocab] = Field(default_factory=dict)  # v4: other genders -> vocabulary
    gender_weights: dict[str, float] = Field(default_factory=dict)  # v4: persona gender draw per tape
    directives: DirectiveVocab
    portrait: PortraitSpec
    dialogue: DialogueSpec
    nonverbal: NonverbalSpec

    @property
    def ref(self) -> str:
        return f"{self.profile_id}@{self.version}"

    def persona_vocabs(self) -> dict[str, PersonaVocab]:
        """Every persona vocabulary by gender (the main one first)."""
        return {self.persona.gender: self.persona, **self.personas}

    def vocab_for(self, gender: str) -> PersonaVocab:
        return self.persona_vocabs()[gender]

    @model_validator(mode="after")
    def _hard_bans(self) -> TapeProfile:
        vocabs = self.persona_vocabs()
        for gender, voc in self.personas.items():
            if voc.gender != gender:
                raise ValueError(f"personas[{gender!r}] has gender {voc.gender!r}")
        if set(vocabs) - set(GENDERS):
            raise ValueError(f"unknown persona genders {sorted(set(vocabs) - set(GENDERS))}")
        gw = self.gender_weights
        if gw and (set(gw) != set(vocabs) or any(w <= 0 for w in gw.values())):
            raise ValueError("gender_weights needs a positive weight for every persona gender")
        gram = self.directives.grammar
        if gram is not None:
            self._check_grammar_profile(gram, vocabs)
        for text in _vocab_strings(self):
            reason = policy_violation(text)
            if reason:
                raise ValueError(f"profile {self.profile_id}: vocabulary breaks the {reason} ban: {text!r}")
        for tag in self.nonverbal.fill_tags:
            if self.nonverbal.kind_of(tag) is None:
                raise ValueError(f"fill tag {tag!r} is not in nonverbal.tags")
        lad = self.directives.ladder
        if lad is not None:
            for tag in (*lad.intro_sounds, *lad.final_sounds, *(t for st in lad.steps for t in st.sounds)):
                if self.nonverbal.kind_of(tag) is None:
                    raise ValueError(f"ladder sound {tag!r} is not in nonverbal.tags")
            if not self.portrait.pose_positions:
                raise ValueError("ladder profiles need portrait.pose_positions")
            unknown = set(self.portrait.pose_positions) - set(self.directives.positions)
            if unknown:
                raise ValueError(f"portrait.pose_positions: unknown positions {sorted(unknown)}")
            if not self.dialogue.intro_bank or not self.dialogue.outro_bank or not self.dialogue.user_bank:
                raise ValueError("ladder profiles need dialogue.intro_bank, outro_bank and user_bank")
            for c in self.persona.clothing:
                if set(c.has) - set(c.garments):
                    raise ValueError(f"ladder clothing {c.text!r} needs a garment text per part")
        return self

    def _check_grammar_profile(self, g: GrammarSpec, vocabs: dict[str, PersonaVocab]) -> None:
        tags = [*g.intro_sounds, *g.final_sounds, *(t for v in g.sounds.values() for t in v)]
        tags += [t for by in g.sounds_by_gender.values() for v in by.values() for t in v]
        for tag in tags:
            if self.nonverbal.kind_of(tag) is None:
                raise ValueError(f"grammar sound {tag!r} is not in nonverbal.tags")
        if not self.portrait.pose_positions:
            raise ValueError("grammar profiles need portrait.pose_positions")
        if set(self.portrait.pose_positions) - set(self.directives.positions):
            raise ValueError("portrait.pose_positions: unknown positions")
        if set(self.portrait.pose_positions) & set(g.face_away_positions):
            raise ValueError("portraits start facing the camera")
        if not self.dialogue.intro_bank or not self.dialogue.outro_bank or not self.dialogue.user_bank:
            raise ValueError("grammar profiles need dialogue.intro_bank, outro_bank and user_bank")
        for gender, voc in vocabs.items():
            for c in voc.clothing:
                if set(c.has) - set(c.garments) or set(c.has) - set(g.garments):
                    raise ValueError(f"{gender} clothing {c.text!r}: each part needs a garment text and spec")
            if set(g.caller_gender.get(gender, {"man": 1.0})) - set(GENDERS):
                raise ValueError(f"grammar.caller_gender[{gender!r}]: unknown genders")
            acts = [a for a in self.directives.acts if a.applies_to(gender)]
            for cat in V4_CATEGORIES:
                if g.category_weights.get(cat, 0) > 0 and not any(a.category == cat for a in acts):
                    raise ValueError(f"no {cat} act for a {gender}")
            if g.sfw_share > 0 and not any(a.sfw for a in acts):
                raise ValueError(f"no SFW act for a {gender}")


def _norm_tag(tag: str) -> str:
    return re.sub(r"\s+", " ", tag.strip().strip("[]").strip().lower())


def _vocab_strings(p: TapeProfile) -> list[str]:
    out: list[str] = []
    for v in p.persona_vocabs().values():
        out += [v.body_description, *v.bodies, *v.hair, *(c.text for c in v.clothing), *v.settings]
        out += [g for c in v.clothing for g in c.garments.values()]
        out += [v.portrait_prompt]
    out += [*p.directives.positions, *p.directives.framings, *(a.id for a in p.directives.acts)]
    out += [t for a in p.directives.acts for t in (a.outcome, *a.announce, *a.describe, *a.asks)]
    gram = p.directives.grammar
    if gram is not None:
        out += [*gram.text_prefixes, *gram.text_suffixes, *gram.bare_text.values()]
    out += [*p.portrait.poses, p.portrait.prompt, *p.dialogue.companion_bank, *p.dialogue.user_bank]
    out += [*p.dialogue.intro_bank, *p.dialogue.outro_bank, *p.dialogue.system_prompts]
    return [s.replace("_", " ") for s in out]


def _is_local_file(p: Path) -> bool:
    """`p.is_file()` that is False, not an error, when the working directory is unreadable (a service user
    started from root's home): bare names then resolve inside profiles/."""
    try:
        return p.is_file()
    except OSError:
        return False


def profile_path(name: str) -> Path:
    """`intimate-fullbody` (latest version), `intimate-fullbody@1`, a file name in profiles/, or a path."""
    p = Path(name)
    if p.suffix == ".json" and _is_local_file(p):
        return p
    if (PROFILES_DIR / name).is_file():
        return PROFILES_DIR / name
    pid, _, ver = name.partition("@")
    if ver:
        cand = PROFILES_DIR / f"{pid}.v{int(ver)}.json"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"no profile {name!r} in {PROFILES_DIR}")
    versions = sorted(
        (int(m.group(1)), f)
        for f in PROFILES_DIR.glob(f"{pid}.v*.json")
        if (m := re.fullmatch(rf"{re.escape(pid)}\.v(\d+)\.json", f.name))
    )
    if not versions:
        raise FileNotFoundError(f"no profile {name!r} in {PROFILES_DIR}")
    return versions[-1][1]


def _merged(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in changes.items():
        old = out.get(key)
        out[key] = _merged(old, value) if isinstance(old, dict) and isinstance(value, dict) else value
    return out


def _read(path: Path) -> dict[str, Any]:
    """A profile file; `extends` names a file next to it whose values it keeps except for the ones it sets."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    base = data.pop("extends", None)
    return data if base is None else _merged(_read(path.parent / str(base)), data)


@lru_cache(maxsize=32)
def _explicit_acts(ref: str) -> frozenset[str] | None:
    try:
        return frozenset(a.id for a in load_profile(ref).directives.acts if not a.sfw)
    except (OSError, ValueError):
        return None  # a test call of an unknown profile


def explicit_requests(meta: TapeMeta) -> frozenset[str]:
    """Ids of the requests of a call that ask for something explicit: the acts its catalog does not allow in a
    dressed call (`sfw`). Waving, nodding, a blown kiss or standing up are not."""
    acts = _explicit_acts(meta.profile)
    return frozenset(
        d.id
        for d in meta.directive_labels
        if (d.act in acts if acts is not None else d.category in EXPLICIT_CATEGORIES)
    )


@lru_cache(maxsize=32)
def _load(path: str) -> TapeProfile:
    return TapeProfile.model_validate(_read(Path(path)))


def load_profile(name: str = DEFAULT_PROFILE) -> TapeProfile:
    return _load(str(profile_path(name).resolve()))


def list_profiles() -> list[str]:
    return sorted(
        f"{m.group(1)}@{m.group(2)}"
        for f in PROFILES_DIR.glob("*.v*.json")
        if (m := re.fullmatch(r"(.+)\.v(\d+)\.json", f.name)) and m.group(1) != "voices"
    )


@lru_cache(maxsize=4)
def load_voices(name: str = DEFAULT_VOICES) -> dict[str, Any]:
    """Persona voice pools (ElevenLabs library voices + local TTS voice descriptions)."""
    p = Path(name) if _is_local_file(Path(name)) else PROFILES_DIR / name
    data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    el = data["elevenlabs"]
    retired = set(el.get("retired_voice_ids", ()))
    for role in VOICE_POOLS:
        bad = [v["voice_id"] for v in el.get(role, ()) if v["voice_id"] in retired]
        if bad:
            raise ValueError(f"voices file lists retired ElevenLabs voices for {role}: {bad}")
    return data


# ElevenLabs voice pools of a voices file: (speaker, gender) -> key. v1 files only have the first two.
VOICE_POOLS: dict[str, tuple[str, str]] = {
    "companion": ("companion", "woman"),
    "user": ("user", "man"),
    "companion_man": ("companion", "man"),
    "user_woman": ("user", "woman"),
}


def voice_pool_key(speaker: str, gender: str) -> str:
    """Key of the ElevenLabs pool for a speaker of a gender (a missing pool falls back to the v1 pool)."""
    for key, (sp, g) in VOICE_POOLS.items():
        if sp == speaker and g == gender:
            return key
    return speaker
