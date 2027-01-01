"""Generate a private window tape set from the command line (validator side).

  python -m livecam.tapes.generate --window-id 9401 --window-seed <secret> --out ./w9401/tapes --for-scoring
      # the validator standard: profile DEFAULT_PROFILE (intimate-explicit@4), the standard dialogue /
      # portrait / voice models (livecam/tapes/models.json, any endpoint serving them: --models
      # my-endpoints.json), nonverbals in the persona's own voice, full-body portrait check

  python -m livecam.tapes.generate --window-id 9104 --out /tmp/tapes --duration 45 --dialogue model \
      --portraits model --tts qwen3 --tts-url http://127.0.0.1:8091 --tts-clone-url http://127.0.0.1:8093 \
      --nonverbal library:/path/to/nonverbal-lib          # offline / test voices (never for scoring)

  python -m livecam.tapes.generate --window-id 1 --out /tmp/tapes      # fully offline (synthetic everything)

Models, not providers: each role (dialogue, portrait, tts) is a model id at an endpoint (base URL + API style
+ key env), see :mod:`livecam.tapes.models`. Keys come from the endpoint's `key_env` (environment or `.env`);
local TTS nodes are reached through SSH tunnels. `build_factory` is the same wiring for other entry points
(livecam/cli.py `tapes generate`, the window orchestrator).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path

from livecam.tapes.factory import (
    ChatDialogueBackend,
    DeterministicDialogueBackend,
    DialogueBackend,
    ElevenLabsTtsBackend,
    SyntheticTtsBackend,
    TtsBackend,
    WindowTapeFactory,
    tape_summary,
)
from livecam.tapes.models import (
    ROLES,
    Role,
    TapeModels,
    default_models,
    load_model_config,
    require_api_key,
)
from livecam.tapes.nonverbal import NonverbalLibrary, NonverbalSource, SyntheticNonverbalSource
from livecam.tapes.nonverbal_engines import QualityGate
from livecam.tapes.portrait import ImageModelPortraitBackend, PortraitBackend, SyntheticPortraitBackend
from livecam.tapes.profiles import DEFAULT_PROFILE, load_profile, profile_for_window

# Option values. "model" = the configured model of that role; the older names are kept as aliases for
# existing call sites (livecam/cli.py): dialogue/portraits "venice", tts/nonverbal "elevenlabs".
_MODEL_ALIASES = {"model", "venice", "elevenlabs"}


def _keys(
    models: TapeModels,
    api_keys: Mapping[str, str] | None,
    legacy: Mapping[Role, str],
    roles: tuple[Role, ...] = ROLES,
) -> dict[Role, str]:
    """API key per role in use. A legacy per-role key (`venice_api_key` / `elevenlabs_api_key` arguments)
    only applies while the role still uses its default key variable, so it never reaches another server."""
    out: dict[Role, str] = {}
    for role in roles:
        ep = models.endpoint(role)
        explicit = dict(api_keys or {})
        if legacy.get(role) and ep.key_env and ep.key_env == default_models().endpoint(role).key_env:
            explicit.setdefault(ep.key_env, legacy[role])
        out[role] = require_api_key(ep, explicit) if ep.key_env else ""
    return out


def build_factory(
    *,
    profile: str = DEFAULT_PROFILE,
    dialogue: str = "deterministic",
    tts: str = "synthetic",
    tts_url: str | None = None,
    tts_clone_url: str | None = None,
    portraits: str = "synthetic",
    nonverbal: str = "synthetic",
    venice_api_key: str = "",
    elevenlabs_api_key: str = "",
    portrait_check: Path | None = None,
    nonverbal_gate: str | None = None,
    nonverbal_candidates: int = 4,
    models: TapeModels | Path | str | None = None,
    api_keys: Mapping[str, str] | None = None,
    for_scoring: bool = False,
) -> WindowTapeFactory:
    """Wire a WindowTapeFactory from simple options.

    dialogue: "deterministic" | "model" (the configured chat model); portraits: "synthetic" | "model";
    tts: "synthetic" | "model" (the configured speech model, the validator standard) | "qwen3" (offline
    fallback on a local GPU node, never for scoring).
    models: endpoint config (TapeModels, or a JSON file overriding livecam/tapes/models.json; default: the
    LIVECAM_TAPE_MODELS file or models.json). api_keys: {env var name: key}, else the environment / `.env`.
    venice_api_key / elevenlabs_api_key: older per-role keys (dialogue + portrait / tts).
    nonverbal: one source for every kind, or "kind=source,kind=source" to route kinds; a source is
    "synthetic" | "none" | "library:<dir>" | "tts" (the configured speech model renders the tag in the
    persona's voice) | "qwen3" (Qwen3-TTS VoiceDesign with a delivery instruction; needs tts=qwen3) |
    "engine:<name>@<url>" (open-weight engine server, e.g. irodori, cloning the persona's Qwen3 reference
    voice; needs tts=qwen3).
    nonverbal_gate: URL of the VocalBurst classifier server: best of `nonverbal_candidates` renders.
    portrait_check: path of a MediaPipe pose_landmarker .task file -> portraits must show the full body.
    for_scoring: refuse anything but the standard profile and models (raises NonStandardModelError).
    """
    prof = load_profile(profile)
    cfg = models if isinstance(models, TapeModels) else load_model_config(models)
    legacy: dict[Role, str] = {
        "dialogue": venice_api_key,
        "portrait": venice_api_key,
        "tts": elevenlabs_api_key,
    }
    wanted: dict[Role, bool] = {
        "dialogue": dialogue in _MODEL_ALIASES,
        "portrait": portraits in _MODEL_ALIASES,
        "tts": tts in _MODEL_ALIASES or nonverbal_uses_tts(nonverbal),
    }
    keys = _keys(cfg, api_keys, legacy, tuple(r for r in ROLES if wanted[r]))  # only roles in use

    dlg: DialogueBackend = DeterministicDialogueBackend()
    if dialogue in _MODEL_ALIASES:
        dlg = ChatDialogueBackend(cfg.dialogue, keys["dialogue"])
    elif dialogue != "deterministic":
        raise ValueError(f"unknown dialogue backend {dialogue!r}")
    el: ElevenLabsTtsBackend | None = None
    if wanted["tts"]:
        el = ElevenLabsTtsBackend.from_endpoint(cfg.tts, keys["tts"])
    speech: TtsBackend = SyntheticTtsBackend()
    if tts in _MODEL_ALIASES:
        assert el is not None
        speech = el
    elif tts == "qwen3":
        from livecam.tapes.tts_local import Qwen3TtsBackend

        speech = Qwen3TtsBackend(
            tts_url or "http://127.0.0.1:8091", clone_url=tts_clone_url or "http://127.0.0.1:8093"
        )
    elif tts != "synthetic":
        raise ValueError(f"unknown tts backend {tts!r}")
    pb: PortraitBackend = SyntheticPortraitBackend()
    if portraits in _MODEL_ALIASES:
        pb = ImageModelPortraitBackend(cfg.portrait, keys["portrait"])
    elif portraits != "synthetic":
        raise ValueError(f"unknown portrait backend {portraits!r}")
    gate = None
    if nonverbal_gate:
        from livecam.tapes.nonverbal_engines import burst_classifier_gate

        gate = burst_classifier_gate(nonverbal_gate)
    nv = _nonverbal_source(nonverbal, speech=speech, model_tts=el, gate=gate, candidates=nonverbal_candidates)
    check = None
    if portrait_check is not None:
        from livecam.tapes.portrait import fullbody_portrait_check

        check = fullbody_portrait_check(portrait_check)
    return WindowTapeFactory(
        dialogue_backend=dlg,
        tts_backend=speech,
        profile=prof,
        portrait_backend=pb,
        nonverbal_source=nv,
        portrait_check=check,
        portrait_attempts=4 if not for_scoring else 6,
        for_scoring=for_scoring,
    )


def nonverbal_uses_tts(spec: str) -> bool:
    """Whether a nonverbal source spec ("src" or "kind=src,...") renders sounds with the speech model."""
    sources = [part.split("=", 1)[-1].strip() for part in spec.split(",")]
    return any(src in ("tts", "elevenlabs") for src in sources)


def _nonverbal_source(
    spec: str,
    *,
    speech: TtsBackend,
    model_tts: ElevenLabsTtsBackend | None,
    gate: QualityGate | None,
    candidates: int,
) -> NonverbalSource | None:
    if "=" in spec:
        from livecam.tapes.nonverbal_engines import RoutedNonverbalSource

        built: dict[str, NonverbalSource | None] = {}
        routes: dict[str, NonverbalSource] = {}
        for part in spec.split(","):
            kind, _, src = part.partition("=")
            if src not in built:
                built[src] = _nonverbal_source(
                    src, speech=speech, model_tts=model_tts, gate=gate, candidates=candidates
                )
            one = built[src]
            if one is not None:
                routes[kind.strip()] = one
        return RoutedNonverbalSource(routes)
    if spec == "synthetic":
        return SyntheticNonverbalSource()
    if spec == "none":
        return None
    if spec.startswith("library:"):
        return NonverbalLibrary(Path(spec.split(":", 1)[1]))
    if spec in ("tts", "elevenlabs"):
        from livecam.tapes.nonverbal_engines import elevenlabs_nonverbals

        el = speech if isinstance(speech, ElevenLabsTtsBackend) else model_tts
        if el is None:
            raise ValueError("nonverbal source 'tts' needs the configured speech model")
        return elevenlabs_nonverbals(el)
    from livecam.tapes.tts_local import Qwen3TtsBackend

    if spec == "qwen3" or spec.startswith("engine:"):
        if not isinstance(speech, Qwen3TtsBackend):
            raise ValueError(f"nonverbal source {spec!r} uses the persona's Qwen3 voice: use tts=qwen3")
        from livecam.tapes.nonverbal_engines import engine_nonverbals, qwen3_nonverbals

        if spec == "qwen3":
            return qwen3_nonverbals(speech, quality_gate=gate, candidates=candidates)
        name, _, url = spec.split(":", 1)[1].partition("@")
        return engine_nonverbals(url, reference=speech, engine=name, quality_gate=gate, candidates=candidates)
    raise ValueError(f"unknown nonverbal source {spec!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m livecam.tapes.generate", description=__doc__.split("\n")[0])
    ap.add_argument("--profile", default=None, help="default: the profile of this window")
    ap.add_argument("--window-id", type=int, required=True)
    ap.add_argument(
        "--window-seed",
        default=None,
        help="secret seed of the window (required with --for-scoring); default for test tapes: a public "
        "value anyone can compute, sha256('window-<id>-<profile>')",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--duels", type=int, default=2)
    ap.add_argument("--screens", type=int, default=2)
    ap.add_argument("--confirms", type=int, default=2)
    ap.add_argument(
        "--for-scoring",
        action="store_true",
        help="validator standard: standard profile and models only (defaults every backend to 'model', "
        "nonverbals to 'tts', the portrait check to the CV assets' pose_landmarker)",
    )
    ap.add_argument("--models", type=Path, default=None, help="JSON overriding livecam/tapes/models.json")
    ap.add_argument("--dialogue", choices=["deterministic", "model"], default=None)
    ap.add_argument("--tts", choices=["synthetic", "model", "qwen3"], default=None)
    ap.add_argument("--tts-url", default=None)
    ap.add_argument("--tts-clone-url", default=None)
    ap.add_argument("--portraits", choices=["synthetic", "model"], default=None)
    ap.add_argument(
        "--nonverbal", default=None, help="synthetic|none|library:<dir>|tts|qwen3|engine:<name>@<url>"
    )
    ap.add_argument("--nonverbal-gate", default=None, help="VocalBurst classifier server URL (best-of-N)")
    ap.add_argument("--nonverbal-candidates", type=int, default=4)
    ap.add_argument("--portrait-check", type=Path, default=None, help="MediaPipe pose_landmarker .task file")
    ap.add_argument(
        "--store", choices=["local", "r2"], default=None, help="also upload to the artifacts bucket"
    )
    ap.add_argument("--resume", action="store_true", help="keep tapes already complete in --out")
    a = ap.parse_args(argv)
    if a.for_scoring and not a.window_seed:
        ap.error("--for-scoring needs --window-seed with a secret value (e.g. `openssl rand -hex 32`): the "
                 "default seed is public, so miners could generate the same tapes")  # fmt: skip

    from livecam.common.config import load_settings

    s = load_settings()
    scoring = bool(a.for_scoring)
    check = a.portrait_check
    if scoring and check is None:
        from livecam.metrics.assets import resolve_cv_assets

        pose = resolve_cv_assets().pose_landmarker
        check = pose if pose.is_file() else None
    factory = build_factory(
        profile=a.profile or profile_for_window(a.window_id),
        dialogue=a.dialogue or ("model" if scoring else "deterministic"),
        tts=a.tts or ("model" if scoring else "synthetic"),
        tts_url=a.tts_url,
        tts_clone_url=a.tts_clone_url,
        portraits=a.portraits or ("model" if scoring else "synthetic"),
        nonverbal=a.nonverbal or ("tts" if scoring else "synthetic"),
        portrait_check=check,
        nonverbal_gate=a.nonverbal_gate,
        nonverbal_candidates=a.nonverbal_candidates,
        models=a.models,
        venice_api_key=s.venice_api_key.get_secret_value(),
        elevenlabs_api_key=s.elevenlabs_api_key.get_secret_value(),
        for_scoring=scoring,
    )
    store = None
    if a.store:
        from livecam.storage.store import make_object_store

        store = make_object_store(s, bucket_kind="artifacts", backend_override=a.store)
    seed = a.window_seed or hashlib.sha256(f"window-{a.window_id}-{factory.prof.ref}".encode()).hexdigest()
    m = factory.generate_window_tapes(
        a.out,
        window_id=a.window_id,
        window_seed=seed,
        counts={"screen": max(1, a.screens), "duel": max(1, a.duels), "confirm": max(1, a.confirms)},
        duration_s=a.duration,
        store=store,
        resume=a.resume,
    )
    print(
        json.dumps(
            {
                "window_id": m.window_id,
                "tapes": list(m.tape_ids),
                "profile": m.profile,
                "for_scoring": scoring,
                "models": factory.models_record(),
                "novel_directive_ratio": m.novel_directive_ratio,
                "storage_prefix": m.storage_prefix,
                "tts_engine": str(getattr(factory.tts_backend, "engine", "")),
                "out": str(a.out),
                "summary": [tape_summary(t) for t in m.tape_metas],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
