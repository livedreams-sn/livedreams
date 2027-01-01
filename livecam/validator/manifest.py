"""Validator manifest: every model and component a full validator needs (`livecam/validator-manifest.json`).

The manifest names MODELS (id, version, precision, parameters, open/closed, the API style accepted), the
pinned CV weights, the scoring policy hash and the node-probe reference. Providers appear only as examples
("ours", "alternatives", "self_host"): a validator may serve the same models anywhere.

`check_against_code()` compares the manifest with the constants the code actually uses (model ids, judge
parameters, CV asset hashes in `scripts/fetch-cv-assets.sh`, the policy hash, the node-probe reference), so
the two cannot drift silently. `env_status()` reports which key / endpoint variables are set, never their
values.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from livecam.common.hashing import canonical_json, sha256_bytes, sha256_file

MANIFEST_FORMAT = "livecam-validator-manifest/1"
PACKAGE_DIR = Path(__file__).resolve().parent.parent  # livecam/
REPO_ROOT = PACKAGE_DIR.parent
DEFAULT_MANIFEST_PATH = PACKAGE_DIR / "validator-manifest.json"
MANIFEST_ENV = "LIVECAM_VALIDATOR_MANIFEST"

Consensus = Literal["must_match", "tape_generation"]


class _M(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class EndpointRef(_M):
    provider: str
    url: str
    model: str


class Endpoints(_M):
    ours: EndpointRef
    alternatives: list[str] = Field(default_factory=list)
    self_host: dict[str, Any] | None = None


class ModelSpec(_M):
    role: str
    model_id: str
    name: str
    version: str
    open_weights: bool | None  # None = not verified
    weights_url: str | None = None
    precision: str
    input_mode: str
    output: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    api_style: str
    consensus: Consensus
    code_ref: str
    used_by: str = ""
    key_env: str
    override_env: dict[str, str] = Field(default_factory=dict)
    endpoints: Endpoints
    single_vendor: bool | None = None
    notes: str = ""


class CvAsset(_M):
    name: str
    model: str
    file: str
    sha256: str
    url: str
    used_for: str = ""


class CvModels(_M):
    fetch_script: str
    dir_env: str
    precision: str
    runtime: dict[str, str]
    runtime_note: str = ""
    assets: list[CvAsset]


class ScheduledPolicy(_M):
    """An announced policy version and the first window it decides."""

    from_window: int
    version: str
    sha256: str
    announced: str
    changes: str


class PolicyPin(_M):
    version: str
    sha256: str
    scheduled: list[ScheduledPolicy] = Field(default_factory=list)
    accepted_sha256: list[str]
    code_ref: str


class NodeProbePin(_M):
    probe_version: str
    min_ratio: float
    torch_spec: str
    torch_index: str
    reference: dict[str, dict[str, dict[str, float]]]
    net: dict[str, Any]
    net_floors: dict[str, dict[str, float]]
    cpu_floors: dict[str, dict[str, float]] = {}
    code_ref: str


class ValidatorManifest(_M):
    format: str
    updated: str
    subnet: dict[str, Any]
    principle: str
    policy: PolicyPin
    consensus_levels: dict[str, str]
    models: list[ModelSpec]
    cv_models: CvModels
    node_probe: NodeProbePin
    hardware: dict[str, Any]
    storage: dict[str, Any]
    compute: dict[str, Any]
    data_sources: dict[str, Any]
    window_anchor: dict[str, Any]
    costs: dict[str, Any]

    def model(self, role: str) -> ModelSpec:
        for m in self.models:
            if m.role == role:
                return m
        raise KeyError(f"no model with role {role!r} in the manifest")

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(m.role for m in self.models)

    def sha256(self) -> str:
        return sha256_bytes(canonical_json(self.model_dump(mode="json")))


def manifest_path(path: Path | str | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    env = os.environ.get(MANIFEST_ENV, "").strip()
    return Path(env).expanduser() if env else DEFAULT_MANIFEST_PATH


def load_manifest(path: Path | str | None = None) -> ValidatorManifest:
    p = manifest_path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    m = ValidatorManifest.model_validate(data)
    if m.format != MANIFEST_FORMAT:
        raise ValueError(f"{p}: unknown manifest format {m.format!r} (expected {MANIFEST_FORMAT})")
    if len(set(m.roles)) != len(m.roles):
        raise ValueError(f"{p}: duplicate model roles")
    if m.policy.sha256 not in m.policy.accepted_sha256:
        raise ValueError(f"{p}: the current policy sha256 is not in accepted_sha256")
    if missing := [x.version for x in m.policy.scheduled if x.sha256 not in m.policy.accepted_sha256]:
        raise ValueError(f"{p}: scheduled policies missing from accepted_sha256: {missing}")
    return m


# ----------------------------------------------------------------------------------- code comparison


def _code_model_ids() -> dict[str, Callable[[], str]]:
    """Role -> the model id the code uses today (read lazily: a missing constant is a reported mismatch)."""

    def dialogue() -> str:
        from livecam.tapes import factory

        return str(factory.DEFAULT_DIALOGUE_MODEL)

    def portrait() -> str:
        from livecam.tapes.profiles import DEFAULT_PROFILE, load_profile

        return str(load_profile(DEFAULT_PROFILE).portrait.model)

    def tts() -> str:
        from livecam.tapes import factory

        return str(factory.DEFAULT_ELEVENLABS_MODEL)

    def tier1() -> str:
        from livecam.judges import v3

        return str(v3.JudgeV3Config().tier1_model)

    def tier2() -> str:
        from livecam.judges import v3

        return str(v3.JudgeV3Config().tier2_models[0])

    def tiebreak() -> str:
        from livecam.judges import v3

        return str(v3.JudgeV3Config().tier2_models[1])

    return {
        "tape_dialogue_llm": dialogue,
        "portrait_image": portrait,
        "tts": tts,
        "judge_tier1": tier1,
        "judge_tier2": tier2,
        "judge_tiebreak": tiebreak,
    }


_JUDGE_PARAMS = {"temperature": "temperature", "seed": "seed", "max_tokens": "max_tokens"}

_FETCH_RE = re.compile(r"^fetch\s+(\S+)\s+([0-9a-f]{64})\b", re.MULTILINE)


def _locate(rel: str, root: Path | None) -> Path:
    """A repo file next to the package (source checkout), else under the working directory (installed)."""
    roots = [root] if root is not None else [REPO_ROOT, Path.cwd()]
    for r in roots:
        if (r / rel).is_file():
            return r / rel
    return roots[0] / rel


def fetch_script_pins(script: Path | None = None) -> dict[str, str]:
    """`file -> sha256` pinned in scripts/fetch-cv-assets.sh."""
    p = script or _locate("scripts/fetch-cv-assets.sh", None)
    return {m.group(1): m.group(2) for m in _FETCH_RE.finditer(p.read_text(encoding="utf-8"))}


def check_against_code(m: ValidatorManifest, *, repo_root: Path | None = None) -> list[str]:
    """Every difference between the manifest and the code defaults (empty list = in sync)."""
    problems: list[str] = []

    for role, get in _code_model_ids().items():
        try:
            spec = m.model(role)
        except KeyError:
            problems.append(f"role {role}: missing from the manifest")
            continue
        try:
            code_val = get()
        except Exception as exc:
            problems.append(f"role {role}: cannot read the code default ({spec.code_ref}): {exc}")
            continue
        if code_val != spec.model_id:
            problems.append(f"role {role}: manifest {spec.model_id!r} != code {code_val!r} ({spec.code_ref})")

    try:
        from livecam.judges.v3 import JudgeV3Config

        cfg = JudgeV3Config()
        for role in ("judge_tier1", "judge_tier2", "judge_tiebreak"):
            params = m.model(role).parameters
            for key, attr in _JUDGE_PARAMS.items():
                if key in params and params[key] != getattr(cfg, attr):
                    problems.append(f"{role}.{key}: manifest {params[key]!r} != code {getattr(cfg, attr)!r}")
            if "max_clip_s" in params and params["max_clip_s"] != cfg.max_clip_s:
                problems.append(
                    f"{role}.max_clip_s: manifest {params['max_clip_s']} != code {cfg.max_clip_s}"
                )
            if params.get("response_format") == "json_object" and not cfg.json_mode:
                problems.append(f"{role}: manifest expects JSON mode, code has json_mode=False")
    except Exception as exc:
        problems.append(f"judge parameters: cannot read JudgeV3Config: {exc}")

    from livecam.judges.face_closeup import CLOSEUP_MOMENTS, PROMPT

    closeup = {
        "face_closeup_moments": CLOSEUP_MOMENTS,
        "face_closeup_prompt_sha256": sha256_bytes(PROMPT.encode()),
    }
    for key, want in closeup.items():
        got_param = m.model("judge_tier2").parameters.get(key)
        if got_param != want:
            problems.append(f"judge_tier2.{key}: manifest {got_param!r} != code {want!r}")

    tts = m.model("tts").parameters
    voices = _locate(str(tts.get("voices_file", "")), repo_root)
    try:  # the pinned voices file must be the one the tape factory loads
        from livecam.tapes.profiles import DEFAULT_PROFILE, DEFAULT_VOICES, PROFILE_SCHEDULE

        if Path(str(tts.get("voices_file", ""))).name != DEFAULT_VOICES:
            problems.append(f"tts voices file: manifest {tts.get('voices_file')!r} != code {DEFAULT_VOICES}")
        profile = m.model("portrait_image").parameters.get("profile")
        if profile is not None and profile != DEFAULT_PROFILE:
            problems.append(f"tape profile: manifest {profile!r} != code DEFAULT_PROFILE {DEFAULT_PROFILE!r}")
        later = m.model("portrait_image").parameters.get("profile_from_window", {})
        if later != {str(first): name for first, name in PROFILE_SCHEDULE if first > 0}:
            problems.append(f"tape profiles by window: manifest {later!r} != code {PROFILE_SCHEDULE!r}")
    except Exception as exc:
        problems.append(f"tape profile / voices: cannot read livecam.tapes.profiles: {exc}")
    if voices.is_file():
        got = sha256_file(voices)
        if got != tts.get("voices_sha256"):
            problems.append(
                f"tts voices file {voices.name}: sha256 {got} != manifest {tts.get('voices_sha256')}"
            )
    else:
        problems.append(f"tts voices file {voices} not found")

    try:
        pins = fetch_script_pins(_locate(m.cv_models.fetch_script, repo_root))
    except OSError as exc:
        problems.append(f"cv models: cannot read {m.cv_models.fetch_script}: {exc}")
        pins = {}
    from livecam.metrics.assets import ASSET_FILES

    listed = {a.file: a for a in m.cv_models.assets}
    for name, rel in ASSET_FILES.items():
        asset = listed.get(rel)
        if asset is None:
            problems.append(
                f"cv model {name} ({rel}) used by livecam.metrics.assets is missing from the manifest"
            )
            continue
        if asset.name != name:
            problems.append(f"cv model {rel}: manifest name {asset.name!r} != code name {name!r}")
        if pins and pins.get(rel) != asset.sha256:
            problems.append(f"cv model {rel}: manifest sha256 {asset.sha256} != fetch script {pins.get(rel)}")
    for rel in sorted(set(listed) - set(ASSET_FILES.values())):
        problems.append(f"cv model {rel} in the manifest is not used by livecam.metrics.assets")

    from livecam.scoring.policy import LAUNCH_POLICY, POLICY_SCHEDULE

    if m.policy.version != LAUNCH_POLICY.version:
        problems.append(f"policy version: manifest {m.policy.version} != code {LAUNCH_POLICY.version}")
    if m.policy.sha256 != LAUNCH_POLICY.sha256():
        problems.append(f"policy sha256: manifest {m.policy.sha256} != code {LAUNCH_POLICY.sha256()}")
    current = next(first for first, p in POLICY_SCHEDULE if p is LAUNCH_POLICY)
    planned = [(first, p.version, p.sha256()) for first, p in POLICY_SCHEDULE if first > current]
    if planned != [(x.from_window, x.version, x.sha256) for x in m.policy.scheduled]:
        problems.append(f"scheduled policies: manifest {m.policy.scheduled} != code {planned}")

    from livecam.nodes import probe

    np_ = m.node_probe
    if np_.probe_version != probe.PROBE_VERSION:
        problems.append(f"node probe version: manifest {np_.probe_version} != code {probe.PROBE_VERSION}")
    if np_.min_ratio != probe.DEFAULT_MIN_RATIO:
        problems.append(f"node probe min_ratio: manifest {np_.min_ratio} != code {probe.DEFAULT_MIN_RATIO}")
    if np_.torch_spec != probe.DEFAULT_TORCH_SPEC or np_.torch_index != probe.DEFAULT_TORCH_INDEX:
        problems.append("node probe torch spec/index differ from livecam.nodes.probe")
    if canonical_json(np_.reference) != canonical_json(probe.DEFAULT_REFERENCE):
        problems.append("node probe reference differs from livecam.nodes.probe.DEFAULT_REFERENCE")
    if canonical_json(np_.net) != canonical_json(probe.DEFAULT_NET_PROBE):
        problems.append("node probe network settings differ from livecam.nodes.probe.DEFAULT_NET_PROBE")
    if canonical_json(np_.net_floors) != canonical_json(probe.DEFAULT_NET_FLOORS):
        problems.append("node probe network/disk floors differ from livecam.nodes.probe.DEFAULT_NET_FLOORS")
    if canonical_json(np_.cpu_floors) != canonical_json(probe.DEFAULT_CPU_FLOORS):
        problems.append("node probe CPU floors differ from livecam.nodes.probe.DEFAULT_CPU_FLOORS")

    from livecam.nodes.remote_eval import RemoteEvalConfig
    from livecam.nodes.sandbox_node import SANDBOX_VERSION

    sb = m.compute.get("sandbox") if isinstance(m.compute, dict) else None
    if not isinstance(sb, dict):
        problems.append("manifest has no compute.sandbox pin (miner code isolation on the node)")
    else:
        if sb.get("version") != SANDBOX_VERSION:
            problems.append(f"sandbox version: manifest {sb.get('version')} != code {SANDBOX_VERSION}")
        rc = RemoteEvalConfig()
        if not rc.sandbox:
            problems.append("the evaluator does not sandbox miner code by default (RemoteEvalConfig.sandbox)")
        if sb.get("memory_fraction") != rc.sandbox_memory_fraction:
            mf = sb.get("memory_fraction")
            problems.append(f"sandbox memory_fraction: manifest {mf} != code {rc.sandbox_memory_fraction}")
    return problems


# ----------------------------------------------------------------------------------- environment


def env_status(m: ValidatorManifest, environ: Mapping[str, str] | None = None) -> dict[str, dict[str, bool]]:
    """Per role: which key / override variables are set (booleans only, never values)."""
    env = os.environ if environ is None else environ
    out: dict[str, dict[str, bool]] = {}
    for spec in m.models:
        row = {spec.key_env: bool(env.get(spec.key_env, "").strip())}
        for var in spec.override_env.values():
            row[var] = bool(env.get(var, "").strip())
        out[spec.role] = row
    return out


def summary_rows(m: ValidatorManifest) -> list[dict[str, Any]]:
    """Compact table for `livecam validator manifest`."""
    rows: list[dict[str, Any]] = []
    for spec in m.models:
        weights = {True: "open", False: "closed", None: "unverified"}[spec.open_weights]
        if spec.open_weights is False and spec.single_vendor:
            weights += " (single vendor)"
        rows.append(
            {
                "role": spec.role,
                "model": spec.model_id,
                "weights": weights,
                "precision": spec.precision,
                "consensus": spec.consensus,
                "api": spec.api_style,
                "ours": spec.endpoints.ours.provider,
                "key_env": spec.key_env,
            }
        )
    return rows


__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "MANIFEST_ENV",
    "MANIFEST_FORMAT",
    "CvAsset",
    "ModelSpec",
    "ValidatorManifest",
    "check_against_code",
    "env_status",
    "fetch_script_pins",
    "load_manifest",
    "manifest_path",
    "summary_rows",
]


# ----------------------------------------------------------------------------------- installed stack

OPENCV_DISTRIBUTIONS = (
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
)


def _installed(dist: str) -> str | None:
    import importlib.metadata as md

    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def check_stack(m: ValidatorManifest, *, assets_dir: Path | None = None) -> list[str]:
    """A full validator's installed scoring stack against the manifest: the Python version, the exact package
    versions (local version tags such as `+cpu` ignored), exactly one OpenCV distribution, and the sha256 of
    every pinned CV asset on disk. A drift here changes measurements silently (e.g. no pyiqa: the face-quality
    floor fails closed for every miner), so the check exits 1."""
    import hashlib
    import sys
    from shutil import which

    problems: list[str] = []
    want = dict(m.cv_models.runtime)
    py = want.pop("python", None)
    have_py = f"{sys.version_info.major}.{sys.version_info.minor}"
    if py and have_py != py:
        problems.append(f"python {have_py} != {py}")
    for dist, version in sorted(want.items()):
        got = _installed(dist)
        if got is None:
            problems.append(f"{dist} is not installed (manifest pins {version})")
        elif got.split("+", 1)[0] != version:
            problems.append(f"{dist} {got} != {version}")
    opencv = [d for d in OPENCV_DISTRIBUTIONS if _installed(d) is not None]
    if opencv != ["opencv-contrib-python-headless"]:
        found = opencv or "none"
        problems.append(f"OpenCV distributions installed: {found} (exactly opencv-contrib-python-headless)")
    if assets_dir is None:
        from livecam.common.config import load_settings

        assets_dir = load_settings().cv_assets_dir
    for asset in m.cv_models.assets:
        f = Path(assets_dir).expanduser() / asset.file
        if not f.is_file():
            problems.append(f"CV asset {asset.name}: {f} is missing")
            continue
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != asset.sha256:
            problems.append(f"CV asset {asset.name}: sha256 {h.hexdigest()[:12]} != {asset.sha256[:12]}")
    for tool in ("ffmpeg", "ffprobe"):
        if not which(tool):
            problems.append(f"{tool} is not on PATH (apt install ffmpeg)")
    if not any(p.startswith(("CV asset", "mediapipe")) for p in problems):
        problems += _landmarker_problems(Path(assets_dir).expanduser())
    return problems


def _landmarker_problems(assets_dir: Path) -> list[str]:
    """MediaPipe imports without its system libraries and fails only when a model is created."""
    try:
        from livecam.metrics.assets import CvAssets
        from livecam.metrics.face import FaceTracker

        FaceTracker(CvAssets(assets_dir), 64, 64).close()
    except Exception as exc:  # noqa: BLE001 - reported as a problem, whatever the library raises
        return [f"face landmarker does not start (apt install libgles2 libegl1 libgl1): {exc!r}"[:300]]
    return []
