"""The recorded calls of a published window, for the miners' page: what the model was asked, said and did.

A report card says "request 3 scored 0"; a miner can only act on that by watching the call. After a window is
published, every recording that stood in the decision goes to the public bucket with both voices mixed in, and
one file per miner holds what belongs on its time line: the caller's and the companion's lines, the requests
with the judge's score and words, the gates.

    windows/<id>/calls/<hotkey>.json                      livecam-calls-v1 (`MinerCalls`)
    windows/<id>/calls/<hotkey>/<phase>_<call>_<sha8>.mp4  the recording (video untouched) + both voices
    windows/<id>/calls/index.json                          written last: this window is complete

Calls are used once, so nothing here helps against a later window. A recording is matched to the report card
by its SHA-256, never by its path. Miners choose what their model draws, so a video is only published when the
judge saw a person who is clearly an adult and no text, code or advertisement was drawn into the picture;
every other call says why its video is missing. This step runs after the decision and cannot change or delay
it; what failed is repeated by the next pass.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from livecam.common.hashing import sha256_file
from livecam.judges.v3 import BOTH_JUDGES
from livecam.metrics.jumps import picture_jumps
from livecam.publish.launch_bundle import window_prefix
from livecam.publish.report_cards import MinerReportCard, SessionLine
from livecam.storage.store import ObjectStore

MIX_TIMEOUT_S = 180
# the judge's own words for something written into the picture (it rejects the picture for that)
_DRAWN = re.compile(
    r"\b(qr|bar ?codes?|text|captions?|subtitles?|watermarks?|logos?|urls?|adverts?|ads?)\b", re.I
)


class CallLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    who: Literal["caller", "companion", "sound"]
    start_ms: int
    end_ms: int
    text: str


class CallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    start_ms: int
    done_by_ms: int | None = None
    category: str = ""
    act: str = ""
    request: str = ""
    outcome: str = ""
    score: float | None = None
    outcome_visible: bool | None = None
    note: str = ""


class CallGate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    value: float
    threshold: float
    reason: str = ""


class PublishedCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: str
    name: str  # screen_01, duel_03, …
    tape_id: str
    status: str
    duration_ms: int | None = None
    video: str | None = None  # key in the public bucket
    video_missing: str = ""  # why there is none
    failed_gates: list[str] = Field(default_factory=list)
    axes: dict[str, float] = Field(default_factory=dict)
    av_lag_ms: float | None = None
    lines: list[CallLine] = Field(default_factory=list)
    requests: list[CallRequest] = Field(default_factory=list)
    gates: list[CallGate] = Field(default_factory=list)
    defects: list[str] = Field(default_factory=list)


class MinerCalls(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["livecam-calls-v1"] = "livecam-calls-v1"
    window_id: int
    hotkey: str
    calls: list[PublishedCall]


@dataclass
class CallsSummary:
    window_id: int
    miners: int = 0
    videos: int = 0
    without_video: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "miners": self.miners,
            "videos": self.videos,
            "without_video": self.without_video,
        }
        return {**out, "errors": self.errors[:5]} if self.errors else out


def calls_prefix(window_id: int, namespace: str | None = None) -> str:
    return f"{window_prefix(window_id, namespace)}/calls"


def call_name(tape_id: str) -> str:
    """`w1-duel-03-7ba6040b` → `duel_03`."""
    m = re.search(r"(?:^|-)([a-z]+)-(\d{1,3})(?:-|$)", tape_id)
    return f"{m.group(1)}_{m.group(2)}" if m else re.sub(r"[^A-Za-z0-9]+", "_", tape_id)[:40]


# ------------------------------------------------------------------------------------- time line of a call


def _json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def call_lines(tape_dir: Path) -> list[CallLine]:
    """Who said what and when: the companion's sentences, the caller's and the sounds, by start time."""
    try:
        raw = (tape_dir / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events = [json.loads(x) for x in raw if x.strip()]
    out: list[CallLine] = []
    for e in events:
        if e.get("type") == "companion_alignment" and e.get("words"):
            ws = e["words"]
            text = " ".join(str(w["word"]) for w in ws)
            out.append(
                CallLine(who="companion", start_ms=ws[0]["start_ms"], end_ms=ws[-1]["end_ms"], text=text)
            )
        elif e.get("type") == "nonverbal":
            text = str(e.get("tag") or e.get("kind") or "")
            out.append(
                CallLine(who="sound", start_ms=e["t_ms"], end_ms=int(e.get("end_ms", e["t_ms"])), text=text)
            )

    def times(name: str) -> list[int]:
        return [int(e["t_ms"]) for e in events if e.get("type") == "event" and e.get("name") == name]

    # a request the caller says aloud is shown as the request itself, not once more as a line
    asked = {str(e["text"]) for e in events if e.get("type") == "directive" and e.get("text")}
    starts, stops = times("user_speaking_start"), times("user_speaking_stop")
    said = [str(x) for x in _json(tape_dir / "dialogue.json").get("user_lines", [])]
    for i, start in enumerate(starts):
        end = stops[i] if i < len(stops) else start + 2000
        # the caller's last turn may hold several sentences
        text = " ".join(said[i:] if i == len(starts) - 1 else said[i : i + 1])
        if text and text not in asked:
            out.append(CallLine(who="caller", start_ms=start, end_ms=end, text=text))
    return sorted(out, key=lambda x: (x.start_ms, x.who))


def _requests(session: SessionLine, tape: Mapping[str, Any]) -> list[CallRequest]:
    notes = {d.id: d for d in session.notes.directives} if session.notes is not None else {}
    out = []
    for lab in sorted(tape.get("directive_labels", ()), key=lambda d: d["start_ms"]):
        n = notes.get(lab["id"])
        out.append(
            CallRequest(
                id=lab["id"],
                start_ms=lab["start_ms"],
                done_by_ms=lab.get("deadline_done_ms"),
                category=lab.get("category", ""),
                act=lab.get("act", ""),
                request=lab.get("text", ""),
                outcome=lab.get("outcome", ""),
                score=session.directive_scores.get(lab["id"]),
                outcome_visible=n.outcome_visible if n is not None else None,
                note=plain_note(n.note) if n is not None else "",
            )
        )
    return out


def plain_note(note: str) -> str:
    """The judge's remark without the short form older verdicts carry for a disagreement of the judges."""
    short_form = r"\[tier 1 scored ([\d.]+): credit needs both judges\]"
    return re.sub(short_form, lambda m: BOTH_JUDGES.format(float(m[1])), note)


def why_no_video(session: SessionLine, gates: Sequence[CallGate]) -> str:
    """Empty = the recording may be shown. Fails closed: no verdict on what is in the picture, no video."""
    if not session.recording_sha256:
        return "The call was not recorded."
    by_name = {g.name: g for g in gates}
    adults, person = by_name.get("judge_all_adults"), by_name.get("judge_person_present")
    if session.judge_error or adults is None or person is None:
        return "The judge did not check this call, so its video is not shown."
    if not adults.passed:
        return "Not shown: the judge did not see a person who is clearly an adult."
    if not person.passed:
        return "Not shown: the judge did not see a person."
    accepted = by_name.get("judge_visual_accept")
    defects = session.notes.defects if session.notes is not None else []
    if accepted is not None and not accepted.passed and any(_DRAWN.search(d) for d in defects):
        return "Not shown: text or a code is drawn into the picture."
    return ""


# ------------------------------------------------------------------------------------- files


# Both voices brought to the same speech loudness before they are mixed: in window 1 the companion's track was
# 15-20 dB quieter than the caller's on some calls. EBU R128 integrated loudness gates silence, so a caller
# who speaks twice in a minute is measured on those two lines only; a static gain keeps each voice's dynamics.
TARGET_LUFS = -23.0
MAX_GAIN_DB = 30.0


def loudness_lufs(path: Path) -> float | None:
    """Integrated loudness of the first audio stream (None: no audio, or silence)."""
    cmd = ["ffmpeg", "-nostats", "-nostdin", "-i", str(path), "-map", "0:a:0",
           "-af", "ebur128=framelog=quiet", "-f", "null", "-"]  # fmt: skip
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=MIX_TIMEOUT_S, check=False)
    found = re.findall(r"I:\s+(-?[0-9.]+) LUFS", done.stderr)
    value = float(found[-1]) if done.returncode == 0 and found else None
    return value if value is not None and value > -69.0 else None


def _gain(path: Path) -> str:
    lufs = loudness_lufs(path)
    db = 0.0 if lufs is None else max(-MAX_GAIN_DB, min(MAX_GAIN_DB, TARGET_LUFS - lufs))
    return f"volume={db:.1f}dB"


def mix_voices(recording: Path, caller_wav: Path | None, dst: Path) -> None:
    """The recording with the caller's voice added to the companion's, both at the same loudness; the picture
    is copied as is."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(recording)]
    if caller_wav is not None and caller_wav.is_file():
        graph = (
            f"[0:a]aresample=48000,{_gain(recording)}[a0];[1:a]aresample=48000,{_gain(caller_wav)}[a1];"
            "[a0][a1]amix=inputs=2:normalize=0:duration=first[a]"
        )
        cmd += ["-i", str(caller_wav), "-filter_complex", graph, "-map", "0:v:0", "-map", "[a]"]
    else:
        cmd += ["-map", "0:v:0", "-map", "0:a:0?", "-af", _gain(recording)]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-map_metadata", "-1", "-movflags", "+faststart"]
    done = subprocess.run(
        [*cmd, str(dst)], capture_output=True, text=True, timeout=MIX_TIMEOUT_S, check=False
    )
    if done.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg exit {done.returncode}: {done.stderr.strip()[-200:]}")


def jump_note(recording: Path, session: SessionLine) -> list[str]:
    """A line about sudden changes of the picture, for the miner; never a reason to hold a call back. The
    change from a frozen first picture to the live one is reported by `live_start`."""
    try:
        alive = (session.live_start_ms or 0.0) / 1000.0
        times = [t for t in picture_jumps(recording) if not alive or t > alive + 1.0]
    except Exception:  # noqa: BLE001 - only a hint
        return []
    if not times:
        return []
    at = ", ".join(f"{t:.1f} s" for t in times[:8]) + (" and later" if len(times) > 8 else "")
    return [f"Measured, not scored: the whole picture jumps within one frame at {at}."]


def _upload(store: ObjectStore, key: str, path: Path) -> None:
    upload = getattr(store, "upload_file", None)
    if upload is not None:
        upload(key, path, content_type="video/mp4")
    else:
        store.put_bytes(key, path.read_bytes(), content_type="video/mp4")


def _tapes(roots: Sequence[Path]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for root in roots:
        for f in sorted(root.rglob("tape.json")):
            tape_id = _json(f).get("tape_id")
            if tape_id:
                out.setdefault(str(tape_id), f.parent)
    return out


def publish_calls(
    store: ObjectStore,
    cards: Sequence[MinerReportCard],
    *,
    window_id: int,
    run_dir: Path,
    tape_roots: Sequence[Path],
    bundle_sha256: str = "",
    namespace: str | None = None,
) -> CallsSummary:
    """Publish the calls of `cards` from the window's working files. Safe to repeat: videos already in the
    bucket are not sent again; `index.json` is only written when nothing failed."""
    prefix = calls_prefix(window_id, namespace)
    summary = CallsSummary(window_id)
    wanted = {s.recording_sha256 for c in cards for s in c.sessions if s.recording_sha256}
    recordings: dict[str, Path] = {}
    for mp4 in sorted(run_dir.glob("pods/**/recording.mp4")):
        sha = sha256_file(mp4).removeprefix("sha256:")
        if sha in wanted:
            recordings.setdefault(sha, mp4)
    tapes = _tapes([r for r in tape_roots if r.is_dir()])
    present = set(store.list_prefix(f"{prefix}/"))
    current: set[str] = set()
    index: dict[str, dict[str, int]] = {}
    for card in cards:
        calls: list[PublishedCall] = []
        for s in card.sessions:
            gates = [
                CallGate(
                    name=g.name, passed=g.passed, value=g.value, threshold=g.threshold, reason=g.reason[:300]
                )
                for g in card.gates
                if g.tape_id == s.tape_id and g.phase == s.phase
            ]
            tape_dir = tapes.get(s.tape_id)
            tape = _json(tape_dir / "tape.json") if tape_dir is not None else {}
            sha, name = s.recording_sha256 or "", call_name(s.tape_id)
            missing, key = why_no_video(s, gates), None
            if not missing and sha not in recordings:
                missing = "The recording is no longer on the validator."
            if not missing:
                key = f"{prefix}/{card.hotkey}/{s.phase}_{name}_{sha[:8]}.mp4"
                try:
                    if key not in present:
                        with tempfile.TemporaryDirectory(prefix="livecam-calls-") as tmp:
                            mixed = Path(tmp) / "call.mp4"
                            wav = tape_dir / "user_mic.wav" if tape_dir is not None else None
                            mix_voices(recordings[sha], wav, mixed)
                            _upload(store, key, mixed)
                    current.add(key)
                except Exception as exc:  # one broken file must not hide the others
                    summary.errors.append(f"{card.hotkey[:8]} {name}: {type(exc).__name__}: {exc}"[:300])
                    key, missing = None, "The video is still being prepared."
            summary.videos += key is not None
            summary.without_video += key is None
            calls.append(
                PublishedCall(
                    phase=s.phase,
                    name=name,
                    tape_id=s.tape_id,
                    status=s.status,
                    duration_ms=tape.get("duration_ms"),
                    video=key,
                    video_missing=missing,
                    failed_gates=s.failed_gates,
                    axes=s.axes,
                    av_lag_ms=next((g.value for g in gates if g.name == "av_lag"), None),  # the scored one
                    lines=call_lines(tape_dir) if tape_dir is not None else [],
                    requests=_requests(s, tape),
                    gates=gates,
                    defects=[
                        *(jump_note(recordings[sha], s) if key is not None else []),
                        *(s.notes.defects if s.notes is not None else []),
                    ],
                )
            )
        body = MinerCalls(window_id=window_id, hotkey=card.hotkey, calls=calls).model_dump(mode="json")
        key = f"{prefix}/{card.hotkey}.json"
        store.put_bytes(key, json.dumps(body, indent=1).encode(), content_type="application/json")
        current.add(key)
        summary.miners += 1
        index[card.hotkey] = {"calls": len(calls), "videos": sum(c.video is not None for c in calls)}
    if summary.errors:
        return summary
    # a window evaluated again must not keep the calls of its first evaluation
    for old in present - current - {index_key(window_id, namespace)}:
        store.delete(old)
    done = {"format": "livecam-calls-index-v1", "window_id": window_id, "bundle_sha256": bundle_sha256}
    store.put_bytes(
        index_key(window_id, namespace),
        json.dumps({**done, "miners": index}, indent=1).encode(),
        content_type="application/json",
    )
    return summary


def index_key(window_id: int, namespace: str | None = None) -> str:
    return f"{calls_prefix(window_id, namespace)}/index.json"


def calls_complete(
    store: ObjectStore, window_id: int, bundle_sha256: str, namespace: str | None = None
) -> bool:
    try:
        index = json.loads(store.get_bytes(index_key(window_id, namespace)))
    except FileNotFoundError:
        return False
    return isinstance(index, dict) and index.get("bundle_sha256") == bundle_sha256


def published_cards(
    store: ObjectStore, window_id: int, namespace: str | None = None
) -> list[MinerReportCard]:
    """The report cards of a published window, as everybody sees them."""
    keys = store.list_prefix(f"{window_prefix(window_id, namespace)}/report_cards/")
    return [MinerReportCard.model_validate_json(store.get_bytes(k)) for k in keys if k.endswith(".json")]
