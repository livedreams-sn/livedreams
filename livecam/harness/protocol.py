"""Wire encoding/decoding for §5.3 WebSocket-over-Unix-socket I/O protocol."""

from __future__ import annotations

import json
import struct
from enum import IntEnum

from pydantic import BaseModel, ValidationError

from livecam.common.schemas import (
    CallEventMsg,
    CompanionAlignmentMsg,
    DirectiveMsg,
    FrameReadyMsg,
    ModelErrorMsg,
    ModelReadyMsg,
    SessionEndMsg,
    SessionStartMsg,
)

# Binary audio packet header: kind (1B), stream (1B), t_ms (int64 LE, 8B) = 10 bytes
_AUDIO_HEADER = struct.Struct("<BBq")


class AudioKind(IntEnum):
    COMPANION_24K = 1
    USER_MIC_16K = 2


HarnessOutboundMsg = SessionStartMsg | CompanionAlignmentMsg | DirectiveMsg | CallEventMsg | SessionEndMsg
ModelOutboundMsg = ModelReadyMsg | FrameReadyMsg | ModelErrorMsg

_MODEL_MSG_TYPES: dict[str, type[BaseModel]] = {
    "ready": ModelReadyMsg,
    "frame_ready": FrameReadyMsg,
    "error": ModelErrorMsg,
}


class ProtocolError(ValueError):
    """A model message that breaks the §5.3 protocol; `code` is `malformed_message` or
    `unknown_message_type`."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


def encode_audio_chunk(kind: AudioKind, stream: int, t_ms: int, pcm_s16le: bytes) -> bytes:
    """Pack a binary audio WebSocket message."""
    return _AUDIO_HEADER.pack(int(kind), stream, t_ms) + pcm_s16le


def decode_audio_chunk(payload: bytes) -> tuple[AudioKind, int, int, bytes]:
    """Unpack a binary audio WebSocket message."""
    if len(payload) < _AUDIO_HEADER.size:
        raise ValueError(f"Audio chunk too short: {len(payload)} bytes")
    kind_id, stream, t_ms = _AUDIO_HEADER.unpack_from(payload, 0)
    return AudioKind(kind_id), stream, t_ms, payload[_AUDIO_HEADER.size :]


def encode_json_msg(msg: HarnessOutboundMsg | ModelOutboundMsg) -> str:
    """JSON text of a message. A directive without a natural-language `text` (tapes before v4) leaves the key
    out, so its wire form is exactly the pre-v4 one and older model-side parsers keep accepting it."""
    if isinstance(msg, DirectiveMsg) and not msg.text:
        return msg.model_dump_json(exclude={"text"})
    return msg.model_dump_json()


def parse_harness_msg(raw: str) -> HarnessOutboundMsg:
    data = json.loads(raw)
    msg_type = data.get("type")
    if msg_type == "session_start":
        return SessionStartMsg.model_validate(data)
    if msg_type == "companion_alignment":
        return CompanionAlignmentMsg.model_validate(data)
    if msg_type == "directive":
        return DirectiveMsg.model_validate(data)
    if msg_type == "event":
        return CallEventMsg.model_validate(data)
    if msg_type == "session_end":
        return SessionEndMsg.model_validate(data)
    raise ValueError(f"Unknown harness message type: {msg_type!r}")


def parse_model_msg(raw: str) -> ModelOutboundMsg:
    """Parse one model → harness JSON message; raises `ProtocolError` (a `ValueError`) on anything else."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ProtocolError("malformed_message", f"invalid JSON: {exc}"[:300]) from exc
    if not isinstance(data, dict):
        raise ProtocolError("malformed_message", f"message is not a JSON object: {type(data).__name__}")
    msg_type = data.get("type")
    model = _MODEL_MSG_TYPES.get(msg_type) if isinstance(msg_type, str) else None
    if model is None:
        raise ProtocolError("unknown_message_type", f"Unknown model message type: {msg_type!r}"[:300])
    try:
        msg = model.model_validate(data)
    except ValidationError as exc:
        raise ProtocolError("malformed_message", f"invalid {msg_type!r} message: {exc}"[:300]) from exc
    assert isinstance(msg, ModelReadyMsg | FrameReadyMsg | ModelErrorMsg)
    return msg
