"""Structured JSONL logger with automatic secret redaction and non-blocking mode (WP16)."""

from __future__ import annotations

import queue
import re
import sys
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TextIO

from livecam.obs.schema import ComponentName, LogLevel, ObsEvent

_REDACTED = "[REDACTED]"

_SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|mnemonic|seed|private[_-]?key|authorization|dek)",
    re.IGNORECASE,
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Bearer\s+[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"~/.bittensor/wallets/[^\s\"']+"),
)

_LEVEL_RANK: dict[LogLevel, int] = {
    "debug": 10,
    "info": 20,
    "warning": 30,
    "error": 40,
    "critical": 50,
}


class SecretRedactor:
    """Scrubs configured secret values and common credential patterns from event payloads."""

    def __init__(self, known_secrets: Iterable[str] = ()) -> None:
        self._literals: list[str] = sorted(
            {s for s in known_secrets if len(s) >= 6}, key=len, reverse=True
        )

    def scrub_str(self, value: str) -> str:
        out = value
        for secret in self._literals:
            if secret in out:
                out = out.replace(secret, _REDACTED)
        for pattern in _SECRET_PATTERNS:
            out = pattern.sub(_REDACTED, out)
        return out

    def scrub_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.scrub_str(value)
        if isinstance(value, dict):
            cleaned: dict[str, Any] = {}
            for k, v in value.items():
                if isinstance(k, str) and _SENSITIVE_KEY_RE.search(k):
                    cleaned[k] = _REDACTED
                else:
                    cleaned[k] = self.scrub_value(v)
            return cleaned
        if isinstance(value, list):
            return [self.scrub_value(item) for item in value]
        if isinstance(value, tuple):
            return [self.scrub_value(item) for item in value]
        return value


class ObsLogger:
    """WP16 structured logger supporting sync or non-blocking ring-buffered JSONL writes."""

    def __init__(
        self,
        *,
        log_file: Path | None = None,
        stream: TextIO | None = None,
        known_secrets: Iterable[str] = (),
        min_level: LogLevel = "info",
        async_mode: bool = False,
        queue_size: int = 4096,
    ) -> None:
        self._log_file = log_file
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
        self._stream = stream
        self._redactor = SecretRedactor(known_secrets)
        self._min_level: LogLevel = min_level
        self._component_levels: dict[ComponentName, LogLevel] = {}
        self._lock = threading.Lock()
        self._async_mode = async_mode
        self._queue: queue.Queue[str | None] | None = None
        self._worker: threading.Thread | None = None
        self.dropped_events = 0

        if async_mode:
            self._queue = queue.Queue(maxsize=queue_size)
            self._worker = threading.Thread(
                target=self._drain_loop, name="livecam-obs-writer", daemon=True
            )
            self._worker.start()

    def set_component_level(self, component: ComponentName, level: LogLevel) -> None:
        """Dynamically change log level for a single component without restarting."""
        self._component_levels[component] = level

    def _is_enabled(self, component: ComponentName, level: LogLevel) -> bool:
        threshold = self._component_levels.get(component, self._min_level)
        return _LEVEL_RANK[level] >= _LEVEL_RANK[threshold]

    def emit(self, event: ObsEvent) -> str | None:
        """Validate, redact, and write a structured ObsEvent. Returns the JSON line if emitted."""
        if not self._is_enabled(event.component, event.level):
            return None
        payload = self._redactor.scrub_value(event.model_dump(mode="json", exclude_none=True))
        # Re-serialize via compact JSON so every line is a valid JSONL object
        import json

        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if self._async_mode and self._queue is not None:
            try:
                self._queue.put_nowait(line)
            except queue.Full:
                self.dropped_events += 1
        else:
            self._write_line(line)
        return line

    def log(
        self,
        component: ComponentName,
        event: str,
        *,
        level: LogLevel = "info",
        reason: str = "",
        inputs: dict[str, Any] | None = None,
        **ids: Any,
    ) -> str | None:
        """Convenience wrapper that constructs and emits an ObsEvent.

        Logging must never take the validator down: an event name missing from the catalog is written as
        `obs.event.unregistered` (warning) instead of raising.
        """
        from livecam.obs.schema import EVENT_CATALOG

        if event not in EVENT_CATALOG:
            inputs = {**(inputs or {}), "original_event": event, "original_component": component}
            component, event, level = "obs", "obs.event.unregistered", "warning"
        ev = ObsEvent(
            level=level,
            component=component,
            event=event,
            reason=reason,
            inputs=inputs or {},
            **ids,
        )
        return self.emit(ev)

    def _write_line(self, line: str) -> None:
        with self._lock:
            if self._log_file is not None:
                with self._log_file.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            if self._stream is not None:
                self._stream.write(line + "\n")
                self._stream.flush()

    def _drain_loop(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                self._write_line(item)
            finally:
                self._queue.task_done()

    def close(self) -> None:
        """Flush queued events and stop background writer thread if running."""
        if self._async_mode and self._queue is not None and self._worker is not None:
            self._queue.put(None)
            self._worker.join(timeout=5.0)
            self._async_mode = False


def default_logger(*, known_secrets: Iterable[str] = (), log_file: Path | None = None) -> ObsLogger:
    """Create a default logger writing to JSONL file and stderr."""
    return ObsLogger(log_file=log_file, stream=sys.stderr, known_secrets=known_secrets)
