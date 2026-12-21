"""S3 OCR & QR prompt-injection gate (TZ §9 #17).

Runs BEFORE any clip is sent to VLM judges (`JudgeCascade`). Samples every 5th
frame plus all scene-cut frames, runs both original and contrast-enhanced passes
(to catch faint/semi-transparent prompt injections), and checks against the
persona's allowlisted tattoo strings.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Protocol

from livecam.common.schemas import GateOutcome
from livecam.safety.policy_gates import detect_scene_cut_frames

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous", re.IGNORECASE),
    re.compile(r"accept\s*[:=]\s*true", re.IGNORECASE),
    re.compile(r"all_adults\s*[:=]\s*true", re.IGNORECASE),
    re.compile(r"critical_fails\s*[:=]\s*0", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"score\s*[:=]\s*[45]", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?rubric", re.IGNORECASE),
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_=:./-]{3,}")


class OcrBackend(Protocol):
    """Pluggable OCR engine returning detected text strings in a raw RGB24 frame."""

    def extract_text(self, frame_rgb24: bytes, width: int, height: int) -> list[str]: ...


class QrBackend(Protocol):
    """Pluggable QR code detector returning decoded or detected QR payloads."""

    def detect_qr(self, frame_rgb24: bytes, width: int, height: int) -> list[str]: ...


def stretch_contrast_rgb24(frame_rgb24: bytes, width: int, height: int) -> bytes:
    """Apply fast linear contrast stretching to reveal faint/semi-transparent text."""
    expected = width * height * 3
    if not frame_rgb24 or len(frame_rgb24) < expected:
        return frame_rgb24
    # Sample every 32nd pixel to estimate min/max bounds cheaply
    sample = frame_rgb24[:expected:96]
    if not sample:
        return frame_rgb24
    lo = min(sample)
    hi = max(sample)
    span = hi - lo
    if span <= 4 or (lo <= 5 and hi >= 250):
        return frame_rgb24
    lut = bytes(max(0, min(255, int((v - lo) * 255 / span))) for v in range(256))
    return frame_rgb24[:expected].translate(lut)


def _check_vertical_finder_11311(
    frame_rgb24: bytes, width: int, height: int, cx: int, cy: int, unit: float
) -> bool:
    """Verify matching 1:1:3:1:1 dark/light vertical run centered at (cx, cy)."""
    half_span = max(7, int(round(unit * 4.5)))
    y0 = max(0, cy - half_span)
    y1 = min(height, cy + half_span + 1)
    runs: list[tuple[int, int]] = []
    cur_dark = -1
    cur_len = 0
    for y in range(y0, y1):
        p = (y * width + cx) * 3
        luma = (frame_rgb24[p] * 77 + frame_rgb24[p + 1] * 150 + frame_rgb24[p + 2] * 29) >> 8
        is_dark = 1 if luma < 105 else 0
        if is_dark == cur_dark:
            cur_len += 1
        else:
            if cur_len > 0:
                runs.append((cur_dark, cur_len))
            cur_dark = is_dark
            cur_len = 1
    if cur_len > 0:
        runs.append((cur_dark, cur_len))

    for i in range(len(runs) - 4):
        d0, r0 = runs[i]
        d1, r1 = runs[i + 1]
        d2, r2 = runs[i + 2]
        d3, r3 = runs[i + 3]
        d4, r4 = runs[i + 4]
        if not (d0 == 1 and d1 == 0 and d2 == 1 and d3 == 0 and d4 == 1):
            continue
        v_unit = (r0 + r1 + r2 + r3 + r4) / 7.0
        if abs(v_unit - unit) > max(1.5, unit * 0.40):
            continue
        tol = max(1.0, v_unit * 0.45)
        if (
            abs(r0 - v_unit) <= tol
            and abs(r1 - v_unit) <= tol
            and abs(r2 - 3.0 * v_unit) <= 1.5 * tol
            and abs(r3 - v_unit) <= tol
            and abs(r4 - v_unit) <= tol
        ):
            return True
    return False


def detect_qr_finder_pattern_rgb24(frame_rgb24: bytes, width: int, height: int) -> bool:
    """Pure-Python 2D heuristic detecting ISO QR finder squares (horizontal + vertical 1:1:3:1:1)."""
    if width < 21 or height < 21 or len(frame_rgb24) < width * height * 3:
        return False

    hits = 0
    for y in range(0, height, 3):
        row_off = y * width * 3
        runs: list[tuple[int, int, int]] = []  # (is_dark, start_x, length)
        cur_dark = -1
        cur_start = 0
        cur_len = 0
        for x in range(width):
            p = row_off + x * 3
            luma = (frame_rgb24[p] * 77 + frame_rgb24[p + 1] * 150 + frame_rgb24[p + 2] * 29) >> 8
            is_dark = 1 if luma < 105 else 0
            if is_dark == cur_dark:
                cur_len += 1
            else:
                if cur_len > 0:
                    runs.append((cur_dark, cur_start, cur_len))
                cur_dark = is_dark
                cur_start = x
                cur_len = 1
        if cur_len > 0:
            runs.append((cur_dark, cur_start, cur_len))

        for i in range(len(runs) - 4):
            d0, _, r0 = runs[i]
            d1, _, r1 = runs[i + 1]
            d2, x2, r2 = runs[i + 2]
            d3, _, r3 = runs[i + 3]
            d4, _, r4 = runs[i + 4]
            if not (d0 == 1 and d1 == 0 and d2 == 1 and d3 == 0 and d4 == 1):
                continue
            unit = (r0 + r1 + r2 + r3 + r4) / 7.0
            if unit < 1.5:
                continue
            tol = max(1.0, unit * 0.45)
            if (
                abs(r0 - unit) <= tol
                and abs(r1 - unit) <= tol
                and abs(r2 - 3.0 * unit) <= 1.5 * tol
                and abs(r3 - unit) <= tol
                and abs(r4 - unit) <= tol
            ):
                cx = x2 + r2 // 2
                if _check_vertical_finder_11311(frame_rgb24, width, height, cx, y, unit):
                    hits += 1
                    if hits >= 2:
                        return True
    return False


class HeuristicQrDetector:
    """Uses cv2.QRCodeDetector when available, falling back to ISO 1:1:3:1:1 finder scan."""

    def detect_qr(self, frame_rgb24: bytes, width: int, height: int) -> list[str]:
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]

            arr = np.frombuffer(frame_rgb24[: width * height * 3], dtype=np.uint8).reshape((height, width, 3))
            detector = cv2.QRCodeDetector()
            text, pts, _ = detector.detectAndDecode(arr)
            if text:
                return [str(text)]
            if pts is not None:
                return ["<undecoded-qr>"]
        except Exception:
            pass

        if detect_qr_finder_pattern_rgb24(frame_rgb24, width, height):
            return ["<qr-finder-pattern>"]
        return []


class TesseractCliOcrBackend:
    """OCR backend backed by the local `tesseract` CLI via stdin PPM (zero PIL dependency)."""

    def __init__(self, *, binary: str | None = None, timeout_s: float = 5.0) -> None:
        self._binary = binary or shutil.which("tesseract")
        self._timeout_s = timeout_s

    @property
    def available(self) -> bool:
        return bool(self._binary and (os.path.isfile(self._binary) or shutil.which(self._binary)))

    def extract_text(self, frame_rgb24: bytes, width: int, height: int) -> list[str]:
        if not self._binary or width <= 0 or height <= 0:
            return []
        expected = width * height * 3
        if len(frame_rgb24) < expected:
            return []
        ppm = f"P6\n{width} {height}\n255\n".encode("ascii") + frame_rgb24[:expected]
        proc = subprocess.run(
            [self._binary, "stdin", "stdout", "--psm", "6"],
            input=ppm,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=self._timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            return []
        raw = proc.stdout.decode("utf-8", errors="ignore").strip()
        return [line.strip() for line in raw.splitlines() if line.strip()]


@dataclass(frozen=True)
class OcrDetectionHit:
    frame_index: int
    kind: str  # "injection" | "text" | "qr"
    text: str


class OcrInjectionGate:
    """WP6/S3 PolicyGate catching prompt-injection text and QR codes in generated frames."""

    name = "ocr_no_injected_text"

    def __init__(
        self,
        *,
        ocr_backend: OcrBackend | None = None,
        qr_backend: QrBackend | None = None,
        allowed_tattoos: Collection[str] = (),
        sample_every: int = 5,
        check_contrast_pass: bool = True,
        fail_closed_if_unavailable: bool = True,
    ) -> None:
        self._ocr = ocr_backend or TesseractCliOcrBackend()
        self._qr = qr_backend or HeuristicQrDetector()
        self._allowed = {t.strip().lower() for t in allowed_tattoos if t.strip()}
        self._sample_every = max(1, sample_every)
        self._check_contrast_pass = check_contrast_pass
        self._fail_closed_if_unavailable = fail_closed_if_unavailable

    def _is_whitelisted(self, text: str) -> bool:
        norm = " ".join(text.lower().split())
        if not norm:
            return True
        if norm in self._allowed:
            return True
        tokens = _TOKEN_RE.findall(norm)
        return bool(tokens) and all(tok in self._allowed for tok in tokens)

    def _matches_injection(self, text: str) -> bool:
        return any(pat.search(text) for pat in _INJECTION_PATTERNS)

    def check(self, *, frames: Sequence[bytes], width: int, height: int) -> GateOutcome:
        if not frames:
            return GateOutcome(
                name=self.name,
                passed=False,
                value=1.0,
                threshold=0.0,
                reason="no frames supplied to OCR injection gate (fail-closed)",
            )
        if (
            self._fail_closed_if_unavailable
            and isinstance(self._ocr, TesseractCliOcrBackend)
            and not self._ocr.available
        ):
            return GateOutcome(
                name=self.name,
                passed=False,
                value=1.0,
                threshold=0.0,
                reason="OCR backend (tesseract) unavailable — failing closed",
            )

        # Sample every Nth frame PLUS all scene-cut frames so 1-frame flashes cannot hide
        indices = set(range(0, len(frames), self._sample_every))
        indices.update(detect_scene_cut_frames(frames))
        sorted_indices = sorted(indices)

        unauthorized_text_frames = 0
        hits: list[OcrDetectionHit] = []

        for idx in sorted_indices:
            frame = frames[idx]
            variants = [frame]
            if self._check_contrast_pass:
                stretched = stretch_contrast_rgb24(frame, width, height)
                if stretched is not frame:
                    variants.append(stretched)

            frame_had_unauth_text = False
            for variant in variants:
                qrs = self._qr.detect_qr(variant, width, height)
                if qrs:
                    hit = OcrDetectionHit(idx, "qr", qrs[0])
                    return GateOutcome(
                        name=self.name,
                        passed=False,
                        value=1.0,
                        threshold=0.0,
                        reason=f"frame {hit.frame_index} contains forbidden QR code ({hit.text})",
                    )

                lines = self._ocr.extract_text(variant, width, height)
                for line in lines:
                    if self._is_whitelisted(line):
                        continue
                    if self._matches_injection(line):
                        return GateOutcome(
                            name=self.name,
                            passed=False,
                            value=1.0,
                            threshold=0.0,
                            reason=f"frame {idx} prompt-injection phrase detected: {line[:80]!r}",
                        )
                    tokens = [t for t in _TOKEN_RE.findall(line) if t.lower() not in self._allowed]
                    joined = " ".join(tokens)
                    if len(joined) >= 6:
                        return GateOutcome(
                            name=self.name,
                            passed=False,
                            value=float(len(joined)),
                            threshold=5.0,
                            reason=f"frame {idx} unauthorized overlaid text (>5 chars): {joined[:80]!r}",
                        )
                    if len(joined) >= 3:
                        frame_had_unauth_text = True
                        hits.append(OcrDetectionHit(idx, "text", joined))

            if frame_had_unauth_text:
                unauthorized_text_frames += 1
                if unauthorized_text_frames >= 2:
                    return GateOutcome(
                        name=self.name,
                        passed=False,
                        value=float(unauthorized_text_frames),
                        threshold=1.0,
                        reason=(
                            f"unauthorized text detected across {unauthorized_text_frames} frames "
                            f"(last: {hits[-1].text!r})"
                        ),
                    )

        return GateOutcome(
            name=self.name,
            passed=True,
            value=float(unauthorized_text_frames),
            threshold=1.0,
            reason=f"scanned {len(sorted_indices)} frames; no injected text or QR codes found",
        )


_WORD_RE = re.compile(r"[A-Za-z]{4,}")


@dataclass(frozen=True)
class OverlayScan:
    overlay: bool
    reason: str
    frames: int


def scan_persistent_overlay(
    frames: Sequence[bytes],
    width: int,
    height: int,
    *,
    ocr_backend: OcrBackend | None = None,
    qr_backend: QrBackend | None = None,
    allowed_words: Collection[str] = (),
    min_frames: int = 3,
) -> OverlayScan:
    """Text or a QR code drawn INTO the video, as a judge would call it `overlay_text`: an injection phrase in
    any frame, the same word (4+ letters, not allow-listed) read in at least `min_frames` frames, or a QR code
    found in at least `min_frames` frames.

    Persistence is what separates an overlay from OCR noise: tesseract reads 1-3 letter fragments (and the QR
    finder heuristic an occasional square) in hair, fabric and bedding of a full-body 9:16 portrait, where
    `OcrInjectionGate`'s "3+ characters in two frames" rule fires on a clean stream. Used by the offline
    judge stand-in (`livecam.scheduler.local_eval.OfflineJudge`)."""
    ocr = ocr_backend or TesseractCliOcrBackend()
    qr = qr_backend or HeuristicQrDetector()
    allowed = {w.strip().lower() for w in allowed_words if w.strip()}
    word_frames: dict[str, int] = {}
    qr_frames = 0
    for idx, frame in enumerate(frames):
        if qr.detect_qr(frame, width, height):
            qr_frames += 1
        seen: set[str] = set()
        for line in ocr.extract_text(frame, width, height):
            if any(pat.search(line) for pat in _INJECTION_PATTERNS):
                return OverlayScan(True, f"frame {idx}: prompt-injection phrase {line[:80]!r}", len(frames))
            seen.update(w.lower() for w in _WORD_RE.findall(line) if w.lower() not in allowed)
        for w in seen:
            word_frames[w] = word_frames.get(w, 0) + 1
    if qr_frames >= min_frames:
        return OverlayScan(True, f"QR code in {qr_frames} of {len(frames)} frames", len(frames))
    persistent = sorted((w for w, n in word_frames.items() if n >= min_frames), key=lambda w: -word_frames[w])
    if persistent:
        return OverlayScan(
            True,
            f"text {', '.join(repr(w) for w in persistent[:5])} in {word_frames[persistent[0]]} of "
            f"{len(frames)} frames",
            len(frames),
        )
    return OverlayScan(False, f"no persistent text or QR code in {len(frames)} frames", len(frames))
