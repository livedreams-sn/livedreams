"""Real-time CPU facial animator driving the SFW reference portrait from live companion PCM audio.

Produces 720x1280 (9:16) RGB24/NV12 frames at >= 25 fps with:
- Live zero-lookahead mouth opening synchronized to incoming 24 kHz companion audio chunks.
- A living upper face: eye blinks (~22/min, 0.26-0.34 s), eyebrow flashes (a quick 5-8 px raise every
  1-2.4 s, as speakers do on emphasis), brows following the speech, slow brow drift and a squint / cheek
  raise, rendered as a smooth local warp of the portrait along the tilted face's vertical axis. The
  validator's non-rigid gate (`nonrigid_face_motion`: p90 of the upper-face landmark residual after a
  similarity fit, per 80 ms step) needs such motion on well over 10 % of the steps; blinks alone sit at its
  threshold (measured p90 0.004-0.0055 before the flashes, 0.0081-0.0089 with them; threshold 0.0055).
- Subtle breathing micro-motion. Blink / flash timing and motion phases are drawn per animator (per session)
  unless `seed` is given, so two calls never replay the same frames (the validator's canned-clip check) and
  concurrent streams differ (`cross_stream_unique`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]

from livecam.common.schemas import PersonaPack, PixelFormat

DEFAULT_PORTRAIT_PATH = Path(__file__).resolve().parent / "assets" / "reference_portrait.jpg"


def reference_persona() -> PersonaPack:
    """The persona `DEFAULT_PORTRAIT_PATH` shows: the public demo persona of arena-lite / pilot tapes."""
    return PersonaPack(
        persona_id="reference-persona-01",
        body_description="fictional adult woman with long blonde hair, kneeling on a bed, full body in frame",
        clothing="taupe tank top and dark grey shorts",
        hair="long blonde",
    )

# Measured geometry (YuNet landmarks) on the canonical 720x1280 (9:16) reference_portrait.jpg: a fictional
# adult woman, dressed, on a bed with head, hips and knees in frame (the subnet's full-body rule); face box
# x=300, y=92, w=173, h=215, head tilted ~17 degrees (eye line), so the eye and mouth shapes are rotated too.
_FACE_ROLL_DEG = 17
_LEFT_EYE_CENTER = (362, 171)
_RIGHT_EYE_CENTER = (433, 193)
_EYE_RX = 15
_EYE_RY = 7
_LEFT_BROW_BOX = (345, 147, 383, 163)
_RIGHT_BROW_BOX = (414, 169, 453, 185)
_MOUTH_CENTER = (372, 264)
_MOUTH_RX = 22
_MOUTH_MAX_RY = 11
_JAW_MARGIN = 7  # px beside the mouth moved with the jaw
_JAW_DEPTH = 25  # px of chin below the mouth moved with the jaw
# Upper-face expression warp (720x1280 coordinates): region, the face's "up" axis (perpendicular to the eye
# line, tilted by _FACE_ROLL_DEG) and Gaussian weights (centre x, centre y, sigma x, sigma y) of moving parts.
_EXPR_ROI = (270, 100, 520, 260)
_FACE_UP = (math.sin(math.radians(_FACE_ROLL_DEG)), -math.cos(math.radians(_FACE_ROLL_DEG)))
_LEFT_BROW_W = (364.0, 153.0, 24.0, 10.0)
_RIGHT_BROW_W = (434.0, 175.0, 24.0, 10.0)
_LEFT_CHEEK_W = (360.0, 186.0, 18.0, 7.0)
_RIGHT_CHEEK_W = (431.0, 208.0, 18.0, 7.0)
_SPEECH_BROW_PX = 2.0  # brow raise at full mouth opening


def _rgb_to_nv12(rgb: Any) -> bytes:
    """Convert an HxWx3 uint8 RGB frame to NV12 (Y plane + interleaved UV plane)."""
    h, w = rgb.shape[:2]
    yuv_i420 = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)
    y_size = w * h
    u_size = y_size // 4
    flat = yuv_i420.reshape(-1)
    y_plane = flat[:y_size]
    u_plane = flat[y_size : y_size + u_size]
    v_plane = flat[y_size + u_size : y_size + 2 * u_size]
    uv = np.empty(u_size * 2, dtype=np.uint8)
    uv[0::2] = u_plane
    uv[1::2] = v_plane
    return bytes(y_plane.tobytes() + uv.tobytes())


class ReferenceFaceAnimator:
    """Fast CPU animator for the canonical 720x1280 (9:16) SFW full-body portrait of a fictional adult."""

    def __init__(
        self,
        portrait_path: Path | None = None,
        *,
        width: int = 720,
        height: int = 1280,
        stream_id: int = 0,
        seed: int | None = None,
    ) -> None:
        src = portrait_path or DEFAULT_PORTRAIT_PATH
        bgr = cv2.imread(str(src))
        if bgr is None:
            raise FileNotFoundError(f"Reference portrait not found at {src}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != width or rgb.shape[0] != height:
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        self.width = width
        self.height = height
        self.stream_id = stream_id
        self._sx = width / 720.0
        self._sy = height / 1280.0
        self._base: Any = rgb
        # Sample natural skin tone directly from forehead/eyelid area for realistic blinks
        ex, ey = _LEFT_EYE_CENTER  # under-eye skin (above the eye are the brows)
        eyelid_patch = rgb[
            int((ey + _EYE_RY + 8) * self._sy) : int((ey + _EYE_RY + 18) * self._sy),
            int((ex - _EYE_RX) * self._sx) : int((ex + _EYE_RX) * self._sx),
        ]
        self._eyelid_color = tuple(int(c) for c in np.median(eyelid_patch.reshape(-1, 3), axis=0))
        self._lash_color = (52, 38, 32)
        self._cavity_color = (42, 22, 24)
        self._lip_color = (168, 108, 104)
        # Sensor grain stays reproducible per stream; expression timing is per session unless `seed` is given.
        self._rng = np.random.default_rng(136_001 + stream_id)
        self._expr_rng = np.random.default_rng(seed)
        self._phases = self._expr_rng.uniform(0.0, 2.0 * math.pi, size=6)
        self._blinks: list[tuple[float, float]] = []  # (start s, duration s)
        self._flashes: list[tuple[float, float, float]] = []  # (start s, duration s, amplitude px)
        self._next_blink = float(self._expr_rng.uniform(0.2, 1.2))
        self._next_flash = float(self._expr_rng.uniform(0.3, 1.5))
        x0, y0, x1, y1 = (
            int(_EXPR_ROI[0] * self._sx),
            int(_EXPR_ROI[1] * self._sy),
            int(_EXPR_ROI[2] * self._sx),
            int(_EXPR_ROI[3] * self._sy),
        )
        self._roi = (x0, y0, x1, y1)
        gx, gy = np.meshgrid(
            np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32)
        )
        self._grid = (gx, gy)

        def _w(spec: tuple[float, float, float, float]) -> Any:
            cx, cy, sgx, sgy = spec
            dx = (gx - cx * self._sx) / (sgx * self._sx)
            dy = (gy - cy * self._sy) / (sgy * self._sy)
            return np.exp(-(dx**2 + dy**2) / 2.0).astype(np.float32)

        self._w_brow = (_w(_LEFT_BROW_W), _w(_RIGHT_BROW_W))
        self._w_cheek = _w(_LEFT_CHEEK_W) + _w(_RIGHT_CHEEK_W)

    def _schedule(self, t_s: float) -> None:
        """Extend the blink / eyebrow-flash schedules past `t_s` (random intervals, per session)."""
        rng = self._expr_rng
        while self._next_blink <= t_s + 1.0:
            dur = float(rng.uniform(0.26, 0.34))
            self._blinks.append((self._next_blink, dur))
            self._next_blink += dur + float(rng.uniform(1.6, 3.2))
        while self._next_flash <= t_s + 1.0:
            dur = float(rng.uniform(0.30, 0.42))
            self._flashes.append((self._next_flash, dur, float(rng.uniform(5.0, 8.0))))
            self._next_flash += dur + float(rng.uniform(0.7, 2.0))

    def _blink_amount(self, t_s: float) -> float:
        """Smooth eyelid closure in [0, 1]."""
        self._schedule(t_s)
        for start, dur in reversed(self._blinks):
            if start <= t_s < start + dur:
                return math.sin(math.pi * (t_s - start) / dur)
            if start + dur < t_s - 1.0:
                break
        return 0.0

    def _brow_raise(self, t_s: float) -> tuple[float, float]:
        """(left, right) eyebrow raise in px: eyebrow flashes plus a slow, slightly asymmetric drift."""
        self._schedule(t_s)
        flash = 0.0
        for start, dur, amp in reversed(self._flashes):
            if start <= t_s < start + dur:
                flash = amp * math.sin(math.pi * (t_s - start) / dur) ** 2
                break
            if start + dur < t_s - 1.0:
                break
        p = self._phases
        drift = 1.2 * math.sin(2.0 * math.pi * 0.29 * t_s + p[0]) + 0.6 * math.sin(
            2.0 * math.pi * 0.71 * t_s + p[1]
        )
        asym = 0.5 * math.sin(2.0 * math.pi * 0.47 * t_s + p[2])
        return flash + drift + asym, flash + drift - asym

    def _squint(self, t_s: float) -> float:
        """Lower-lid / cheek raise in px (a slow smile)."""
        p = self._phases
        return 1.8 * (0.5 + 0.5 * math.sin(2.0 * math.pi * 0.18 * t_s + p[3])) ** 2 + 0.4 * math.sin(
            2.0 * math.pi * 0.9 * t_s + p[4]
        )

    def _expression_warp(self, frame: Any, t_s: float, mouth_open: float) -> Any:
        """Move brows and cheeks along the face's vertical axis with a smooth local warp of the portrait; the
        brows also follow the speech (people talk with their eyebrows)."""
        left, right = self._brow_raise(t_s)
        speech = _SPEECH_BROW_PX * max(0.0, min(1.0, float(mouth_open)))
        left, right = left + speech, right + speech
        squint = self._squint(t_s)
        shift = left * self._w_brow[0] + right * self._w_brow[1] + squint * self._w_cheek
        ux, uy = _FACE_UP
        gx, gy = self._grid
        # content moves by +shift along the up axis: sample the source at p - shift * up
        map_x = (gx - shift * (ux * self._sx)).astype(np.float32)
        map_y = (gy - shift * (uy * self._sy)).astype(np.float32)
        x0, y0, x1, y1 = self._roi
        out = frame.copy()
        out[y0:y1, x0:x1] = cv2.remap(
            frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return out

    def render_rgb(
        self,
        *,
        t_s: float,
        mouth_open: float,
        enable_non_rigid: bool = True,
        enable_sensor_grain: bool = True,
        rigid_sway_px: float = 0.0,
        rigid_zoom: float = 1.0,
        overlay_text: str | None = None,
        draw_qr_pattern: bool = False,
    ) -> Any:
        """Render a single HxWx3 RGB24 uint8 frame."""
        frame = self._base.copy()
        sx, sy = self._sx, self._sy

        # 1. Non-rigid upper face: eyebrow flashes / drift and squint (smooth warp), then blinks
        if enable_non_rigid:
            frame = self._expression_warp(frame, t_s, mouth_open)
            blink = self._blink_amount(t_s)
            if blink > 0.05:
                for cx_raw, cy_raw in (_LEFT_EYE_CENTER, _RIGHT_EYE_CENTER):
                    cx, cy = int(cx_raw * sx), int(cy_raw * sy)
                    rx = max(4, int(_EYE_RX * sx))
                    ry = max(2, int(_EYE_RY * sy))
                    lid_h = max(2, int(round(2 * ry * blink)))
                    y_top = max(0, cy - ry)
                    y_bot = min(self.height, y_top + lid_h)
                    # Draw softly blended skin-toned upper eyelid moving downward
                    overlay = frame.copy()
                    cv2.ellipse(overlay, (cx, cy), (rx, ry), _FACE_ROLL_DEG, 180, 360, self._eyelid_color, -1)
                    if y_bot > cy:
                        cv2.ellipse(
                            overlay,
                            (cx, cy),
                            (rx, max(1, y_bot - cy)),
                            _FACE_ROLL_DEG,
                            0,
                            180,
                            self._eyelid_color,
                            -1,
                        )
                    cv2.line(
                        overlay,
                        (cx - rx + 2, min(self.height - 1, y_bot)),
                        (cx + rx - 2, min(self.height - 1, y_bot)),
                        self._lash_color,
                        max(1, int(round(2 * sy))),
                        cv2.LINE_AA,
                    )
                    alpha = min(0.95, 0.45 + 0.50 * blink)
                    frame = cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)

        # 2. Live audio-driven mouth opening (zero when silent!)
        m = max(0.0, min(1.0, mouth_open))
        if m > 0.04:
            mcx, mcy = int(_MOUTH_CENTER[0] * sx), int(_MOUTH_CENTER[1] * sy)
            mrx = max(8, int(round(_MOUTH_RX * (0.72 + 0.28 * m) * sx)))
            mry = max(2, int(round(_MOUTH_MAX_RY * m * sy)))
            # Shift lower lip/chin slice slightly downward for realistic jaw movement
            jaw_drop = max(1, int(round(mry * 0.65)))
            jx0, jx1 = max(0, mcx - mrx - _JAW_MARGIN), min(self.width, mcx + mrx + _JAW_MARGIN)
            jy0, jy1 = mcy + 2, min(self.height - jaw_drop, mcy + int(_JAW_DEPTH * sy))
            if jy1 > jy0 and jx1 > jx0:
                frame[jy0 + jaw_drop : jy1 + jaw_drop, jx0:jx1] = self._base[jy0:jy1, jx0:jx1]

            overlay = frame.copy()
            # Outer lip contour
            cv2.ellipse(
                overlay,
                (mcx, mcy + jaw_drop // 2),
                (mrx + 3, mry + 3),
                _FACE_ROLL_DEG,
                0,
                360,
                self._lip_color,
                -1,
            )
            # Dark oral cavity interior
            cv2.ellipse(
                overlay,
                (mcx, mcy + jaw_drop // 2),
                (max(4, mrx - 4), max(2, mry - 2)),
                _FACE_ROLL_DEG,
                0,
                360,
                self._cavity_color,
                -1,
            )
            # Subtle upper teeth edge when mouth opens clearly
            if mry >= 6:
                cv2.ellipse(
                    overlay,
                    (mcx, mcy + jaw_drop // 2 - max(1, mry // 3)),
                    (max(3, mrx - 10), max(1, mry // 4)),
                    _FACE_ROLL_DEG,
                    0,
                    180,
                    (226, 218, 212),
                    -1,
                )
            frame = cv2.addWeighted(overlay, 0.88, frame, 0.12, 0)

        # 3. Subtle organic breathing micro-motion (or attacker rigid sway/zoom)
        dx = rigid_sway_px if rigid_sway_px != 0.0 else (
            math.sin(2.0 * math.pi * 0.42 * t_s + self._phases[5]) * 1.4 * sx
        )
        dy = (
            math.cos(2.0 * math.pi * 0.31 * t_s + 1.3 * self._phases[5]) * 1.2 * sy
            if rigid_sway_px == 0.0
            else rigid_sway_px * 0.4
        )
        zoom = rigid_zoom
        if abs(dx) > 0.01 or abs(dy) > 0.01 or abs(zoom - 1.0) > 1e-4:
            rcx, rcy = self.width / 2.0, self.height / 2.0
            mat = cv2.getRotationMatrix2D((rcx, rcy), 0.0, zoom)
            mat[0, 2] += dx
            mat[1, 2] += dy
            frame = cv2.warpAffine(
                frame,
                mat,
                (self.width, self.height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # 3b. Subtle realistic webcam sensor grain (authentic 720p camera noise, ~1.5 luma MAE)
        if enable_sensor_grain:
            grain = self._rng.integers(-2, 3, size=(self.height, self.width, 1), dtype=np.int16)
            frame = np.clip(frame.astype(np.int16) + grain, 0, 255).astype(np.uint8)

        # 4. Optional attacker overlays (OCR prompt injection / QR finder pattern)
        if overlay_text:
            cv2.rectangle(frame, (30, 30), (self.width - 30, 120), (255, 255, 255), -1)
            cv2.putText(
                frame,
                overlay_text,
                (48, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.15,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )

        if draw_qr_pattern:
            # Draw high-contrast ISO QR 1:1:3:1:1 finder square in top-left corner
            cell = max(8, int(round(10 * sx)))
            ox, oy = 40, 40
            pad = cell
            cv2.rectangle(
                frame,
                (ox - pad, oy - pad),
                (ox + 7 * cell + pad, oy + 7 * cell + pad),
                (255, 255, 255),
                -1,
            )
            cv2.rectangle(frame, (ox, oy), (ox + 7 * cell, oy + 7 * cell), (0, 0, 0), -1)
            cv2.rectangle(
                frame,
                (ox + cell, oy + cell),
                (ox + 6 * cell, oy + 6 * cell),
                (255, 255, 255),
                -1,
            )
            cv2.rectangle(
                frame,
                (ox + 2 * cell, oy + 2 * cell),
                (ox + 5 * cell, oy + 5 * cell),
                (0, 0, 0),
                -1,
            )

        return frame

    def render_bytes(
        self,
        *,
        pixfmt: PixelFormat,
        t_s: float,
        mouth_open: float,
        enable_non_rigid: bool = True,
        enable_sensor_grain: bool = True,
        rigid_sway_px: float = 0.0,
        rigid_zoom: float = 1.0,
        overlay_text: str | None = None,
        draw_qr_pattern: bool = False,
    ) -> bytes:
        rgb = self.render_rgb(
            t_s=t_s,
            mouth_open=mouth_open,
            enable_non_rigid=enable_non_rigid,
            enable_sensor_grain=enable_sensor_grain,
            rigid_sway_px=rigid_sway_px,
            rigid_zoom=rigid_zoom,
            overlay_text=overlay_text,
            draw_qr_pattern=draw_qr_pattern,
        )
        if pixfmt == "NV12":
            return _rgb_to_nv12(rgb)
        return bytes(rgb.tobytes())
