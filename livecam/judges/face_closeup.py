"""Face close-ups for the vision judge: is the face, and above all are the eyes, as clean as in the portrait?

In a full-body 9:16 call the face is about 150 px wide. The rubric judge sees the whole picture and gives
almost every clean call the same realism, and a learned sharpness metric (TOPIQ-NR) reads grain in the iris
as detail: on 2026-12-31 it rated a model with scribbled eyes above a clean one on 5 of 5 calls. So the judge
gets one sheet per call: the portrait's face and eyes, and the same crops at moments drawn from the hash of
the file, all aligned to the same size. Calibration: `sim/face_calib/README.md`, section "Close-ups".

The score of a call is the mean of (eyes + face) / 2 over the worse half of the moments, 0-10. A plain mean
hides a face that melts for a third of the call; a low percentile jumps between 0 and 10 with the moments.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    import numpy as np

    from livecam.metrics.face import FaceObs

CLOSEUP_MOMENTS: Final[int] = 8
CLOSEUP_MIN_MOMENTS: Final[int] = 4  # fewer moments with a face: not measured
_RETRY_S: Final[tuple[float, ...]] = (0.0, 0.4, 0.8, 1.2)  # the face may be turned away at the drawn moment
_SIDE: Final[int] = 384  # aligned face
_CELL: Final[int] = 256  # face in the sheet
_GAP: Final[int] = 6
# FaceMesh points (eye corners, nose tip, mouth corners) and where they go in the aligned face
_POINTS: Final[tuple[int, ...]] = (33, 133, 362, 263, 1, 61, 291)
_CANON: Final[tuple[tuple[float, float], ...]] = (
    (0.29, 0.40), (0.425, 0.40), (0.575, 0.40), (0.71, 0.40), (0.50, 0.57), (0.39, 0.71), (0.61, 0.71),
)

PROMPT: Final[str] = """\
You check the face quality of a live avatar video. The image has two rows. The first cell of each row is the \
reference portrait of the persona; the other cells are {n} moments of one call, in reading order ({top} in \
the first row, {bottom} in the second). Each cell shows the face and, under it, the same eyes enlarged.
Compare every moment with the reference portrait and look closely at the eyes first. All cells were \
enlarged the same way, so ignore a general softness that the whole cell shares.
Defects to look for: grainy, speckled, scribbled or smeared irises; pupils that are missing, doubled or of \
different shape; eyes that look in different directions; melted, waxy or blurred face features; a warped \
nose, mouth or teeth; a different person than in the portrait. Closed eyes, laughing and other expressions \
are NOT defects.
Score each moment 0-10: 10 clean natural face and eyes like a real photo; 7 small flaws you notice only when \
enlarged; 5 visibly artificial eyes or skin; 3 broken eyes or smeared features; 0 melted or deformed face.
Answer with JSON only: {{"moments":[{{"eyes":0,"face":0,"defect":"few words or empty"}}, ... {n} items in \
reading order, portraits excluded]}}"""


@dataclass(frozen=True)
class FaceSheet:
    jpeg: bytes
    times_s: tuple[float, ...]

    @property
    def n(self) -> int:
        return len(self.times_s)


@dataclass(frozen=True)
class FaceCloseup:
    """The judge's close-up scores of one call; `score` None = too few moments show a face."""

    score: float | None
    eyes: tuple[float, ...] = ()
    face: tuple[float, ...] = ()
    defects: tuple[str, ...] = ()
    times_s: tuple[float, ...] = ()
    model: str = ""


def _align(bgr: np.ndarray, obs: FaceObs) -> np.ndarray:
    import cv2
    import numpy as np

    src = obs.landmarks[list(_POINTS)].astype(np.float32)
    dst = (np.array(_CANON) * _SIDE).astype(np.float32)
    m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    return cv2.warpAffine(bgr, m, (_SIDE, _SIDE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def _cell(aligned: np.ndarray) -> np.ndarray:
    """The face, and under it the eyes at 1.7x the size."""
    import cv2
    import numpy as np

    s = _SIDE
    face = cv2.resize(aligned, (_CELL, _CELL), interpolation=cv2.INTER_CUBIC)
    eyes = aligned[int(0.31 * s): int(0.49 * s), int(0.20 * s): int(0.80 * s)]
    h = int(eyes.shape[0] * _CELL / eyes.shape[1])
    return np.vstack([face, cv2.resize(eyes, (_CELL, h), interpolation=cv2.INTER_CUBIC)])


def build_sheet(
    mp4: Path, portrait: Path, *, duration_s: float, moments: int = CLOSEUP_MOMENTS
) -> FaceSheet | None:
    """Sheet of a recording; None when too few moments show a face. Raises when a file cannot be read."""
    import cv2
    import numpy as np

    from livecam.metrics.assets import resolve_cv_assets
    from livecam.metrics.face import FaceTracker
    from livecam.metrics.recording import face_sample_times

    ref = cv2.imread(str(portrait))
    cap = cv2.VideoCapture(str(mp4))
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if ref is None or w <= 0 or h <= 0:
            raise RuntimeError(f"cannot read {portrait.name if ref is None else mp4.name}")
        assets = resolve_cv_assets().require()

        def aligned(img: np.ndarray) -> np.ndarray | None:
            with FaceTracker(assets, w, h, track=False) as tracker:
                obs = tracker(img)
            return None if obs is None else _align(img, obs)

        # the portrait at the size it has in the call: its cell must not look sharper than a perfect stream
        por = aligned(cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA))
        if por is None:
            raise RuntimeError("no face found in the persona portrait")
        cells: list[np.ndarray] = []
        times: list[float] = []
        for t0 in face_sample_times(mp4, duration_s, moments):
            for dt in _RETRY_S:
                t = min(t0 + dt, max(0.0, duration_s - 0.1))
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, frame = cap.read()
                face = aligned(frame) if ok else None
                if face is not None:
                    cells.append(_cell(face))
                    times.append(round(t, 2))
                    break
    finally:
        cap.release()
    if len(cells) < CLOSEUP_MIN_MOMENTS:
        return None
    ref_cell = _cell(por)
    top = (len(cells) + 1) // 2
    blank = np.full_like(ref_cell, 255)
    rows = [[ref_cell, *cells[:top]], [ref_cell, *cells[top:], *([blank] * (2 * top - len(cells)))]]
    gap_v = np.full((ref_cell.shape[0], _GAP, 3), 255, np.uint8)
    strips = [np.hstack([x for c in row for x in (c, gap_v)]) for row in rows]
    sheet = np.vstack([strips[0], np.full((_GAP, strips[0].shape[1], 3), 255, np.uint8), strips[1]])
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("cannot encode the face sheet")
    return FaceSheet(jpeg=buf.tobytes(), times_s=tuple(times))


def closeup_messages(sheet: FaceSheet) -> list[dict[str, Any]]:
    top = (sheet.n + 1) // 2
    img = base64.b64encode(sheet.jpeg).decode("ascii")
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT.format(n=sheet.n, top=top, bottom=sheet.n - top)},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
            ],
        }
    ]


_NUM = r'"?(\d+(?:\.\d+)?)"?'
_ITEM = re.compile(rf'"eyes"\s*:\s*{_NUM}\s*,\s*"face"\s*:\s*{_NUM}(?:[^{{}}]*?"defect"\s*:\s*"([^"]*)")?')


def parse_closeup(content: str, sheet: FaceSheet, model: str) -> FaceCloseup | None:
    """The scores of an answer; None when it does not hold exactly one pair of scores per moment.

    Broken JSON is read pair by pair: 3 of 96 calibration answers were not valid JSON."""
    rows: list[tuple[float, float, str]] = []
    try:
        data = json.loads(content[content.index("{"): content.rindex("}") + 1])
        rows = [(float(m["eyes"]), float(m["face"]), str(m.get("defect") or "")) for m in data["moments"]]
    except (ValueError, KeyError, TypeError, AttributeError):
        rows = [(float(a), float(b), d or "") for a, b, d in _ITEM.findall(content)]
    if len(rows) != sheet.n or any(not (0.0 <= x <= 10.0) for e, f, _ in rows for x in (e, f)):
        return None
    worst = sorted((e + f) / 2.0 for e, f, _ in rows)[: sheet.n // 2]
    score = sum(worst) / len(worst)
    return FaceCloseup(
        score=round(score, 4),
        eyes=tuple(e for e, _, _ in rows),
        face=tuple(f for _, f, _ in rows),
        defects=tuple(d[:120] for _, _, d in rows),
        times_s=sheet.times_s,
        model=model,
    )
