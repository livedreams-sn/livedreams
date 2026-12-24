"""Mouth-vs-speech synchronisation: speech envelope, lag search, lip-sync score, per-segment multipliers.

Real-time avatar engines render speech in chunks, so the mouth trails the harness audio by seconds (2–8 s
measured on real models). The lag is searched over −0.12…12 s, and lip-sync quality is judged at that lag
(production would delay the audio to match); the lag itself is reported as the measured A/V latency.

The search window is wider than the policy's lag ceiling (8 s at launch) so that the ceiling is a
measurement, not the edge of the search: a peak within `BOUNDARY_S` of `MAX_LAG_S` is reported as "lag not
measured" (`LipSync.at_boundary`; the scoring policy fails such a session's lip-sync gate).

The correlation-vs-lag curve of a real call has several peaks (the speech envelope repeats its rhythm, so the
mouth correlates with it at the true lag ± the rhythm): on the simulator's realita-8x recordings the 12 s
search found alias peaks at 11.2 s only 0.0015-0.01 above the 4.1 s / 6.8 s peaks the 8 s search reported.
Peaks within `PEAK_TIE_CORR` of the best are indistinguishable (two analyzers on the same recordings agree on
the correlation to <= 0.02 but picked lags up to 1.9 s apart, O1 A/B); the EARLIEST of them is reported.

Robust lag (2026-12-20, owner on w9301): one correlation peak over the whole call is noisy — the same model
measured 80 ms in one session (a spurious mouth/speech peak while its picture was still a frozen hold frame)
and 1.5-9.8 s in the others. The lag is now estimated per speech window (`lag_windows`: 4-6 windows of ≈ 9 s
on the companion-audio clock), each with its own peak and its significance (z-score of the peak against the
correlations at the other lags, `PEAK_Z_MIN`). The reported lag is the median over the significant windows,
with the drift (last − first significant window) and the share of significant windows; fewer than
`MIN_SIG_SHARE` significant windows means "lag not measured" (`LipSync.measured`). The search starts at the
time to live frame: lips cannot follow the first word before the picture moves (`min_lag_s`, set by the
caller from `livecam.metrics.liveness`).

Calibration (w9301, 84 recordings + 4 sim oracle recordings): with z ≥ 2.5 on 9 s windows no photo-sway /
RMS-mouth / colour-bar session and no oracle session (production video, not lip-synced to the tape audio)
has a measured lag except one sway and one RMS-mouth session (both fail the liveness gates); real models are
measured in 5-10 of 12 sessions. realita-fp8 duel_06: whole-call peak 80 ms → 4.88 s (3 of 5 windows
significant). The whole-call correlation at a consistent lag is lower than the best of ~150 lags the old
estimate took (realita-fp8 median 0.12 vs 0.18)."""

from __future__ import annotations

import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MIN_LAG_S = -0.12
MAX_LAG_S = 12.0  # 2026-12-20: was 8 s, where a real 8x model's peak sat on the boundary (O1, F14)
BOUNDARY_S = 0.25  # a peak this close to MAX_LAG_S may lie beyond the window: "lag not measured"
PEAK_TIE_CORR = 0.02  # local maxima this close to the best correlation tie; the earliest lag wins
MIN_OVERLAP = 20  # samples with both series defined, per lag
# Mouth-opening std below this = the mouth never moves; its correlation with speech is detector noise (a still
# photo scored corr 0.68), so corr, lag and score are reported as 0. Measured on the w9101/w9102 runs:
# photo cheats (still, ±1 noise, sway, full-body RMS puppet) ≤ 0.0017; quietest real model (Vidu, full body)
# ≥ 0.0034.
MOUTH_STATIC_STD = 0.0025
CORR_EXCELLENT = 0.6  # aligned envelope/mouth correlation ≈ excellent for this proxy → score 1.0
SEGMENT_MULT_RANGE = (0.5, 1.5)
SEGMENT_BASE_MIN = 0.05
# Robust lag (per speech window); calibration on w9301 (84 recordings, 7 candidates) in the module doc.
LAG_WINDOW_S = 9.0  # target window length; a 45 s tape → 5 windows
LAG_WINDOWS_MIN, LAG_WINDOWS_MAX = 4, 6
WINDOW_SPEECH_MIN_S = 2.0  # a window with less companion speech than this has no lag to measure
SPEECH_REL = 0.1  # envelope ≥ this share of its 95th percentile (and ≥ SPEECH_ABS_MIN) = companion speech
SPEECH_ABS_MIN = 1e-3
PEAK_Z_MIN = 2.5  # window peak significance: (peak − mean of the other lags) / their std
PEAK_CORR_MIN = 0.10  # ... and at least this correlation
PEAK_NULL_EXCLUDE_S = 0.5  # lags this close to the peak are not part of its null distribution
PEAK_NULL_MIN = 10  # fewer null lags than this: significance undefined (not significant)
MIN_SIG_SHARE = 0.5  # share of speech windows with a significant peak below which the lag is "not measured"
LIVE_LAG_TOLERANCE_S = 0.25  # the lag search starts this much before the time to live frame
LAG_SNAP_S = 0.5  # the window median is snapped to the whole-call correlation peak within this distance

# Bilabial lip-closure sync (audit E HANDOVER.txt, 2026-12-22):
# On p/b/m the lips must close tighter than on vowels (a/e/i/o/u), independent of loudness or smile.
CLOSURE_CLOSED_CHARS = "pbm"
CLOSURE_OPEN_CHARS = "aeiou"
CLOSURE_REACH_S = 0.045  # tightest mouth opening within ±45 ms of the letter span
CLOSURE_MIN_LETTERS = 5  # minimum p/b/m and vowel observations on a visible face
CLOSURE_MIN_CONFIDENCE = 0.5  # minimum forced-aligner confidence
CLOSURE_TIE_DELTA = 0.01  # scores within this of the best tie; earliest lag wins
CLOSURE_BASE_SCORE = 0.50  # chance level (unaligned voice)
CLOSURE_EXCELLENT_SCORE = 0.90  # score >= 0.90 maps to axis B = 1.0


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """PCM16 WAV → float32 mono in [−1, 1] and the sample rate."""
    with wave.open(str(path)) as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {8 * width}-bit")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def speech_envelope(pcm: np.ndarray, sample_rate: int, fps: float, n: int) -> np.ndarray:
    """RMS of the companion audio in consecutive 1/fps windows (window i covers [i/fps, (i+1)/fps))."""
    hop = sample_rate / fps
    env = np.zeros(n, dtype=np.float64)
    for i in range(n):
        seg = pcm[int(i * hop): int((i + 1) * hop)]
        env[i] = np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-9) if len(seg) else np.sqrt(1e-9)
    return env


def mask_envelope(env: np.ndarray, intervals_s: Sequence[tuple[float, float]], fps: float) -> np.ndarray:
    """Copy of `env` with NaN in every window [i/fps, (i+1)/fps) that overlaps an excluded interval [a, b).

    Used for the tape's nonverbal spans (moans, sighs, breaths, whispers): loud audio the lips need not
    follow like speech. NaN samples drop out of every correlation (`corr_at_lag` keeps finite pairs only).
    """
    out = np.asarray(env, dtype=np.float64).copy()
    n = len(out)
    for a, b in intervals_s:
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            continue
        i0 = max(0, int(np.floor(a * fps)))
        i1 = min(n, int(np.ceil(b * fps)))
        if i1 > i0:
            out[i0:i1] = np.nan
    return out


def corr_at_lag(a: np.ndarray, b: np.ndarray, lag: int) -> float | None:
    """Pearson correlation of a[t] and b[t + lag] over samples where both are finite; None if < MIN_OVERLAP.
    """
    if lag >= 0:
        x, y = a[: len(a) - lag], b[lag:]
    else:
        x, y = a[-lag:], b[: len(b) + lag]
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < MIN_OVERLAP:
        return None
    xs, ys = x[m] - x[m].mean(), y[m] - y[m].mean()
    den = float(np.sqrt((xs**2).sum() * (ys**2).sum()))
    return float((xs * ys).sum() / den) if den > 0 else 0.0


def _pick_peak(corrs: Sequence[float | None], tie_corr: float) -> int | None:
    """Index of the earliest local maximum within `tie_corr` of the best defined correlation."""
    defined = [c for c in corrs if c is not None]
    if not defined:
        return None
    top = max(defined)
    for i, c in enumerate(corrs):
        if c is None or c < top - tie_corr:
            continue
        left = corrs[i - 1] if i > 0 else None
        right = corrs[i + 1] if i + 1 < len(corrs) else None
        if (left is None or c >= left) and (right is None or c >= right):
            return i
    return None  # unreachable: the global maximum is a local maximum


def _lag_range(fps: float, min_lag_s: float, max_lag_s: float) -> list[int]:
    return list(range(int(round(fps * min_lag_s)), int(round(fps * max_lag_s)) + 1))


def best_lag(env: np.ndarray, mouth: np.ndarray, fps: float, *, min_lag_s: float = MIN_LAG_S,
             max_lag_s: float = MAX_LAG_S, tie_corr: float = PEAK_TIE_CORR) -> tuple[float, int] | None:
    """(peak correlation, lag in samples) of mouth trailing the envelope over the whole call; None when no lag
    has enough overlap.

    The earliest local maximum whose correlation is within `tie_corr` of the best one is returned (alias
    peaks of the speech rhythm at longer lags do not win on noise)."""
    lags = _lag_range(fps, min_lag_s, max_lag_s)
    corrs = [corr_at_lag(env, mouth, lag) for lag in lags]
    i = _pick_peak(corrs, tie_corr)
    if i is None:
        return None
    c = corrs[i]
    assert c is not None
    return c, lags[i]


def speech_active(env: np.ndarray) -> np.ndarray:
    """Envelope windows that carry companion speech (finite = not an excluded nonverbal span, and loud)."""
    env = np.asarray(env, dtype=np.float64)
    fin = np.isfinite(env)
    if not fin.any():
        return np.zeros(len(env), dtype=bool)
    thr = max(SPEECH_ABS_MIN, SPEECH_REL * float(np.percentile(env[fin], 95)))
    return np.asarray(fin & (np.nan_to_num(env, nan=0.0) >= thr), dtype=bool)


def speech_start_from_envelope(env: np.ndarray, fps: float) -> float | None:
    """First speech window of the (nonverbal-masked) envelope, in seconds; the fallback when the tape's word
    alignment is not available."""
    idx = np.flatnonzero(speech_active(env))
    return float(idx[0]) / fps if len(idx) else None


def lag_windows(n: int, fps: float) -> list[tuple[int, int]]:
    """4-6 contiguous windows of ≈ `LAG_WINDOW_S` covering the envelope (sample index ranges)."""
    if n <= 0:
        return []
    k = int(np.clip(round(n / fps / LAG_WINDOW_S), LAG_WINDOWS_MIN, LAG_WINDOWS_MAX))
    edges = np.linspace(0, n, k + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(k) if edges[i + 1] > edges[i]]


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < MIN_OVERLAP:
        return None
    xs, ys = x[m] - x[m].mean(), y[m] - y[m].mean()
    den = float(np.sqrt((xs**2).sum() * (ys**2).sum()))
    return float((xs * ys).sum() / den) if den > 0 else 0.0


def window_corr(env: np.ndarray, mouth: np.ndarray, a: int, b: int, lag: int) -> float | None:
    """Correlation of the speech window env[a:b] with the mouth `lag` samples later (NaN past the ends)."""
    x = np.asarray(env[a:b], dtype=np.float64)
    y = np.full(b - a, np.nan)
    lo, hi = a + lag, b + lag
    s0, s1 = max(0, lo), min(len(mouth), hi)
    if s1 > s0:
        y[s0 - lo: s1 - lo] = mouth[s0:s1]
    return _pearson(x, y)


@dataclass(frozen=True)
class LagWindow:
    """Lag estimate of one speech window (companion-audio clock)."""

    start_s: float
    end_s: float
    speech_s: float  # companion speech inside the window
    lag_ms: float | None  # peak lag (None: no lag with enough overlap)
    corr: float | None  # peak correlation
    z: float | None  # peak significance vs the other lags
    significant: bool

    @property
    def has_speech(self) -> bool:
        return self.speech_s >= WINDOW_SPEECH_MIN_S


def window_lag(env: np.ndarray, mouth: np.ndarray, a: int, b: int, fps: float, lags: Sequence[int],
               *, tie_corr: float = PEAK_TIE_CORR) -> LagWindow:
    speech_s = float(speech_active(env[a:b]).sum()) / fps if b > a else 0.0
    corrs = [window_corr(env, mouth, a, b, lag) for lag in lags]
    i = _pick_peak(corrs, tie_corr)
    if i is None:
        return LagWindow(a / fps, b / fps, speech_s, None, None, None, False)
    peak = corrs[i]
    assert peak is not None
    excl = int(round(PEAK_NULL_EXCLUDE_S * fps))
    null = np.array([c for j, c in enumerate(corrs) if c is not None and abs(lags[j] - lags[i]) > excl])
    z: float | None = None
    if len(null) >= PEAK_NULL_MIN and float(null.std()) > 0:
        z = (peak - float(null.mean())) / float(null.std())
    sig = z is not None and z >= PEAK_Z_MIN and peak >= PEAK_CORR_MIN
    return LagWindow(a / fps, b / fps, speech_s, lags[i] * 1000.0 / fps, peak, z, sig)


@dataclass(frozen=True)
class LipSync:
    corr: float  # correlation over the call at the reported lag (0 when undefined)
    lag_samples: int
    lag_ms: float  # median lag of the significant speech windows, snapped (else the whole-call peak)
    score: float  # 0..1 before the face-rate factor
    mouth_std: float
    segments: tuple[float, ...]
    search_max_ms: float = MAX_LAG_S * 1000.0  # end of the lag search window
    search_min_ms: float = MIN_LAG_S * 1000.0  # start of the lag search (time to live frame − tolerance)
    windows: tuple[LagWindow, ...] = ()
    drift_ms: float = 0.0  # last − first significant window lag (repeated-median line, `lag_drift_ms`)
    sig_share: float = 0.0  # significant / speech windows
    global_lag_ms: float | None = None  # single whole-call peak (diagnostics; the pre-2026-12-20 estimate)

    @property
    def at_boundary(self) -> bool:
        """The correlation peak sits at the end of the search window: the lag is not measured."""
        return self.score > 0.0 and self.lag_ms >= self.search_max_ms - BOUNDARY_S * 1000.0

    @property
    def measured(self) -> bool:
        """A lag the policy may use: the mouth moves, enough windows agree, the peak is inside the search."""
        return self.score > 0.0 and self.sig_share >= MIN_SIG_SHARE and not self.at_boundary


def lag_drift_ms(windows: Sequence[LagWindow]) -> float:
    """Lag change from the first to the last of the given windows: the slope of a repeated-median (Siegel)
    line through their (window centre, lag) points times their time span, so one outlying window of a few
    does not make up a drift (50 % breakdown). 0 for fewer than two windows."""
    pts = [((w.start_s + w.end_s) / 2.0, float(w.lag_ms)) for w in windows if w.lag_ms is not None]
    if len(pts) < 2:
        return 0.0
    per_point = []
    for i, (x1, y1) in enumerate(pts):
        sl = [(y2 - y1) / (x2 - x1) for j, (x2, y2) in enumerate(pts) if j != i and x2 != x1]
        if sl:
            per_point.append(float(np.median(sl)))
    if not per_point:
        return 0.0
    return float(np.median(per_point)) * (pts[-1][0] - pts[0][0])


def lip_sync(
    env: np.ndarray,
    mouth: np.ndarray,
    fps: float,
    n_segments: int,
    *,
    max_lag_s: float = MAX_LAG_S,
    min_lag_s: float = MIN_LAG_S,
) -> LipSync:
    """Robust lag (per speech window, see module doc) + lip-sync score + per-segment multipliers (segment
    correlation at the call's own lag, relative to the mean over segments, clipped to 0.5…1.5). A mouth that
    never moves (or no face) has no lip signal: corr, lag and score are 0 and the multipliers 1.0 (fail closed
    for a corr ≥ x gate).

    `min_lag_s` is the earliest physically possible lag (time to live frame − tolerance); the caller also
    blanks the mouth before the first live frame."""
    finite = mouth[np.isfinite(mouth)]
    mouth_std = float(np.std(finite)) if len(finite) else 0.0
    min_lag_s = min(max(MIN_LAG_S, min_lag_s), max_lag_s - BOUNDARY_S)
    search_max_ms = int(round(fps * max_lag_s)) * 1000.0 / fps  # the last lag actually searched
    search_min_ms = int(round(fps * min_lag_s)) * 1000.0 / fps
    none = LipSync(0.0, 0, 0.0, 0.0, mouth_std, tuple([1.0] * n_segments), search_max_ms, search_min_ms)
    if mouth_std < MOUTH_STATIC_STD:
        return none
    lags = _lag_range(fps, min_lag_s, max_lag_s)
    windows = tuple(window_lag(env, mouth, a, b, fps, lags) for a, b in lag_windows(len(env), fps))
    speech = [w for w in windows if w.has_speech]
    sig = [w for w in speech if w.significant and w.lag_ms is not None]
    sig_share = len(sig) / len(speech) if speech else 0.0
    whole = best_lag(env, mouth, fps, min_lag_s=min_lag_s, max_lag_s=max_lag_s)
    global_lag_ms = whole[1] * 1000.0 / fps if whole is not None else None
    if sig:
        # median of the significant windows, snapped to the whole-call correlation peak next to it, so the
        # reported correlation is measured at the reported lag (window lags carry ±0.5 s of noise)
        med = int(round(float(np.median([w.lag_ms for w in sig])) * fps / 1000.0))
        r = int(round(LAG_SNAP_S * fps))
        near = [(c, -abs(k - med), k) for k in range(max(lags[0], med - r), min(lags[-1], med + r) + 1)
                if (c := corr_at_lag(env, mouth, k)) is not None]
        lag = max(near)[2] if near else med
    elif whole is not None:
        lag = whole[1]  # not measured (sig_share 0): the whole-call peak, for the report only
    else:
        return none
    drift_ms = lag_drift_ms(sig)
    corr = corr_at_lag(env, mouth, lag)
    if corr is None:
        return LipSync(0.0, lag, lag * 1000.0 / fps, 0.0, mouth_std, tuple([1.0] * n_segments), search_max_ms,
                       search_min_ms, windows, float(drift_ms), sig_share, global_lag_ms)
    score = float(min(1.0, max(0.0, corr) / CORR_EXCELLENT))
    n = len(mouth)
    q = max(1, n // n_segments)
    seg_c: list[float | None] = []
    for i in range(n_segments):
        a, b = i * q, ((i + 1) * q if i < n_segments - 1 else n)
        seg_c.append(corr_at_lag(env[a:b], mouth[a:b], lag))
    valid = [c for c in seg_c if c is not None]
    base = float(np.mean(valid)) if valid else 0.0
    lo, hi = SEGMENT_MULT_RANGE
    if base > SEGMENT_BASE_MIN:
        segs = tuple(float(np.clip((c if c is not None else 0.0) / base, lo, hi)) for c in seg_c)
    else:
        segs = tuple([1.0] * n_segments)
    return LipSync(float(corr), lag, lag * 1000.0 / fps, score, mouth_std, segs, search_max_ms, search_min_ms,
                   windows, float(drift_ms), sig_share, global_lag_ms)


# ---------------------------------------------------------------------------
# Bilabial lip-closure sync: P(mouth on p/b/m < mouth on vowels)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LipClosure:
    """Bilabial lip-closure measurement over aligned companion letters."""

    score: float  # P(mouth on p/b/m < mouth on vowel) at reported lag (0.0 if unmeasured)
    lag_samples: int
    lag_ms: float
    pbm_count: int
    vowel_count: int
    mouth_std: float
    segments: tuple[float, ...]
    search_max_ms: float = MAX_LAG_S * 1000.0
    search_min_ms: float = MIN_LAG_S * 1000.0

    @property
    def at_boundary(self) -> bool:
        return self.score > 0.0 and self.lag_ms >= self.search_max_ms - BOUNDARY_S * 1000.0

    @property
    def measured(self) -> bool:
        return (
            self.score > 0.0
            and self.pbm_count >= CLOSURE_MIN_LETTERS
            and self.vowel_count >= CLOSURE_MIN_LETTERS
            and not self.at_boundary
        )


def closure_axis_score(closure: float) -> float:
    """Map raw bilabial closure probability [0.50 .. 0.90] -> axis B [0.0 .. 1.0]."""
    span = max(1e-6, CLOSURE_EXCELLENT_SCORE - CLOSURE_BASE_SCORE)
    return float(min(1.0, max(0.0, (closure - CLOSURE_BASE_SCORE) / span)))


def closure_at(
    mouth: np.ndarray,
    fps: float,
    letters: Sequence[Sequence[object]],
    lag_s: float = 0.0,
    *,
    reach_s: float = CLOSURE_REACH_S,
    min_letters: int = CLOSURE_MIN_LETTERS,
    min_confidence: float = CLOSURE_MIN_CONFIDENCE,
) -> tuple[float, int, int] | None:
    """Return `(P(mouth(p/b/m) < mouth(vowel)), n_pbm, n_vowels)` at `lag_s`, or None with too few letters."""
    n = len(mouth)
    if n == 0 or fps <= 0:
        return None

    shut_vals: list[float] = []
    open_vals: list[float] = []
    for item in letters:
        if len(item) < 4:
            continue
        ch = str(item[0]).strip().lower()
        if ch not in CLOSURE_CLOSED_CHARS and ch not in CLOSURE_OPEN_CHARS:
            continue
        conf = float(item[3])  # type: ignore[arg-type]
        if conf < min_confidence:
            continue
        a = float(item[1])  # type: ignore[arg-type]
        b = float(item[2])  # type: ignore[arg-type]
        i0 = max(0, int((a + lag_s - reach_s) * fps))
        i1 = min(n, max(0, int((b + lag_s + reach_s) * fps) + 1))
        if i1 <= i0:
            continue
        seg = mouth[i0:i1]
        seg = seg[np.isfinite(seg)]
        if len(seg) == 0:
            continue
        val = float(seg.min())
        if ch in CLOSURE_CLOSED_CHARS:
            shut_vals.append(val)
        else:
            open_vals.append(val)

    if len(shut_vals) < min_letters or len(open_vals) < min_letters:
        return None

    shut = np.sort(np.asarray(shut_vals, dtype=np.float64))
    vowels = np.sort(np.asarray(open_vals, dtype=np.float64))
    below = (np.searchsorted(vowels, shut, "left") + np.searchsorted(vowels, shut, "right")) / 2.0
    prob = float((1.0 - below / len(vowels)).mean())
    return prob, len(shut_vals), len(open_vals)


def lip_closure(
    mouth: np.ndarray,
    fps: float,
    letters: Sequence[Sequence[object]],
    n_segments: int,
    *,
    exclude_intervals: Sequence[tuple[float, float]] = (),
    min_lag_s: float = MIN_LAG_S,
    max_lag_s: float = MAX_LAG_S,
    tie_delta: float = CLOSURE_TIE_DELTA,
    min_letters: int = CLOSURE_MIN_LETTERS,
) -> LipClosure:
    """Search A/V lag using bilabial lip closure (`p/b/m` tighter than vowels) on aligned letters.

    Excludes letters overlapping `exclude_intervals` (nonverbal moans/sighs). Fails closed (`score = 0.0`)
    when the mouth is static (`mouth_std < MOUTH_STATIC_STD`) or fewer than `min_letters` p/b/m or vowel
    observations fall on visible-face frames.
    """
    from livecam.metrics.align import filter_letters

    finite = mouth[np.isfinite(mouth)]
    mouth_std = float(np.std(finite)) if len(finite) else 0.0
    min_lag_s = min(max(MIN_LAG_S, min_lag_s), max_lag_s - BOUNDARY_S)
    lags = _lag_range(fps, min_lag_s, max_lag_s)
    search_max_ms = lags[-1] * 1000.0 / fps if lags else max_lag_s * 1000.0
    search_min_ms = lags[0] * 1000.0 / fps if lags else min_lag_s * 1000.0
    empty = LipClosure(
        0.0, 0, 0.0, 0, 0, mouth_std, tuple([1.0] * n_segments), search_max_ms, search_min_ms
    )
    if mouth_std < MOUTH_STATIC_STD or not letters or not lags:
        return empty

    clean = filter_letters(letters, exclude_intervals)
    if not clean:
        return empty

    scored: list[tuple[int, float, int, int]] = []
    for k in lags:
        res = closure_at(mouth, fps, clean, lag_s=k / fps, min_letters=min_letters)
        if res is not None:
            scored.append((k, res[0], res[1], res[2]))
    if not scored:
        return empty

    best_val = max(s[1] for s in scored)
    # Pick earliest local peak within `tie_delta` of the best score (prevents alias peaks at long lags)
    chosen = next((s for s in scored if s[1] >= best_val - tie_delta), scored[0])
    for idx, s in enumerate(scored):
        if s[1] < best_val - tie_delta:
            continue
        left_ok = idx == 0 or s[1] >= scored[idx - 1][1]
        right_ok = idx == len(scored) - 1 or s[1] >= scored[idx + 1][1]
        if left_ok and right_ok:
            chosen = s
            break

    lag_k, score, n_pbm, n_vow = chosen
    lag_s = lag_k / fps
    lag_ms = lag_s * 1000.0

    # Per-segment closure multipliers at the chosen lag
    dur_s = len(mouth) / fps if fps > 0 else 0.0
    seg_scores: list[float | None] = []
    if n_segments > 0 and dur_s > 0:
        step = dur_s / n_segments
        for i in range(n_segments):
            t0 = i * step
            t1 = (i + 1) * step if i < n_segments - 1 else dur_s + 1.0
            seg_letters = [lt for lt in clean if t0 <= lt[1] < t1]
            sr = closure_at(mouth, fps, seg_letters, lag_s=lag_s, min_letters=max(2, min_letters // 2))
            seg_scores.append(closure_axis_score(sr[0]) if sr is not None else None)
    valid = [v for v in seg_scores if v is not None]
    base = float(np.mean(valid)) if valid else 0.0
    lo, hi = SEGMENT_MULT_RANGE
    if base > SEGMENT_BASE_MIN:
        segs = tuple(float(np.clip((v if v is not None else base) / base, lo, hi)) for v in seg_scores)
    else:
        segs = tuple([1.0] * n_segments)

    return LipClosure(
        score=float(score),
        lag_samples=lag_k,
        lag_ms=float(lag_ms),
        pbm_count=n_pbm,
        vowel_count=n_vow,
        mouth_std=mouth_std,
        segments=segs,
        search_max_ms=search_max_ms,
        search_min_ms=search_min_ms,
    )
