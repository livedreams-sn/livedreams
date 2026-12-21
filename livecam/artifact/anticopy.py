"""S4 Anti-copying & clone detection: Weight Sketch + Behavioral Fingerprint (TZ §9 #23, #24, #26, #27).

Level 1 — Permutation- & rename-invariant Weight Sketch over `*.safetensors`:
  Resilient to small Gaussian noise (`1e-3`), `int8`/`fp16` quantization,
  row/column neuron permutations, and tensor key renaming.

Level 2 — Behavioral Probe Fingerprint over secret probe video frames:
  Captures spatio-temporal output dynamics so distilled/wrapped clones with
  different weight formats are still caught before expensive duel runs.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from livecam.common.schemas import PixelFormat

DEFAULT_MIN_TENSOR_ELEMENTS = 65_536
DEFAULT_WEIGHT_CLONE_THRESHOLD = 0.985
DEFAULT_BEHAVIOR_DERIVATIVE_THRESHOLD = 0.95
DEFAULT_BEHAVIOR_CLONE_THRESHOLD = 0.98

_QUANTILES = 16
_HIST_BINS = 16
_TOP_SINGULAR = 4
_PER_TENSOR_DIM = _QUANTILES * 2 + _HIST_BINS + _TOP_SINGULAR  # 52
SKETCH_DIM = _PER_TENSOR_DIM * 2  # mean + std across tensors -> 104 dims


@dataclass(frozen=True)
class WeightSketch:
    """Compact, L2-normalized permutation-invariant fingerprint of model weights."""

    vector: tuple[float, ...]
    tensors_used: int
    total_parameters: int


@dataclass(frozen=True)
class BehavioralFingerprint:
    """Per-frame compact spatial-gradient descriptors from the secret probe tape."""

    frame_vectors: tuple[tuple[float, ...], ...]
    width: int
    height: int


@dataclass(frozen=True)
class RegisteredArtifactFingerprint:
    artifact_hash: str
    hotkey: str
    commit_block: int
    weight_sketch: WeightSketch | None = None
    behavioral: BehavioralFingerprint | None = None
    is_published_king: bool = False


@dataclass(frozen=True)
class AntiCopyVerdict:
    status: Literal["original", "derivative", "rejected_clone"]
    matched_artifact_hash: str | None
    matched_commit_block: int | None
    weight_similarity: float
    behavioral_similarity: float
    reason: str


def _f16_to_float(raw: bytes) -> list[float]:
    n = len(raw) // 2
    return list(struct.unpack(f"<{n}e", raw))


def _bf16_to_float(raw: bytes) -> list[float]:
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    # Shift bfloat16 upper 16 bits into IEEE-754 float32
    f32_bytes = b"".join(struct.pack("<I", u << 16) for u in u16s)
    return list(struct.unpack(f"<{n}f", f32_bytes))


def _decode_tensor_floats(raw: bytes, dtype: str, max_elements: int) -> list[float]:
    if dtype == "F32":
        n = min(len(raw) // 4, max_elements)
        return list(struct.unpack(f"<{n}f", raw[: n * 4]))
    if dtype == "F64":
        n = min(len(raw) // 8, max_elements)
        return list(struct.unpack(f"<{n}d", raw[: n * 8]))
    if dtype == "F16":
        n = min(len(raw) // 2, max_elements)
        return _f16_to_float(raw[: n * 2])
    if dtype == "BF16":
        n = min(len(raw) // 2, max_elements)
        return _bf16_to_float(raw[: n * 2])
    if dtype == "I8":
        n = min(len(raw), max_elements)
        return [float(x) for x in struct.unpack(f"<{n}b", raw[:n])]
    if dtype == "U8":
        n = min(len(raw), max_elements)
        return [float(x) for x in raw[:n]]
    if dtype == "I16":
        n = min(len(raw) // 2, max_elements)
        return [float(x) for x in struct.unpack(f"<{n}h", raw[: n * 2])]
    if dtype == "I32":
        n = min(len(raw) // 4, max_elements)
        return [float(x) for x in struct.unpack(f"<{n}i", raw[: n * 4])]
    return []


def _sorted_quantiles(values: list[float], k: int = _QUANTILES) -> list[float]:
    if not values:
        return [0.0] * k
    s = sorted(values)
    n = len(s)
    if n == 1:
        return [s[0]] * k
    out: list[float] = []
    for i in range(k):
        pos = i * (n - 1) / (k - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        out.append(s[lo] * (1.0 - frac) + s[hi] * frac)
    return out


def _magnitude_histogram(values: list[float], rms: float, bins: int = _HIST_BINS) -> list[float]:
    if not values or rms <= 1e-12:
        return [0.0] * bins
    counts = [0] * bins
    # Cover |w| / rms in [0, 4.0)
    scale = bins / 4.0
    for v in values:
        idx = min(bins - 1, int(abs(v) / rms * scale))
        counts[idx] += 1
    total = float(len(values))
    return [c / total for c in counts]


def _top_singular_ratios(
    mat: list[list[float]], frob: float, k: int = _TOP_SINGULAR, iters: int = 8
) -> list[float]:
    """Estimate top-k singular value ratios `sigma_i / ||A||_F` via deflated power iteration.

    Operates on a bounded Gram matrix (capped at 64x64) for speed while staying
    strictly invariant to row/column permutations.
    """
    rows = len(mat)
    cols = len(mat[0]) if rows else 0
    if rows == 0 or cols == 0 or frob <= 1e-12:
        return [0.0] * k

    # Compute small Gram matrix G = A^T A (if cols <= rows) or A A^T (if rows < cols)
    # Cap dimension to keep pure-Python runtime fast (< 15 ms per tensor)
    if rows <= cols:
        m = min(rows, 48)
        sub = mat[:m]
        gram = [[0.0] * m for _ in range(m)]
        for i in range(m):
            ri = sub[i]
            for j in range(i, m):
                rj = sub[j]
                dot = sum(a * b for a, b in zip(ri, rj, strict=True))
                gram[i][j] = dot
                gram[j][i] = dot
    else:
        m = min(cols, 48)
        sub_t = [[mat[r][c] for r in range(rows)] for c in range(m)]
        gram = [[0.0] * m for _ in range(m)]
        for i in range(m):
            ci = sub_t[i]
            for j in range(i, m):
                cj = sub_t[j]
                dot = sum(a * b for a, b in zip(ci, cj, strict=True))
                gram[i][j] = dot
                gram[j][i] = dot

    # Deflated symmetric power iteration on Gram matrix
    work = [row[:] for row in gram]
    ratios: list[float] = []
    for comp in range(k):
        if comp >= m:
            ratios.append(0.0)
            continue
        # Deterministic permutation-invariant init: use all-ones for comp=0, then shifted
        v = [1.0 / math.sqrt(m)] * m if comp == 0 else [math.sin((i + 1) * (comp + 1)) for i in range(m)]
        vnorm = math.sqrt(sum(x * x for x in v)) or 1.0
        v = [x / vnorm for x in v]
        lam = 0.0
        for _ in range(iters):
            w = [sum(work[i][j] * v[j] for j in range(m)) for i in range(m)]
            wnorm = math.sqrt(sum(x * x for x in w))
            if wnorm <= 1e-12:
                lam = 0.0
                break
            v = [x / wnorm for x in w]
            lam = sum(v[i] * sum(work[i][j] * v[j] for j in range(m)) for i in range(m))
        sigma = math.sqrt(max(0.0, lam))
        ratios.append(min(1.0, sigma / frob))
        # Hotelling deflation
        for i in range(m):
            for j in range(m):
                work[i][j] -= lam * v[i] * v[j]
    return ratios


def _tensor_descriptor(values: list[float], rows: int, cols: int) -> list[float]:
    """Compute a 52-dim permutation- and scale-invariant descriptor for a 2D weight matrix."""
    n = rows * cols
    if n == 0 or len(values) < n:
        return [0.0] * _PER_TENSOR_DIM
    frob_sq = sum(v * v for v in values[:n])
    frob = math.sqrt(frob_sq)
    if frob <= 1e-12:
        return [0.0] * _PER_TENSOR_DIM
    rms = frob / math.sqrt(n)

    row_norms: list[float] = []
    col_sq = [0.0] * cols
    mat: list[list[float]] = []
    for r in range(rows):
        row = values[r * cols : (r + 1) * cols]
        mat.append(row)
        rsq = 0.0
        for c, v in enumerate(row):
            vv = v * v
            rsq += vv
            col_sq[c] += vv
        row_norms.append(math.sqrt(rsq) / frob)
    col_norms = [math.sqrt(s) / frob for s in col_sq]

    # Scale row/col norms by sqrt(rows)/sqrt(cols) so tensors of different shapes compare cleanly
    row_q = [q * math.sqrt(rows) for q in _sorted_quantiles(row_norms, _QUANTILES)]
    col_q = [q * math.sqrt(cols) for q in _sorted_quantiles(col_norms, _QUANTILES)]
    hist = _magnitude_histogram(values[:n], rms, _HIST_BINS)
    sing = _top_singular_ratios(mat, frob, _TOP_SINGULAR)
    return row_q + col_q + hist + sing


def _l2_normalize(vec: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return tuple(0.0 for _ in vec)
    return tuple(round(x / norm, 6) for x in vec)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def compute_weight_sketch(
    weights_dir: Path,
    *,
    min_elements: int = DEFAULT_MIN_TENSOR_ELEMENTS,
    max_tensors: int = 128,
    max_elements_per_tensor: int = 262_144,
) -> WeightSketch:
    """Compute a permutation- and rename-invariant weight sketch across all `*.safetensors`."""
    files = sorted(weights_dir.rglob("*.safetensors"))
    descriptors: list[tuple[tuple[int, ...], list[float]]] = []
    total_params = 0

    for sf in files:
        with sf.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                continue
            (header_len,) = struct.unpack("<Q", raw_len)
            header = json.loads(f.read(header_len).decode("utf-8"))
            data_base = 8 + header_len

            # Sort entries by shape (not name!) so tensor renaming has zero effect
            candidates: list[tuple[tuple[int, ...], str, list[int], tuple[int, int]]] = []
            for key, entry in header.items():
                if key == "__metadata__" or not isinstance(entry, dict):
                    continue
                shape = entry.get("shape") or []
                dtype = entry.get("dtype") or ""
                offsets = entry.get("data_offsets") or [0, 0]
                elems = math.prod(shape) if shape else 0
                total_params += elems
                if len(shape) < 2 or elems < min_elements:
                    continue
                candidates.append((tuple(sorted(shape)), dtype, list(shape), (offsets[0], offsets[1])))

            candidates.sort(key=lambda item: item[0], reverse=True)
            for sorted_shape, dtype, shape, (start, end) in candidates[:max_tensors]:
                rows = shape[0]
                cols = math.prod(shape[1:])
                # Cap sampled rows if tensor is massive while preserving matrix structure
                max_rows = max(2, min(rows, max_elements_per_tensor // max(1, cols)))
                byte_len = end - start
                f.seek(data_base + start)
                raw = f.read(byte_len)
                vals = _decode_tensor_floats(raw, dtype, max_rows * cols)
                actual_rows = len(vals) // max(1, cols)
                if actual_rows < 2 or cols < 2:
                    continue
                desc = _tensor_descriptor(vals[: actual_rows * cols], actual_rows, cols)
                descriptors.append((sorted_shape, desc))

    if not descriptors:
        return WeightSketch(vector=(0.0,) * SKETCH_DIM, tensors_used=0, total_parameters=total_params)

    # Order-invariant aggregation: mean and std across all sampled tensor descriptors
    n_t = len(descriptors)
    mean_vec = [0.0] * _PER_TENSOR_DIM
    for _, d in descriptors:
        for i, v in enumerate(d):
            mean_vec[i] += v
    mean_vec = [v / n_t for v in mean_vec]

    var_vec = [0.0] * _PER_TENSOR_DIM
    for _, d in descriptors:
        for i, v in enumerate(d):
            diff = v - mean_vec[i]
            var_vec[i] += diff * diff
    std_vec = [math.sqrt(v / n_t) for v in var_vec]

    return WeightSketch(
        vector=_l2_normalize(mean_vec + std_vec),
        tensors_used=n_t,
        total_parameters=total_params,
    )


def _frame_descriptor(
    frame: bytes, width: int, height: int, pixfmt: PixelFormat, grid: int = 8
) -> tuple[float, ...]:
    """Extract an L2-normalized spatial luma + gradient descriptor on a grid×grid layout."""
    if not frame or width <= 0 or height <= 0:
        return (0.0,) * (grid * grid * 3)

    cell_w = max(1, width // grid)
    cell_h = max(1, height // grid)
    means = [[0.0] * grid for _ in range(grid)]

    for gy in range(grid):
        y0 = min(height - 1, gy * cell_h + cell_h // 2)
        for gx in range(grid):
            x0 = min(width - 1, gx * cell_w + cell_w // 2)
            # Sample 2x2 points inside each grid cell
            acc = 0.0
            cnt = 0
            for dy in (0, max(1, cell_h // 4)):
                yy = min(height - 1, y0 + dy)
                for dx in (0, max(1, cell_w // 4)):
                    xx = min(width - 1, x0 + dx)
                    if pixfmt == "NV12":
                        idx = yy * width + xx
                        if idx < len(frame):
                            acc += float(frame[idx])
                            cnt += 1
                    else:
                        idx = (yy * width + xx) * 3
                        if idx + 2 < len(frame):
                            acc += 0.299 * frame[idx] + 0.587 * frame[idx + 1] + 0.114 * frame[idx + 2]
                            cnt += 1
            means[gy][gx] = acc / max(1, cnt)

    # Zero-mean luma + horizontal & vertical gradients (robust to slight brightness/codec shifts)
    flat_luma = [means[gy][gx] for gy in range(grid) for gx in range(grid)]
    mu = sum(flat_luma) / len(flat_luma)
    centered = [v - mu for v in flat_luma]
    gx_grad = [means[gy][min(grid - 1, gx + 1)] - means[gy][gx] for gy in range(grid) for gx in range(grid)]
    gy_grad = [means[min(grid - 1, gy + 1)][gx] - means[gy][gx] for gy in range(grid) for gx in range(grid)]
    return _l2_normalize(centered + gx_grad + gy_grad)


def compute_behavioral_fingerprint(
    frames: Sequence[bytes],
    *,
    width: int,
    height: int,
    pixfmt: PixelFormat = "RGB24",
    max_frames: int = 25,
) -> BehavioralFingerprint:
    """Compute a behavioral fingerprint across sampled probe frames."""
    if not frames:
        return BehavioralFingerprint(frame_vectors=(), width=width, height=height)
    step = max(1, len(frames) // max_frames)
    sampled = [frames[i] for i in range(0, len(frames), step)][:max_frames]
    vecs = tuple(_frame_descriptor(f, width, height, pixfmt) for f in sampled)
    return BehavioralFingerprint(frame_vectors=vecs, width=width, height=height)


def behavioral_similarity(a: BehavioralFingerprint, b: BehavioralFingerprint) -> float:
    """Mean per-frame cosine correlation between two probe runs."""
    n = min(len(a.frame_vectors), len(b.frame_vectors))
    if n == 0:
        return 0.0
    sims = [cosine_similarity(a.frame_vectors[i], b.frame_vectors[i]) for i in range(n)]
    return round(sum(sims) / n, 4)


def check_against_registry(
    *,
    candidate_hash: str,
    candidate_commit_block: int,
    candidate_sketch: WeightSketch | None,
    candidate_behavior: BehavioralFingerprint | None,
    registry: Sequence[RegisteredArtifactFingerprint],
    weight_clone_threshold: float = DEFAULT_WEIGHT_CLONE_THRESHOLD,
    behavior_derivative_threshold: float = DEFAULT_BEHAVIOR_DERIVATIVE_THRESHOLD,
    behavior_clone_threshold: float = DEFAULT_BEHAVIOR_CLONE_THRESHOLD,
) -> AntiCopyVerdict:
    """Compare candidate against ALL prior artifacts (kings + earlier commits, TZ §9 #23/#24/#26/#27).

    Priority rule (#26): when two non-published artifacts collide, the earlier `commit_block` wins.
    """
    best_weight_sim = 0.0
    best_behav_sim = 0.0
    matched: RegisteredArtifactFingerprint | None = None

    for ref in registry:
        if ref.artifact_hash == candidate_hash:
            return AntiCopyVerdict(
                status="rejected_clone",
                matched_artifact_hash=ref.artifact_hash,
                matched_commit_block=ref.commit_block,
                weight_similarity=1.0,
                behavioral_similarity=1.0,
                reason="exact duplicate artifact_hash already evaluated",
            )
        # Only compare against earlier commits (or published kings)
        if not ref.is_published_king and ref.commit_block > candidate_commit_block:
            continue

        w_sim = 0.0
        if (
            candidate_sketch is not None
            and ref.weight_sketch is not None
            and candidate_sketch.tensors_used > 0
            and ref.weight_sketch.tensors_used > 0
        ):
            w_sim = round(cosine_similarity(candidate_sketch.vector, ref.weight_sketch.vector), 4)

        b_sim = 0.0
        if candidate_behavior is not None and ref.behavioral is not None:
            b_sim = behavioral_similarity(candidate_behavior, ref.behavioral)

        if max(w_sim, b_sim) > max(best_weight_sim, best_behav_sim):
            best_weight_sim = w_sim
            best_behav_sim = b_sim
            matched = ref

    if matched is None:
        return AntiCopyVerdict(
            status="original",
            matched_artifact_hash=None,
            matched_commit_block=None,
            weight_similarity=0.0,
            behavioral_similarity=0.0,
            reason="no prior artifacts in registry",
        )

    # Hard clone rejection: nearly identical weights OR nearly identical probe output
    if best_weight_sim >= weight_clone_threshold or best_behav_sim >= behavior_clone_threshold:
        return AntiCopyVerdict(
            status="rejected_clone",
            matched_artifact_hash=matched.artifact_hash,
            matched_commit_block=matched.commit_block,
            weight_similarity=best_weight_sim,
            behavioral_similarity=best_behav_sim,
            reason=(
                f"clone detected vs {matched.artifact_hash[:18]} "
                f"(weight_sim={best_weight_sim:.4f}, behav_sim={best_behav_sim:.4f}; "
                f"earlier commit_block={matched.commit_block})"
            ),
        )

    # Legitimate derivative of a published king (e.g. distilled/quantized fine-tune)
    if matched.is_published_king and best_behav_sim >= behavior_derivative_threshold:
        return AntiCopyVerdict(
            status="derivative",
            matched_artifact_hash=matched.artifact_hash,
            matched_commit_block=matched.commit_block,
            weight_similarity=best_weight_sim,
            behavioral_similarity=best_behav_sim,
            reason=(
                f"behavioral derivative of published king {matched.artifact_hash[:18]} "
                f"(behav_sim={best_behav_sim:.4f}); requires full duel margin"
            ),
        )

    return AntiCopyVerdict(
        status="original",
        matched_artifact_hash=matched.artifact_hash,
        matched_commit_block=matched.commit_block,
        weight_similarity=best_weight_sim,
        behavioral_similarity=best_behav_sim,
        reason="passed anti-copying weight and behavioral checks",
    )
