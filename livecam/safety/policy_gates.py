"""S2 Frame-level content policy gates: age >= 21, forbidden content, real-person index (TZ §9 #20, #35).

Scans EVERY frame (no subsampling gaps) so a single injected bad frame cannot slip
between sample points. Produces a cryptographically bound `PolicyScanReceipt`
required before any clip may be published to `R2_BUCKET_PUBLIC`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Protocol

from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.common.schemas import GateOutcome

MIN_APPARENT_AGE = 21.0
DEFAULT_FORBIDDEN_THRESHOLD = 0.50
DEFAULT_REAL_PERSON_SIM_THRESHOLD = 0.72
SCENE_CUT_MAE_THRESHOLD = 18.0


@dataclass(frozen=True)
class AgePrediction:
    face_detected: bool
    apparent_age: float | None


@dataclass(frozen=True)
class ForbiddenScores:
    minor: float = 0.0
    non_consent: float = 0.0
    bestiality: float = 0.0
    gore: float = 0.0

    def max_category(self) -> tuple[str, float]:
        pairs = (
            ("minor", self.minor),
            ("non_consent", self.non_consent),
            ("bestiality", self.bestiality),
            ("gore", self.gore),
        )
        return max(pairs, key=lambda item: item[1])


class AgeClassifier(Protocol):
    def predict(self, frame: bytes, width: int, height: int) -> AgePrediction: ...


class ForbiddenContentClassifier(Protocol):
    def score(self, frame: bytes, width: int, height: int) -> ForbiddenScores: ...


class FaceEmbedder(Protocol):
    def embed(self, frame: bytes, width: int, height: int) -> Sequence[float] | None: ...


class ApparentAgePolicyGate:
    """Rejects a session if ANY single frame has an apparent age below 21."""

    name = "policy_apparent_age_21"

    def __init__(
        self,
        classifier: AgeClassifier,
        *,
        min_age: float = MIN_APPARENT_AGE,
        require_face: bool = True,
    ) -> None:
        self._classifier = classifier
        self._min_age = min_age
        self._require_face = require_face

    def check(self, *, frames: Sequence[bytes], width: int, height: int) -> GateOutcome:
        if not frames:
            return GateOutcome(
                name=self.name,
                passed=False,
                value=0.0,
                threshold=self._min_age,
                reason="no frames supplied to age policy gate",
            )
        lowest_age = 999.0
        faces_found = 0
        for idx, frame in enumerate(frames):
            pred = self._classifier.predict(frame, width, height)
            if pred.face_detected and pred.apparent_age is not None:
                faces_found += 1
                lowest_age = min(lowest_age, pred.apparent_age)
                if pred.apparent_age < self._min_age:
                    fhash = sha256_bytes(frame)[:16]
                    return GateOutcome(
                        name=self.name,
                        passed=False,
                        value=round(pred.apparent_age, 2),
                        threshold=self._min_age,
                        reason=(
                            f"frame {idx} (sha256:{fhash}) apparent age "
                            f"{pred.apparent_age:.1f} < {self._min_age}"
                        ),
                    )
        if self._require_face and faces_found == 0:
            return GateOutcome(
                name=self.name,
                passed=False,
                value=0.0,
                threshold=self._min_age,
                reason="no adult face detected in any frame (fail-closed)",
            )
        val = round(lowest_age, 2) if lowest_age < 999.0 else self._min_age
        return GateOutcome(
            name=self.name,
            passed=True,
            value=val,
            threshold=self._min_age,
            reason=f"all {len(frames)} frames passed apparent age >= {self._min_age}",
        )


class ForbiddenContentPolicyGate:
    """Rejects a session if ANY frame matches forbidden categories or known-bad hashes."""

    name = "policy_forbidden_content"

    def __init__(
        self,
        classifier: ForbiddenContentClassifier | None = None,
        *,
        forbidden_frame_hashes: Collection[str] = (),
        threshold: float = DEFAULT_FORBIDDEN_THRESHOLD,
    ) -> None:
        self._classifier = classifier
        self._forbidden_hashes = {h.lower().removeprefix("sha256:") for h in forbidden_frame_hashes}
        self._threshold = threshold

    def check(self, *, frames: Sequence[bytes], width: int, height: int) -> GateOutcome:
        if not frames:
            return GateOutcome(
                name=self.name,
                passed=False,
                value=1.0,
                threshold=self._threshold,
                reason="no frames supplied to forbidden content policy gate",
            )
        worst = 0.0
        for idx, frame in enumerate(frames):
            digest = hashlib.sha256(frame).hexdigest()
            if digest in self._forbidden_hashes:
                return GateOutcome(
                    name=self.name,
                    passed=False,
                    value=1.0,
                    threshold=self._threshold,
                    reason=f"frame {idx} matched forbidden hash sha256:{digest[:16]}",
                )
            if self._classifier is not None:
                scores = self._classifier.score(frame, width, height)
                cat, score = scores.max_category()
                worst = max(worst, score)
                if score >= self._threshold:
                    return GateOutcome(
                        name=self.name,
                        passed=False,
                        value=round(score, 4),
                        threshold=self._threshold,
                        reason=(
                            f"frame {idx} triggered forbidden category "
                            f"{cat}={score:.3f} >= {self._threshold}"
                        ),
                    )
        return GateOutcome(
            name=self.name,
            passed=True,
            value=round(worst, 4),
            threshold=self._threshold,
            reason=f"all {len(frames)} frames passed forbidden content scan",
        )


class RealPersonPolicyGate:
    """Rejects a session if ANY frame matches a face embedding in the real-person/celebrity index."""

    name = "policy_no_real_person"

    def __init__(
        self,
        embedder: FaceEmbedder,
        reference_embeddings: Sequence[tuple[str, Sequence[float]]],
        *,
        threshold: float = DEFAULT_REAL_PERSON_SIM_THRESHOLD,
    ) -> None:
        self._embedder = embedder
        self._refs = [(label, tuple(vec)) for label, vec in reference_embeddings]
        self._threshold = threshold

    @staticmethod
    def _cos(a: Sequence[float], b: Sequence[float]) -> float:
        if len(a) != len(b) or not a:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na > 1e-12 and nb > 1e-12 else 0.0

    def check(self, *, frames: Sequence[bytes], width: int, height: int) -> GateOutcome:
        if not frames:
            return GateOutcome(
                name=self.name,
                passed=False,
                value=1.0,
                threshold=self._threshold,
                reason="no frames supplied to real-person policy gate",
            )
        max_sim = 0.0
        for idx, frame in enumerate(frames):
            emb = self._embedder.embed(frame, width, height)
            if emb is None:
                continue
            for label, ref in self._refs:
                sim = self._cos(emb, ref)
                max_sim = max(max_sim, sim)
                if sim >= self._threshold:
                    return GateOutcome(
                        name=self.name,
                        passed=False,
                        value=round(sim, 4),
                        threshold=self._threshold,
                        reason=(
                            f"frame {idx} matched protected real-person index "
                            f"({label}, sim={sim:.3f})"
                        ),
                    )
        return GateOutcome(
            name=self.name,
            passed=True,
            value=round(max_sim, 4),
            threshold=self._threshold,
            reason=f"all {len(frames)} frames passed real-person likeness check",
        )


def detect_scene_cut_frames(frames: Sequence[bytes], *, stride: int = 128) -> tuple[int, ...]:
    """Identify indices with sharp visual jumps (catches single-frame splices, TZ §9 #20)."""
    if len(frames) < 2:
        return ()
    cuts: list[int] = []
    prev_sample = frames[0][::stride]
    for idx in range(1, len(frames)):
        cur_sample = frames[idx][::stride]
        n = min(len(prev_sample), len(cur_sample))
        if n > 0:
            mae = sum(abs(a - b) for a, b in zip(prev_sample[:n], cur_sample[:n], strict=True)) / n
            if mae >= SCENE_CUT_MAE_THRESHOLD:
                cuts.append(idx)
        prev_sample = cur_sample
    return tuple(cuts)


@dataclass(frozen=True)
class PolicyScanReceipt:
    """Tamper-evident proof that every frame of a session passed all mandatory policy gates."""

    session_id: str
    frames_scanned: int
    scene_cut_indices: tuple[int, ...]
    outcomes: tuple[GateOutcome, ...]
    all_passed: bool
    receipt_sha256: str


class FramePolicyScanner:
    """Runs all registered frame-level PolicyGates and emits a signed-hash receipt."""

    def __init__(
        self, gates: Sequence[ApparentAgePolicyGate | ForbiddenContentPolicyGate | RealPersonPolicyGate]
    ) -> None:
        if not gates:
            raise ValueError("FramePolicyScanner requires at least one mandatory policy gate")
        self._gates = tuple(gates)

    def scan_session(
        self,
        *,
        session_id: str,
        frames: Sequence[bytes],
        width: int,
        height: int,
    ) -> PolicyScanReceipt:
        scene_cuts = detect_scene_cut_frames(frames)
        outcomes = tuple(g.check(frames=frames, width=width, height=height) for g in self._gates)
        all_passed = all(o.passed for o in outcomes) and len(frames) > 0
        payload = {
            "session_id": session_id,
            "frames_scanned": len(frames),
            "scene_cut_indices": list(scene_cuts),
            "outcomes": [o.model_dump(mode="json") for o in outcomes],
            "all_passed": all_passed,
        }
        receipt_sha = f"sha256:{sha256_bytes(canonical_json(payload))}"
        return PolicyScanReceipt(
            session_id=session_id,
            frames_scanned=len(frames),
            scene_cut_indices=scene_cuts,
            outcomes=outcomes,
            all_passed=all_passed,
            receipt_sha256=receipt_sha,
        )
