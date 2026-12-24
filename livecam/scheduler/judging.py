"""Judge adapter: the v3 cascade (agent J, `livecam.judges.v3`) behind the orchestrator's `JudgeClient`.

- spec from the tape (`ClipSpecV3.from_tape`, full body required),
- king/challenger disagreement escalation: the king's verdict on the same tape is passed as `king_verdict`,
- escalation-anomaly tracking per artifact from each window's tier-1/tier-2 visual verdicts; an artifact whose
  tier-1 behaviour looks gamed is judged with `force_tier2`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from livecam.judges.cascade import EscalationAnomalyTracker
from livecam.judges.v3 import ClipSpecV3, JudgeV3Cascade, JudgeVerdict
from livecam.tapes.demo_builder import LoadedTape


class JudgeV3Adapter:
    def __init__(
        self,
        cascade: JudgeV3Cascade,
        *,
        tracker: EscalationAnomalyTracker | None = None,
        king_artifact: str = "",
        require_full_body: bool = True,
    ) -> None:
        self.cascade = cascade
        self.tracker = tracker or EscalationAnomalyTracker()
        self.king_artifact = king_artifact
        self.require_full_body = require_full_body
        self.spent_usd = 0.0

    def judge_session(
        self,
        *,
        clip: Path,
        tape: LoadedTape,
        window_seed: str,
        clip_id: str,
        artifact_id: str = "",
        king_verdict: Any = None,
        av_lag_s: float = 0.0,
    ) -> JudgeVerdict:
        spec = ClipSpecV3.from_tape(
            tape.meta,
            tape.persona,
            require_full_body=self.require_full_body,
            lag_offset_s=av_lag_s,
        )
        force = False
        if artifact_id and self.king_artifact and artifact_id != self.king_artifact:
            force, _reason = self.tracker.should_force_tier2(artifact_id, self.king_artifact)
        verdict = self.cascade.judge_clip(
            clip=clip,
            spec=spec,
            window_seed=window_seed,
            clip_id=clip_id,
            king_verdict=king_verdict if isinstance(king_verdict, JudgeVerdict) else None,
            force_tier2=force,
        )
        self.spent_usd += float(verdict.cost_usd or 0.0)
        if artifact_id:
            for w in verdict.windows:
                self.tracker.record(
                    artifact_id,
                    t1_ok=w.tier1_ok,
                    t1_accept=bool(w.tier1_visual_accept),
                    t2_accept=w.tier2_visual_accept,
                )
        return verdict
