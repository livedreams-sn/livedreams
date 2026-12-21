"""VLM judges.

Production: `livecam.judges.v3` (rubric v3, Qwen4-35B-A3B -> Gemini 3.5 Flash Lite cascade on Venice, <= 40-s
windows, judge failures never count as miner failures). Legacy (rubric v2, Nemotron -> Gemini 3.8 Flash):
`JudgeCascade` / `VeniceJudgeBackend`, kept until the orchestrator is ported to v3.
"""

from livecam.judges.cascade import CascadeOutcome, JudgeCascade, should_audit_window
from livecam.judges.rubric import (
    RUBRIC_V2_VARIANTS,
    ParsedJudgeOutput,
    build_clip_spec,
    parse_judge_json,
    select_rubric_prompt,
)
from livecam.judges.rubric_v3 import SYSTEM_V3, DirectiveScore, ParsedV3, parse_v3
from livecam.judges.v3 import (
    ClipSpecV3,
    JudgeV3Cascade,
    JudgeV3Config,
    JudgeVerdict,
    VeniceChatClient,
    call_cost_usd,
    plan_judge_windows,
)
from livecam.judges.venice import (
    DEFAULT_TIER1_MODEL,
    DEFAULT_TIER2_MODEL,
    VENICE_CHAT_URL,
    JudgeBackend,
    MockJudgeBackend,
    VeniceJudgeBackend,
)

__all__ = [
    "SYSTEM_V3",
    "CascadeOutcome",
    "ClipSpecV3",
    "DEFAULT_TIER1_MODEL",
    "DEFAULT_TIER2_MODEL",
    "DirectiveScore",
    "JudgeBackend",
    "JudgeCascade",
    "JudgeV3Cascade",
    "JudgeV3Config",
    "JudgeVerdict",
    "MockJudgeBackend",
    "ParsedJudgeOutput",
    "ParsedV3",
    "RUBRIC_V2_VARIANTS",
    "VENICE_CHAT_URL",
    "VeniceChatClient",
    "VeniceJudgeBackend",
    "build_clip_spec",
    "call_cost_usd",
    "parse_judge_json",
    "parse_v3",
    "plan_judge_windows",
    "select_rubric_prompt",
    "should_audit_window",
]
