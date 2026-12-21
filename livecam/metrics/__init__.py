"""WP6 session gates and open metric extractors."""

from livecam.metrics.extractors import (
    FrameSampleStats,
    analyze_frame_sequence,
    cross_correlation_lag_ms,
    extract_audio_envelope,
)
from livecam.metrics.gates import (
    PolicyGate,
    SessionMetricsReport,
    evaluate_session_gates,
)

__all__ = [
    "FrameSampleStats",
    "PolicyGate",
    "SessionMetricsReport",
    "analyze_frame_sequence",
    "cross_correlation_lag_ms",
    "evaluate_session_gates",
    "extract_audio_envelope",
]
