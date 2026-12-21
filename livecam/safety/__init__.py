"""LiveCam safety, frame-level content policy, and OCR prompt-injection gates."""

from __future__ import annotations

from livecam.safety.ocr_gate import OcrInjectionGate, TesseractCliOcrBackend
from livecam.safety.policy_gates import (
    ApparentAgePolicyGate,
    ForbiddenContentPolicyGate,
    FramePolicyScanner,
    PolicyScanReceipt,
    RealPersonPolicyGate,
)

__all__ = [
    "ApparentAgePolicyGate",
    "ForbiddenContentPolicyGate",
    "FramePolicyScanner",
    "OcrInjectionGate",
    "PolicyScanReceipt",
    "RealPersonPolicyGate",
    "TesseractCliOcrBackend",
]
