"""Conventional endpointing baselines for live & offline comparison.

Includes:
- FixedSilenceBaseline (500ms, 800ms, 1200ms): standard VAD-only silence timers
  used in conventional telephony / voicebot pipelines.
- AdaptiveVADBaseline: scales silence wait threshold by utterance duration.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BaselineDecision:
    name: str
    threshold_ms: float
    triggered: bool
    trigger_latency_ms: float | None


class FixedSilenceBaseline:
    """Triggers turn completion as soon as trailing silence >= threshold_ms."""

    def __init__(self, threshold_ms: float) -> None:
        self.threshold_ms = float(threshold_ms)
        self.name = f"Fixed Silence ({int(threshold_ms)}ms)"

    def predict_complete(self, silence_duration_ms: float) -> bool:
        return silence_duration_ms >= self.threshold_ms

    def predict_proba(self, silence_duration_ms: float) -> float:
        # Smooth sigmoid centered at threshold_ms for ROC/calibration comparison
        import math
        x = (silence_duration_ms - self.threshold_ms) / 140.0
        x = max(-15.0, min(15.0, x))
        return 1.0 / (1.0 + math.exp(-x))


class AdaptiveVADBaseline:
    """Heuristic VAD baseline: waits longer after very short speech fragments."""

    def __init__(self, base_ms: float = 750.0) -> None:
        self.base_ms = float(base_ms)
        self.name = "Adaptive VAD"

    def effective_threshold_ms(self, speech_duration_ms: float) -> float:
        if speech_duration_ms < 700.0:
            return self.base_ms + 350.0
        if speech_duration_ms > 2800.0:
            return max(480.0, self.base_ms - 180.0)
        return self.base_ms

    def predict_complete(self, silence_duration_ms: float, speech_duration_ms: float) -> bool:
        return silence_duration_ms >= self.effective_threshold_ms(speech_duration_ms)
