"""Integration tests for TurnSense V1/V2 inference, barge-in reset, and benchmark quality."""

from __future__ import annotations

import json
import numpy as np

from turnsense.audio.synthesizer import synthesize_utterance_audio
from turnsense.config import AUDIO_CFG, BENCHMARKS_DIR
from turnsense.models.fusion_engine import StreamingTurnSession, TurnSenseEngine


def test_turnsense_v2_holds_on_hinglish_hesitation_and_triggers_on_completion():
    engine = TurnSenseEngine()

    # Case 1: Hinglish mid-clause hesitation with 1400ms pause (fixed 500/800/1200ms ALL fail!)
    s1 = StreamingTurnSession(engine)
    wav_hold = synthesize_utterance_audio(
        speech_duration_ms=1100.0,
        silence_duration_ms=1400.0,
        contour="flat_hesitation",
        terminal_lengthening=True,
        seed=5,
    )
    frame_len = AUDIO_CFG.frame_samples
    last1 = None
    for i in range(len(wav_hold) // frame_len):
        last1 = s1.process_audio_frame(wav_hold[i * frame_len : (i + 1) * frame_len], transcript="Mujhe Delhi se...")

    assert last1 is not None
    assert last1["turn"]["ai_should_respond"] is False
    assert last1["turn"]["p_continue"] > 0.55

    # Case 2: Complete Hinglish SOV statement with 700ms pause
    s2 = StreamingTurnSession(engine)
    wav_done = synthesize_utterance_audio(
        speech_duration_ms=1700.0,
        silence_duration_ms=800.0,
        contour="falling",
        terminal_lengthening=False,
        seed=6,
    )
    last2 = None
    for i in range(len(wav_done) // frame_len):
        last2 = s2.process_audio_frame(
            wav_done[i * frame_len : (i + 1) * frame_len],
            transcript="Mujhe Delhi se Mumbai ki kal subah ki flight book karni hai.",
        )

    assert last2 is not None
    assert last2["turn"]["ai_should_respond"] is True
    assert last2["turn"]["p_complete"] >= 0.68


def test_benchmark_report_exists_and_v2_beats_fixed_silence():
    report_path = BENCHMARKS_DIR / "benchmark_report.json"
    assert report_path.exists()
    data = json.loads(report_path.read_text(encoding="utf-8"))

    by_name = {m["model"]: m for m in data["models"]}
    v2 = by_name["TurnSense V2 (Calibrated Ensemble)"]
    f800 = by_name["Fixed Silence (800ms)"]
    f1200 = by_name["Fixed Silence (1200ms)"]

    assert v2["f1_pct"] > f800["f1_pct"] + 20.0
    assert v2["premature_interruption_rate_pct"] < f800["premature_interruption_rate_pct"] - 25.0
    assert v2["mean_response_latency_ms"] < f1200["mean_response_latency_ms"] - 600.0
    assert v2["ece"] < 0.05
