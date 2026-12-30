"""Unit tests for StreamingVAD, 18-dim prosodic acoustic extraction, and WAV synthesizer."""

from __future__ import annotations

import numpy as np

from turnsense.audio.acoustic_features import (
    ACOUSTIC_FEATURE_NAMES,
    StreamingAcousticExtractor,
    estimate_pitch_autocorr,
)
from turnsense.audio.synthesizer import synthesize_utterance_audio
from turnsense.audio.vad import StreamingVAD, VADState
from turnsense.config import AUDIO_CFG


def test_vad_detects_speech_and_trailing_silence():
    vad = StreamingVAD()
    wav = synthesize_utterance_audio(
        speech_duration_ms=900.0,
        silence_duration_ms=900.0,
        contour="falling",
        seed=11,
    )
    frame_len = AUDIO_CFG.frame_samples
    saw_speaking = False
    last_res = None
    for i in range(len(wav) // frame_len):
        res = vad.process_frame(wav[i * frame_len : (i + 1) * frame_len])
        if res.state == VADState.SPEAKING:
            saw_speaking = True
        last_res = res

    assert saw_speaking is True
    assert last_res is not None
    assert last_res.state == VADState.PAUSE
    assert last_res.silence_duration_ms >= 550.0
    assert last_res.speech_duration_ms >= 600.0


def test_pitch_estimator_recovers_sine_f0():
    sr = 16000
    t = np.arange(480, dtype=np.float32) / sr
    frame = 0.4 * np.sin(2.0 * np.pi * 160.0 * t)
    f0, strength = estimate_pitch_autocorr(frame, sample_rate=sr)
    assert 152.0 <= f0 <= 168.0
    # Biased autocorrelation of a 480-sample 160Hz sine at lag=100 has theoretical peak (480-100)/480 = 0.7917
    assert strength > 0.75


def test_acoustic_extractor_distinguishes_falling_vs_rising_contour():
    def extract_contour(contour: str) -> dict[str, float]:
        vad = StreamingVAD()
        ext = StreamingAcousticExtractor()
        wav = synthesize_utterance_audio(
            speech_duration_ms=1300.0,
            silence_duration_ms=450.0,
            contour=contour,
            base_f0_hz=155.0,
            seed=21,
        )
        frame_len = AUDIO_CFG.frame_samples
        last = None
        for i in range(len(wav) // frame_len):
            fr = wav[i * frame_len : (i + 1) * frame_len]
            vr = vad.process_frame(fr)
            last = ext.update(fr, vr)
        assert last is not None
        assert last.values.shape == (len(ACOUSTIC_FEATURE_NAMES),)
        return last.as_dict

    falling = extract_contour("falling")
    rising = extract_contour("rising")
    assert falling["f0_terminal_slope"] < rising["f0_terminal_slope"]
    assert falling["rms_energy_slope"] < 0.0
