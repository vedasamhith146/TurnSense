"""Prosody-controlled 16 kHz speech-like audio synthesizer for reproducible tests & demos.

Synthesizes formant-shaped voiced/unvoiced segments with exact control over:
- Fundamental frequency (F0) contour: falling (declarative complete),
  rising (interrogative complete), flat/sustained (hesitation / mid-clause pause)
- Terminal energy decay vs sustained energy
- Vowel lengthening before pause
- Exact trailing silence duration and ambient background noise
"""

from __future__ import annotations

from pathlib import Path
import wave
import numpy as np

from turnsense.config import AUDIO_CFG


def synthesize_utterance_audio(
    speech_duration_ms: float = 1400.0,
    silence_duration_ms: float = 1200.0,
    contour: str = "falling",  # "falling" | "rising" | "flat_hesitation"
    base_f0_hz: float = 155.0,
    speaking_rate_sps: float = 4.2,
    terminal_lengthening: bool = False,
    noise_level: float = 0.004,
    sample_rate: int = AUDIO_CFG.sample_rate,
    seed: int = 42,
) -> np.ndarray:
    """Return float32 mono waveform in [-1, 1] with realistic prosodic cues."""
    rng = np.random.default_rng(seed)
    n_speech = max(1, int(sample_rate * speech_duration_ms / 1000.0))
    n_silence = max(0, int(sample_rate * silence_duration_ms / 1000.0))
    t = np.arange(n_speech, dtype=np.float64) / sample_rate
    u = t / max(t[-1], 1e-6)  # normalized time [0, 1]

    # Build F0 contour
    if contour == "falling":
        # Natural declarative declination, stronger drop in final 25%
        f0 = base_f0_hz * (1.08 - 0.14 * u - 0.16 * np.maximum(0.0, (u - 0.72) / 0.28))
    elif contour == "rising":
        # Question contour: sharp rise in final 25%
        f0 = base_f0_hz * (0.98 + 0.04 * u + 0.26 * np.maximum(0.0, (u - 0.72) / 0.28))
    else:
        # Flat/slightly rising mid-thought hesitation contour
        f0 = base_f0_hz * (1.00 + 0.03 * np.sin(2 * np.pi * 1.5 * u) + 0.03 * np.maximum(0.0, (u - 0.75) / 0.25))

    # Instantaneous phase from F0
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate

    # Harmonic glottal pulse approximation shaped into speech formants (F1~550Hz, F2~1450Hz, F3~2500Hz)
    signal = np.zeros(n_speech, dtype=np.float64)
    for k in range(1, 18):
        freq_k = k * base_f0_hz
        # Formant envelope
        g1 = np.exp(-0.5 * ((freq_k - 550.0) / 180.0) ** 2)
        g2 = 0.75 * np.exp(-0.5 * ((freq_k - 1450.0) / 280.0) ** 2)
        g3 = 0.40 * np.exp(-0.5 * ((freq_k - 2550.0) / 360.0) ** 2)
        amp = (g1 + g2 + g3 + 0.08) / (k ** 0.75)
        signal += amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))

    # Syllable amplitude modulation
    syl_mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * speaking_rate_sps * t - np.pi / 2)
    syl_mod = np.clip(syl_mod, 0.12, 1.0)

    if terminal_lengthening:
        # Sustained vowel in final 28% (e.g., "Delhi seeee...", "ummmm...")
        tail_mask = u > 0.72
        syl_mod[tail_mask] = 0.86 + 0.06 * np.sin(2.0 * np.pi * 1.2 * t[tail_mask])
    elif contour == "falling":
        # Terminal energy decay in final 22%
        decay = 1.0 - 0.58 * np.maximum(0.0, (u - 0.75) / 0.25)
        syl_mod *= decay

    # Soft onset / offset taper
    fade = min(int(0.025 * sample_rate), n_speech // 4)
    if fade > 1:
        syl_mod[:fade] *= np.linspace(0.0, 1.0, fade)
        syl_mod[-fade:] *= np.linspace(1.0, 0.0, fade)

    speech = signal * syl_mod
    peak = np.max(np.abs(speech)) + 1e-9
    speech = 0.32 * (speech / peak)

    silence = np.zeros(n_silence, dtype=np.float64)
    full = np.concatenate([speech, silence])
    full += rng.normal(0.0, noise_level, size=full.size)
    return np.clip(full, -0.99, 0.99).astype(np.float32)


def save_wav_pcm16(path: Path, audio: np.ndarray, sample_rate: int = AUDIO_CFG.sample_rate) -> None:
    """Write float32 [-1, 1] mono audio to 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
