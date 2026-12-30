"""Streaming multi-feature Voice Activity Detector (VAD) with adaptive noise floor.

Combines four complementary acoustic cues per 30 ms frame:
1. Adaptive SNR (frame RMS vs exponentially smoothed background noise floor)
2. Speech-band energy ratio (300 Hz - 3400 Hz telephony band vs full spectrum)
3. Zero-Crossing Rate (ZCR) gating to reject broadband hiss and impulsive clicks
4. Positive Spectral Flux to detect vocal onset energy changes

A hangover state machine prevents choppy speech segmentation during brief
inter-syllable plosive gaps (< 180 ms) while tracking exact trailing silence
duration in milliseconds for downstream turn-taking models.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import numpy as np

from turnsense.config import AUDIO_CFG, VAD_CFG, AudioConfig, VADConfig


class VADState(str, Enum):
    IDLE = "idle"
    SPEAKING = "speaking"
    PAUSE = "pause"


@dataclass
class VADFrameResult:
    is_speech: bool
    raw_speech: bool
    state: VADState
    speech_prob: float
    rms: float
    noise_floor: float
    snr_db: float
    zcr: float
    spectral_flux: float
    speech_band_ratio: float
    silence_duration_ms: float
    speech_duration_ms: float
    utterance_elapsed_ms: float


class StreamingVAD:
    """Stateful streaming Voice Activity Detector operating on 30 ms PCM frames."""

    def __init__(
        self,
        audio_cfg: AudioConfig = AUDIO_CFG,
        vad_cfg: VADConfig = VAD_CFG,
    ) -> None:
        self.audio_cfg = audio_cfg
        self.vad_cfg = vad_cfg
        self._fft_size = 512
        self._window = np.hanning(audio_cfg.frame_samples).astype(np.float32)
        freqs = np.fft.rfftfreq(self._fft_size, d=1.0 / audio_cfg.sample_rate)
        self._speech_band_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        self.reset()

    def reset(self) -> None:
        self.noise_floor: float = self.vad_cfg.initial_noise_rms
        self.state: VADState = VADState.IDLE
        self._prev_mag: np.ndarray | None = None
        self._onset_counter: int = 0
        self._hangover_counter: int = 0
        self.silence_duration_ms: float = 0.0
        self.speech_duration_ms: float = 0.0
        self.utterance_elapsed_ms: float = 0.0
        self.has_heard_speech: bool = False

    def process_frame(self, frame: np.ndarray) -> VADFrameResult:
        """Process a single float32 audio frame in [-1.0, 1.0]."""
        x = np.asarray(frame, dtype=np.float32)
        if x.size == 0:
            raise ValueError("Empty audio frame passed to StreamingVAD")

        frame_ms = (x.size / self.audio_cfg.sample_rate) * 1000.0

        # 1. RMS energy
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))

        # 2. Zero-crossing rate
        signs = np.signbit(x)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if x.size > 1 else 0.0

        # 3. Spectrum for speech-band ratio & spectral flux
        if x.size == self._window.size:
            windowed = x * self._window
        else:
            windowed = x * np.hanning(x.size).astype(np.float32)
        mag = np.abs(np.fft.rfft(windowed, n=self._fft_size))
        total_energy = float(np.sum(mag * mag) + 1e-12)
        speech_band_energy = float(np.sum(mag[self._speech_band_mask] ** 2))
        speech_band_ratio = speech_band_energy / total_energy

        norm_mag = mag / (np.linalg.norm(mag) + 1e-9)
        if self._prev_mag is None:
            spectral_flux = 0.0
        else:
            diff = norm_mag - self._prev_mag
            spectral_flux = float(np.sqrt(np.mean(np.maximum(diff, 0.0) ** 2)))
        self._prev_mag = norm_mag

        # 4. Dynamic SNR against adaptive noise floor
        snr_db = float(20.0 * np.log10((rms + 1e-9) / (self.noise_floor + 1e-9)))

        # Soft speech probability from multi-feature logistic score
        energy_score = (rms - self.vad_cfg.min_rms_threshold) / max(self.vad_cfg.min_rms_threshold, 1e-5)
        snr_score = (snr_db - self.vad_cfg.speech_snr_threshold_db) / 4.5
        band_score = (speech_band_ratio - 0.42) / 0.20
        zcr_penalty = max(0.0, (zcr - self.vad_cfg.max_zcr_speech) * 8.0)
        flux_bonus = min(1.5, spectral_flux / max(self.vad_cfg.spectral_flux_threshold, 1e-5)) * 0.4

        logit = 0.85 * snr_score + 0.55 * np.tanh(energy_score) + 0.65 * band_score + flux_bonus - zcr_penalty
        speech_prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -12.0, 12.0))))

        raw_speech = bool(
            rms >= self.vad_cfg.min_rms_threshold
            and snr_db >= self.vad_cfg.speech_snr_threshold_db
            and zcr <= self.vad_cfg.max_zcr_speech
            and speech_band_ratio >= 0.35
        )

        # Update adaptive noise floor only during non-speech frames
        if not raw_speech:
            alpha = self.vad_cfg.noise_alpha
            # Guard against noise floor drifting too high or collapsing to zero
            target_noise = min(rms, self.vad_cfg.min_rms_threshold * 1.8)
            self.noise_floor = float(
                np.clip((1.0 - alpha) * self.noise_floor + alpha * target_noise, 0.001, 0.035)
            )

        # Hangover state machine
        if raw_speech:
            self._onset_counter += 1
            self._hangover_counter = self.vad_cfg.speech_hangover_frames
            if self.state == VADState.SPEAKING or self._onset_counter >= self.vad_cfg.speech_onset_frames:
                self.state = VADState.SPEAKING
                self.has_heard_speech = True
                self.silence_duration_ms = 0.0
                self.speech_duration_ms += frame_ms
                self.utterance_elapsed_ms += frame_ms
        else:
            self._onset_counter = 0
            if self.state == VADState.SPEAKING:
                if self._hangover_counter > 0:
                    self._hangover_counter -= 1
                    self.speech_duration_ms += frame_ms
                    self.utterance_elapsed_ms += frame_ms
                else:
                    self.state = VADState.PAUSE
                    self.silence_duration_ms += frame_ms
                    self.utterance_elapsed_ms += frame_ms
            elif self.state == VADState.PAUSE:
                self.silence_duration_ms += frame_ms
                self.utterance_elapsed_ms += frame_ms
            else:
                # IDLE
                self.silence_duration_ms = 0.0

        is_speech = self.state == VADState.SPEAKING
        return VADFrameResult(
            is_speech=is_speech,
            raw_speech=raw_speech,
            state=self.state,
            speech_prob=round(speech_prob, 4),
            rms=round(rms, 6),
            noise_floor=round(self.noise_floor, 6),
            snr_db=round(snr_db, 2),
            zcr=round(zcr, 4),
            spectral_flux=round(spectral_flux, 4),
            speech_band_ratio=round(speech_band_ratio, 4),
            silence_duration_ms=round(self.silence_duration_ms, 1),
            speech_duration_ms=round(self.speech_duration_ms, 1),
            utterance_elapsed_ms=round(self.utterance_elapsed_ms, 1),
        )
