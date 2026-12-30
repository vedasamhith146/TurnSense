"""Real-time 18-dimensional prosodic & acoustic feature extractor.

Designed for sub-2ms CPU execution per 30ms streaming frame. Captures the key
prosodic markers of turn completion vs. cognitive hesitation:
- Pitch (F0) terminal contour: falling pitch signals declarative completion,
  rising pitch signals questions or continuation, mid-flat pitch signals hesitation.
- Energy decay slope: trailing energy drop indicates breath release / turn yield.
- Spectral flatness & pre-pause lengthening: drawn-out vowels ("ummm", "tohhh")
  exhibit low spectral flatness and extended voiced nuclei right before a pause.
- Syllable rate & pause-to-speech ratio: temporal pacing cues.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from turnsense.audio.vad import VADFrameResult
from turnsense.config import AUDIO_CFG, AudioConfig

ACOUSTIC_FEATURE_NAMES: tuple[str, ...] = (
    "silence_duration_ms",
    "speech_duration_ms",
    "pause_to_speech_ratio",
    "mean_rms_db",
    "rms_energy_slope",
    "final_300ms_energy_ratio",
    "mean_f0_hz",
    "f0_std_hz",
    "f0_terminal_slope",
    "f0_terminal_zscore",
    "voiced_frame_ratio",
    "spectral_centroid_hz",
    "spectral_flatness",
    "final_spectral_flatness",
    "zcr_mean",
    "zcr_terminal",
    "speaking_rate_sps",
    "pre_pause_lengthening_ratio",
)


@dataclass
class AcousticFeatureVector:
    values: np.ndarray  # shape (18,), float32
    as_dict: dict[str, float]


def estimate_pitch_autocorr(
    frame: np.ndarray,
    sample_rate: int = 16000,
    fmin: float = 75.0,
    fmax: float = 380.0,
) -> tuple[float, float]:
    """Fast autocorrelation-based F0 estimator with parabolic peak interpolation.

    Returns (f0_hz, periodicity_strength). If unvoiced, returns (0.0, strength).
    """
    x = frame - np.mean(frame)
    energy = float(np.dot(x, x))
    if energy < 1e-6:
        return 0.0, 0.0

    # FFT-accelerated autocorrelation
    n = x.size
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n]
    acf /= acf[0] + 1e-12

    min_lag = max(1, int(sample_rate / fmax))
    max_lag = min(n - 2, int(sample_rate / fmin))
    if max_lag <= min_lag:
        return 0.0, 0.0

    region = acf[min_lag : max_lag + 1]
    peak_idx = int(np.argmax(region))
    strength = float(region[peak_idx])
    if strength < 0.32:
        return 0.0, strength

    lag = min_lag + peak_idx
    # Parabolic interpolation around peak for sub-sample precision
    if 0 < lag < n - 1:
        y0, y1, y2 = acf[lag - 1], acf[lag], acf[lag + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            delta = 0.5 * (y0 - y2) / denom
            lag = lag + float(np.clip(delta, -0.5, 0.5))

    return float(sample_rate / max(lag, 1.0)), strength


class StreamingAcousticExtractor:
    """Maintains sliding frame-level prosody history for the active utterance."""

    def __init__(self, audio_cfg: AudioConfig = AUDIO_CFG, max_history_frames: int = 200) -> None:
        self.audio_cfg = audio_cfg
        self.max_history_frames = max_history_frames
        self._fft_size = 512
        self._freqs = np.fft.rfftfreq(self._fft_size, d=1.0 / audio_cfg.sample_rate)
        self.reset()

    def reset(self) -> None:
        self._rms_db_hist: deque[float] = deque(maxlen=self.max_history_frames)
        self._f0_hist: deque[float] = deque(maxlen=self.max_history_frames)
        self._centroid_hist: deque[float] = deque(maxlen=self.max_history_frames)
        self._flatness_hist: deque[float] = deque(maxlen=self.max_history_frames)
        self._zcr_hist: deque[float] = deque(maxlen=self.max_history_frames)
        self._voiced_hist: deque[int] = deque(maxlen=self.max_history_frames)
        self._speech_flag_hist: deque[int] = deque(maxlen=self.max_history_frames)

    def update(self, frame: np.ndarray, vad_res: VADFrameResult) -> AcousticFeatureVector:
        """Ingest one 30 ms frame + its VAD output and return current 18-dim features."""
        x = np.asarray(frame, dtype=np.float32)

        if vad_res.is_speech:
            rms_db = float(20.0 * np.log10(max(vad_res.rms, 1e-6)))
            f0_hz, _ = estimate_pitch_autocorr(x, sample_rate=self.audio_cfg.sample_rate)

            windowed = x * np.hanning(x.size).astype(np.float32)
            mag = np.abs(np.fft.rfft(windowed, n=self._fft_size)) + 1e-10
            mag_sum = float(np.sum(mag))
            centroid = float(np.sum(self._freqs * mag) / mag_sum)
            geo_mean = float(np.exp(np.mean(np.log(mag))))
            arith_mean = float(np.mean(mag))
            flatness = float(np.clip(geo_mean / (arith_mean + 1e-10), 0.0, 1.0))

            self._rms_db_hist.append(rms_db)
            self._f0_hist.append(f0_hz)
            self._centroid_hist.append(centroid)
            self._flatness_hist.append(flatness)
            self._zcr_hist.append(vad_res.zcr)
            self._voiced_hist.append(1 if f0_hz > 0.0 else 0)

        self._speech_flag_hist.append(1 if vad_res.is_speech else 0)
        return self.extract(vad_res)

    def extract(self, vad_res: VADFrameResult) -> AcousticFeatureVector:
        """Compute the 18-dimensional prosodic vector from accumulated utterance stats."""
        silence_ms = float(vad_res.silence_duration_ms)
        speech_ms = float(vad_res.speech_duration_ms)
        pause_ratio = float(silence_ms / max(speech_ms, 100.0))

        if len(self._rms_db_hist) == 0:
            zeros = np.zeros(len(ACOUSTIC_FEATURE_NAMES), dtype=np.float32)
            zeros[0] = silence_ms
            zeros[1] = speech_ms
            zeros[2] = pause_ratio
            return AcousticFeatureVector(
                values=zeros,
                as_dict={k: float(v) for k, v in zip(ACOUSTIC_FEATURE_NAMES, zeros)},
            )

        rms_arr = np.asarray(self._rms_db_hist, dtype=np.float32)
        mean_rms_db = float(np.mean(rms_arr))

        # Slope of RMS over last ~12 speech frames (~360 ms)
        tail_rms = rms_arr[-12:]
        if tail_rms.size >= 3:
            t_idx = np.arange(tail_rms.size, dtype=np.float32)
            rms_slope = float(np.polyfit(t_idx, tail_rms, 1)[0])
        else:
            rms_slope = 0.0

        # Final 300ms (10 frames) energy ratio vs utterance mean (in linear amplitude domain)
        tail_lin = np.power(10.0, rms_arr[-10:] / 20.0)
        all_lin = np.power(10.0, rms_arr / 20.0)
        final_energy_ratio = float(np.mean(tail_lin) / (np.mean(all_lin) + 1e-6))

        # Pitch statistics over voiced frames
        f0_arr = np.asarray(self._f0_hist, dtype=np.float32)
        voiced_f0 = f0_arr[f0_arr > 0.0]
        if voiced_f0.size >= 2:
            mean_f0 = float(np.mean(voiced_f0))
            f0_std = float(np.std(voiced_f0))
            tail_f0 = voiced_f0[-10:]
            if tail_f0.size >= 3:
                t_f0 = np.arange(tail_f0.size, dtype=np.float32)
                f0_terminal_slope = float(np.polyfit(t_f0, tail_f0, 1)[0])
            else:
                f0_terminal_slope = 0.0
            f0_terminal_z = float((float(np.mean(tail_f0[-3:])) - mean_f0) / max(f0_std, 8.0))
        elif voiced_f0.size == 1:
            mean_f0 = float(voiced_f0[0])
            f0_std = 0.0
            f0_terminal_slope = 0.0
            f0_terminal_z = 0.0
        else:
            mean_f0 = 0.0
            f0_std = 0.0
            f0_terminal_slope = 0.0
            f0_terminal_z = 0.0

        voiced_ratio = float(np.mean(self._voiced_hist))
        centroid_mean = float(np.mean(self._centroid_hist))
        flatness_arr = np.asarray(self._flatness_hist, dtype=np.float32)
        flatness_mean = float(np.mean(flatness_arr))
        final_flatness = float(np.mean(flatness_arr[-8:]))

        zcr_arr = np.asarray(self._zcr_hist, dtype=np.float32)
        zcr_mean = float(np.mean(zcr_arr))
        zcr_terminal = float(np.mean(zcr_arr[-8:]))

        # Syllable rate estimate via local maxima in smoothed RMS envelope
        if rms_arr.size >= 5:
            kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
            smooth = np.convolve(rms_arr, kernel, mode="same")
            peaks = (smooth[1:-1] > smooth[:-2]) & (smooth[1:-1] >= smooth[2:]) & (smooth[1:-1] > mean_rms_db - 4.0)
            n_syllables = max(1, int(np.sum(peaks)))
        else:
            n_syllables = 1
        speech_sec = max(speech_ms / 1000.0, 0.15)
        speaking_rate_sps = float(np.clip(n_syllables / speech_sec, 0.5, 10.0))

        # Pre-pause lengthening: length of final contiguous voiced run vs average voiced run
        voiced_runs: list[int] = []
        run = 0
        for v in self._voiced_hist:
            if v:
                run += 1
            elif run > 0:
                voiced_runs.append(run)
                run = 0
        if run > 0:
            voiced_runs.append(run)
        if len(voiced_runs) >= 2:
            pre_pause_lengthening = float(voiced_runs[-1] / (np.mean(voiced_runs[:-1]) + 1e-5))
        elif len(voiced_runs) == 1:
            pre_pause_lengthening = 1.0
        else:
            pre_pause_lengthening = 1.0

        vals = np.array(
            [
                silence_ms,
                speech_ms,
                pause_ratio,
                mean_rms_db,
                rms_slope,
                final_energy_ratio,
                mean_f0,
                f0_std,
                f0_terminal_slope,
                f0_terminal_z,
                voiced_ratio,
                centroid_mean,
                flatness_mean,
                final_flatness,
                zcr_mean,
                zcr_terminal,
                speaking_rate_sps,
                pre_pause_lengthening,
            ],
            dtype=np.float32,
        )
        return AcousticFeatureVector(
            values=vals,
            as_dict={k: round(float(v), 4) for k, v in zip(ACOUSTIC_FEATURE_NAMES, vals)},
        )
