"""Central configuration for TurnSense DSP, VAD, ML Fusion, and Server."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
BENCHMARKS_DIR = ARTIFACTS_DIR / "benchmarks"
SCENARIOS_AUDIO_DIR = ARTIFACTS_DIR / "scenarios_audio"
DATA_DIR = ARTIFACTS_DIR / "data"
DB_PATH = DATA_DIR / "turnsense_telemetry.db"


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    frame_duration_ms: int = 30  # 480 samples per frame at 16 kHz
    hop_duration_ms: int = 15    # 240 samples hop for overlapping analysis
    pre_emphasis: float = 0.97

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_duration_ms / 1000)

    @property
    def hop_samples(self) -> int:
        return int(self.sample_rate * self.hop_duration_ms / 1000)


@dataclass(frozen=True)
class VADConfig:
    # Adaptive noise floor tracking
    initial_noise_rms: float = 0.008
    noise_alpha: float = 0.03
    speech_snr_threshold_db: float = 6.5
    min_rms_threshold: float = 0.012
    max_zcr_speech: float = 0.42
    spectral_flux_threshold: float = 0.018
    # State machine hangover (in 30ms frames)
    speech_onset_frames: int = 2      # 60 ms to confirm speech start
    speech_hangover_frames: int = 6   # 180 ms hangover before declaring pause


@dataclass(frozen=True)
class TurnDecisionConfig:
    # Decision thresholds for calibrated P(turn_complete)
    trigger_threshold: float = 0.68
    hold_threshold: float = 0.42
    min_silence_for_trigger_ms: float = 240.0
    max_wait_force_trigger_ms: float = 2400.0
    # Hysteresis: require consecutive frames above threshold to fire
    consecutive_trigger_frames: int = 2
    # Fixed-silence comparison baselines (ms)
    fixed_baselines_ms: tuple[int, ...] = (500, 800, 1200)


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8095
    log_level: str = "info"


AUDIO_CFG = AudioConfig()
VAD_CFG = VADConfig()
TURN_CFG = TurnDecisionConfig()
SERVER_CFG = ServerConfig()


def ensure_artifact_dirs() -> None:
    for d in (ARTIFACTS_DIR, MODELS_DIR, BENCHMARKS_DIR, SCENARIOS_AUDIO_DIR, DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)
