"""Whisper-tiny speech encoder backbone + TurnSense V3 Gated Fusion Network.

Architecture (inspired by Pipecat Smart Turn v3, extended with streaming DSP fusion):
- Audio Backbone: Frozen `openai/whisper-tiny` encoder on the final 8 seconds of 16 kHz speech.
  Extracts both mean-pooled AND final-window (last 1.5s) 384-dim representations -> 768-dim
  speech embedding capturing terminal intonation, phonetic closure, and semantic completeness
  directly from raw human audio (even with ZERO ASR transcript!).
- Streaming DSP Branch: 18-dim prosodic features from StreamingVAD + StreamingAcousticExtractor.
- TurnSenseV3FusionNet:
  - SpeechEncoder: 768 -> 192 -> 64 (LayerNorm + GELU + Dropout)
  - DSPEncoder:    18  -> 48  -> 32 (LayerNorm + GELU + Dropout)
  - CrossModalGate: softmax([w_whisper, w_dsp]) conditioned on [h_w, h_d]
  - Classifier: [w_whisper * h_w, w_dsp * h_d, h_w_skip] -> turn-completion logit
"""

from __future__ import annotations

import sys
import numpy as np
import torch
import torch.nn as nn

# Whisper is pure audio; bypass mismatched torchvision binary cleanly
sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]
import transformers.utils.import_utils as _tf_iu

_tf_iu._torchvision_available = False
_tf_iu.is_torchvision_available = lambda: False
from transformers import WhisperFeatureExtractor, WhisperModel

WHISPER_MODEL_ID = "openai/whisper-tiny"
MAX_AUDIO_SECONDS = 8.0
SAMPLE_RATE = 16000


class WhisperSpeechBackbone:
    """Extracts 768-dim (mean + terminal-1.5s) embeddings from raw 16 kHz audio via Whisper-tiny."""

    def __init__(self, model_id: str = WHISPER_MODEL_ID, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_id)
        full_model = WhisperModel.from_pretrained(model_id)
        self.encoder = full_model.encoder.to(self.device).eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

    def _prepare_clip(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != SAMPLE_RATE and wav.size > 1:
            target = int(round(wav.size * SAMPLE_RATE / sr))
            wav = np.interp(
                np.linspace(0.0, 1.0, max(target, 1), dtype=np.float32),
                np.linspace(0.0, 1.0, wav.size, dtype=np.float32),
                wav,
            ).astype(np.float32)
        # Keep the last 8 seconds (where turn-ending prosody & semantics live)
        max_samples = int(MAX_AUDIO_SECONDS * SAMPLE_RATE)
        if wav.size > max_samples:
            wav = wav[-max_samples:]
        return wav

    @torch.no_grad()
    def extract_batch(self, audios: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        """Return (N, 768) float32 embeddings: [utterance_mean_384, terminal_1.5s_384]."""
        all_embs: list[np.ndarray] = []
        for start in range(0, len(audios), batch_size):
            batch_raw = [self._prepare_clip(a) for a in audios[start : start + batch_size]]
            lengths_sec = [min(len(a) / SAMPLE_RATE, MAX_AUDIO_SECONDS) for a in batch_raw]
            inputs = self.feature_extractor(
                batch_raw,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
            )
            feats = inputs.input_features.to(self.device)  # (B, 80, 3000)
            hidden = self.encoder(feats).last_hidden_state  # (B, 1500, 384) -> 50 frames/sec

            batch_vecs = []
            for idx, sec in enumerate(lengths_sec):
                # 50 encoder frames per second of audio
                n_frames = max(4, min(1500, int(round(sec * 50.0))))
                valid = hidden[idx, :n_frames, :]  # (T, 384)
                mean_vec = valid.mean(dim=0)
                tail_frames = max(4, min(n_frames, 75))  # final ~1.5 seconds
                tail_vec = valid[-tail_frames:, :].mean(dim=0)
                combined = torch.cat([mean_vec, tail_vec], dim=-1)  # (768,)
                batch_vecs.append(combined.cpu().numpy())

            all_embs.append(np.stack(batch_vecs, axis=0).astype(np.float32))
        return np.concatenate(all_embs, axis=0)

    def extract_one(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        return self.extract_batch([self._prepare_clip(audio, sr=sr)], batch_size=1)[0]


class TurnSenseV3FusionNet(nn.Module):
    """Gated Cross-Modal Fusion Network combining Whisper-tiny 768-dim speech + 18-dim DSP prosody."""

    def __init__(
        self,
        whisper_dim: int = 768,
        dsp_dim: int = 18,
        dropout: float = 0.28,
    ) -> None:
        super().__init__()
        self.whisper_dim = whisper_dim
        self.dsp_dim = dsp_dim

        self.speech_encoder = nn.Sequential(
            nn.Linear(whisper_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        self.dsp_encoder = nn.Sequential(
            nn.Linear(dsp_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(48, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        self.dsp_proj = nn.Linear(32, 64)

        self.gate_net = nn.Sequential(
            nn.Linear(64 + 32, 24),
            nn.GELU(),
            nn.Linear(24, 2),
        )

        self.head = nn.Sequential(
            nn.Linear(64 * 2 + 32, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )

    def forward(
        self,
        x_whisper: torch.Tensor,
        x_dsp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_w = self.speech_encoder(x_whisper)          # (B, 64)
        h_d = self.dsp_encoder(x_dsp)                 # (B, 32)
        h_d64 = self.dsp_proj(h_d)                    # (B, 64)

        gates = torch.softmax(self.gate_net(torch.cat([h_w, h_d], dim=-1)), dim=-1)
        w_speech = gates[:, 0:1]
        w_dsp = gates[:, 1:2]

        fused = torch.cat([w_speech * h_w, w_dsp * h_d64, h_d], dim=-1)
        logit = self.head(fused).squeeze(-1)
        return logit, gates
