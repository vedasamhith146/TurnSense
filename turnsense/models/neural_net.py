"""PyTorch Gated Cross-Modal Fusion Network for real-time turn-taking detection.

Architecture:
- AcousticEncoder:   18-dim prosodic/VAD features  -> 32-dim latent h_a
- LinguisticEncoder: 46-dim Hinglish/English + SVD -> 32-dim latent h_l
- TemporalEncoder:   4-dim timing/pacing context   -> 16-dim latent h_t
- CrossModalGate:    computes softmax([w_a, w_l]) dynamically per frame from [h_a, h_l, h_t]
                     so the model trusts prosody when ASR is empty/noisy and trusts
                     Hinglish/English syntax when background noise degrades acoustics.
- FusionHead:        [w_a * h_a, w_l * h_l, h_a * h_l (Hadamard interaction), h_t] -> logit
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GatedTurnFusionNet(nn.Module):
    def __init__(
        self,
        acoustic_dim: int = 18,
        linguistic_dim: int = 46,
        temporal_dim: int = 4,
        hidden_dim: int = 32,
        dropout: float = 0.18,
    ) -> None:
        super().__init__()
        self.acoustic_dim = acoustic_dim
        self.linguistic_dim = linguistic_dim
        self.temporal_dim = temporal_dim

        self.acoustic_encoder = nn.Sequential(
            nn.Linear(acoustic_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.linguistic_encoder = nn.Sequential(
            nn.Linear(linguistic_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.temporal_encoder = nn.Sequential(
            nn.Linear(temporal_dim, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )

        # Dynamic modality gate conditioned on all three representations
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 16, 24),
            nn.GELU(),
            nn.Linear(24, 2),
        )

        # Fused classifier with gated streams + multiplicative cross-modal interaction
        fused_in = hidden_dim * 3 + 16
        self.fusion_head = nn.Sequential(
            nn.Linear(fused_in, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(
        self,
        x_acoustic: torch.Tensor,
        x_linguistic: torch.Tensor,
        x_temporal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_a = self.acoustic_encoder(x_acoustic)
        h_l = self.linguistic_encoder(x_linguistic)
        h_t = self.temporal_encoder(x_temporal)

        gate_logits = self.gate_net(torch.cat([h_a, h_l, h_t], dim=-1))
        gates = torch.softmax(gate_logits, dim=-1)  # (B, 2): [w_acoustic, w_linguistic]

        w_a = gates[:, 0:1]
        w_l = gates[:, 1:2]

        gated_a = w_a * h_a
        gated_l = w_l * h_l
        interaction = h_a * h_l

        fused = torch.cat([gated_a, gated_l, interaction, h_t], dim=-1)
        logit = self.fusion_head(fused).squeeze(-1)
        return logit, gates
