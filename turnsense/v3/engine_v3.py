"""Production inference engine for TurnSense V3 (Whisper-Tiny + 18-dim Streaming DSP)."""

from __future__ import annotations

import time
from turnsense.v3.policy import THRESHOLD, acoustic_state, calibrated
from pathlib import Path
import joblib
import numpy as np
import torch

from turnsense.audio.acoustic_features import StreamingAcousticExtractor
from turnsense.audio.vad import StreamingVAD
from turnsense.config import AUDIO_CFG, MODELS_DIR
from turnsense.v3.whisper_backbone import (
    SAMPLE_RATE,
    TurnSenseV3FusionNet,
    WhisperSpeechBackbone,
)


class TurnSenseV3Engine:
    """Loads Whisper-tiny encoder + calibrated V3 Gated Fusion Net + GBDT."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        net_path = models_dir / "turnsense_v3_net.pt"
        bundle_path = models_dir / "turnsense_v3_bundle.joblib"
        if not net_path.exists() or not bundle_path.exists():
            raise FileNotFoundError("TurnSense V3 artifacts not found. Run `py -m turnsense.v3.train_and_eval_v3`.")

        bundle = joblib.load(bundle_path)
        self.w_scaler = bundle["w_scaler"]
        self.d_scaler = bundle["d_scaler"]
        self.v3_gbdt = bundle["v3_gbdt"]
        self.calibrator = bundle["calibrator"]

        ckpt = torch.load(net_path, map_location="cpu", weights_only=True)
        self.net = TurnSenseV3FusionNet(whisper_dim=ckpt["whisper_dim"], dsp_dim=ckpt["dsp_dim"], dropout=0.0)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()

        self.backbone = WhisperSpeechBackbone()

    def predict_audio(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
        t0 = time.perf_counter()
        if sample_rate <= 0 or not np.size(audio) or not np.isfinite(audio).all():
            raise ValueError("Invalid input samples")
        wav = self.backbone._prepare_clip(audio, sr=sample_rate)
        emb = self.backbone.extract_one(wav, sr=SAMPLE_RATE)

        last_ac, last_vr = acoustic_state(wav)

        ew_s = self.w_scaler.transform(emb.reshape(1, -1)).astype(np.float32)
        ed_s = self.d_scaler.transform(last_ac.values.reshape(1, -1)).astype(np.float32)

        with torch.no_grad():
            logit, gates = self.net(torch.from_numpy(ew_s), torch.from_numpy(ed_s))
            p_net = float(torch.sigmoid(logit).item())
            w_whisper = float(gates[0, 0].item())
            w_dsp = float(gates[0, 1].item())

        p_gbdt = float(self.v3_gbdt.predict_proba(np.hstack([ew_s, ed_s]))[0, 1])
        p_cal = float(calibrated(self.calibrator, p_net, p_gbdt)[0])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        decision = "TRIGGER_AI_RESPONSE" if p_cal >= THRESHOLD else "HOLD_THINKING"

        return {
            "engine": "TurnSense V3 (Whisper-Tiny + 18-dim DSP)",
            "device": str(self.backbone.device),
            "p_complete": round(p_cal, 4),
            "p_continue": round(1.0 - p_cal, 4),
            "p_neural": round(p_net, 4),
            "p_gbdt": round(p_gbdt, 4),
            "whisper_gate": round(w_whisper, 4),
            "dsp_gate": round(w_dsp, 4),
            "threshold": THRESHOLD,
            "models_agree": (p_net >= THRESHOLD) == (p_gbdt >= THRESHOLD),
            "decision": decision,
            "ai_should_respond": decision == "TRIGGER_AI_RESPONSE",
            "trailing_silence_ms": round(last_vr.silence_duration_ms, 1),
            "speech_duration_ms": round(last_vr.speech_duration_ms, 1),
            "inference_ms": round(elapsed_ms, 2),
        }
