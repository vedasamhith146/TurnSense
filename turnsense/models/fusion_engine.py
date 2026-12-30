"""Production real-time TurnSense inference engine (V1 + Calibrated V2 + State Machine).

Supports:
- Sub-5ms single-frame / turn evaluation on CPU
- Neural modality gate inspection (acoustic_gate vs linguistic_gate)
- Per-turn top feature attributions & Hinglish syntactic cues
- Hysteresis + barge-in aware streaming TurnSession
- Side-by-side live tracking against Fixed Silence 500ms / 800ms / 1200ms baselines
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from pathlib import Path
import joblib
import numpy as np
import torch

from turnsense.audio.acoustic_features import (
    ACOUSTIC_FEATURE_NAMES,
    AcousticFeatureVector,
    StreamingAcousticExtractor,
)
from turnsense.audio.vad import StreamingVAD, VADFrameResult, VADState
from turnsense.config import AUDIO_CFG, MODELS_DIR, TURN_CFG, TurnDecisionConfig
from turnsense.models.baselines import FixedSilenceBaseline
from turnsense.models.neural_net import GatedTurnFusionNet
from turnsense.nlp.hinglish_analyzer import (
    LINGUISTIC_FEATURE_NAMES,
    LinguisticFeatureVector,
    extract_linguistic_features,
)


@dataclass
class TurnPrediction:
    p_complete_v2: float
    p_continue_v2: float
    p_complete_v1: float
    p_complete_neural: float
    p_complete_gbdt: float
    p_complete_acoustic_only: float
    p_complete_linguistic_only: float
    acoustic_gate: float
    linguistic_gate: float
    decision: str  # "SPEAKING" | "HOLD_THINKING" | "UNCERTAIN" | "TRIGGER_AI_RESPONSE"
    inference_ms: float
    linguistic_cues: list[str]
    top_reasons: list[dict[str, str | float]]


class TurnSenseEngine:
    """Thread-safe loaded model ensemble for TurnSense V1 and V2."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        bundle_path = models_dir / "turnsense_bundle.joblib"
        net_path = models_dir / "gated_fusion_net.pt"
        if not bundle_path.exists() or not net_path.exists():
            raise FileNotFoundError(
                f"Trained model artifacts not found in {models_dir}. Run `py -m turnsense.models.trainer` first."
            )

        bundle = joblib.load(bundle_path)
        self.tfidf = bundle["tfidf"]
        self.svd = bundle["svd"]
        self.ac_scaler = bundle["ac_scaler"]
        self.ling_scaler = bundle["ling_scaler"]
        self.temp_scaler = bundle["temp_scaler"]
        self.fused_scaler = bundle["fused_scaler"]
        self.acoustic_only = bundle["acoustic_only"]
        self.linguistic_only = bundle["linguistic_only"]
        self.v1_model = bundle["v1_model"]
        self.v2_gbdt = bundle["v2_gbdt"]
        self.calibrator = bundle["calibrator"]

        ckpt = torch.load(net_path, map_location="cpu", weights_only=True)
        self.net = GatedTurnFusionNet(
            acoustic_dim=ckpt["acoustic_dim"],
            linguistic_dim=ckpt["linguistic_dim"],
            temporal_dim=ckpt["temporal_dim"],
            hidden_dim=ckpt["hidden_dim"],
            dropout=0.0,
        )
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        self._ling_cache: dict[str, tuple[np.ndarray, LinguisticFeatureVector]] = {}

    def _featurize(
        self, acoustic_vec: np.ndarray, transcript: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LinguisticFeatureVector]:
        ac = np.asarray(acoustic_vec, dtype=np.float32).reshape(1, -1)
        key = transcript or ""
        cached = self._ling_cache.get(key)
        if cached is not None:
            ling_full, ling_fv = cached
        else:
            ling_fv = extract_linguistic_features(key)
            svd_vec = self.svd.transform(self.tfidf.transform([key])).astype(np.float32)
            ling_full = np.hstack([ling_fv.values.reshape(1, -1), svd_vec]).astype(np.float32)
            if len(self._ling_cache) > 512:
                self._ling_cache.clear()
            self._ling_cache[key] = (ling_full, ling_fv)
        temp = np.array(
            [[ac[0, 0], ac[0, 1], ac[0, 2], ling_fv.values[0]]],
            dtype=np.float32,
        )
        fused = np.hstack([ac, ling_full]).astype(np.float32)
        return ac, ling_full, temp, fused, ling_fv

    def predict(
        self,
        acoustic_vec: np.ndarray,
        transcript: str,
        is_currently_speaking: bool = False,
        cfg: TurnDecisionConfig = TURN_CFG,
        fast_mode: bool = False,
    ) -> TurnPrediction:
        t0 = time.perf_counter()
        ac, ling_full, temp, fused, ling_fv = self._featurize(acoustic_vec, transcript)

        ac_s = self.ac_scaler.transform(ac).astype(np.float32)
        ling_s = self.ling_scaler.transform(ling_full).astype(np.float32)
        temp_s = self.temp_scaler.transform(temp).astype(np.float32)

        with torch.no_grad():
            logit, gates = self.net(
                torch.from_numpy(ac_s),
                torch.from_numpy(ling_s),
                torch.from_numpy(temp_s),
            )
            p_neural = float(torch.sigmoid(logit).item())
            w_ac = float(gates[0, 0].item())
            w_ling = float(gates[0, 1].item())

        p_gbdt = float(self.v2_gbdt.predict_proba(fused)[0, 1])
        p_raw_ens = float(np.clip(0.55 * p_neural + 0.45 * p_gbdt, 1e-4, 1.0 - 1e-4))
        logit_ens = np.array([[np.log(p_raw_ens / (1.0 - p_raw_ens))]], dtype=np.float64)
        p_v2 = float(np.clip(self.calibrator.predict_proba(logit_ens)[0, 1], 0.01, 0.99))

        if fast_mode:
            p_v1 = p_v2
            p_ac = p_v2
            p_ling = p_v2
        else:
            fused_s = self.fused_scaler.transform(fused).astype(np.float32)
            p_v1 = float(self.v1_model.predict_proba(fused_s)[0, 1])
            p_ac = float(self.acoustic_only.predict_proba(ac)[0, 1])
            p_ling = float(self.linguistic_only.predict_proba(ling_full)[0, 1])

        silence_ms = float(ac[0, 0])

        # Decision policy
        if is_currently_speaking:
            decision = "SPEAKING"
            # While actively speaking, suppress premature completion probability smoothly
            p_v2 = min(p_v2, 0.35)
        elif silence_ms >= cfg.max_wait_force_trigger_ms:
            decision = "TRIGGER_AI_RESPONSE"
            p_v2 = max(p_v2, 0.92)
        elif silence_ms >= cfg.min_silence_for_trigger_ms and p_v2 >= cfg.trigger_threshold:
            decision = "TRIGGER_AI_RESPONSE"
        elif p_v2 <= cfg.hold_threshold or silence_ms < cfg.min_silence_for_trigger_ms:
            decision = "HOLD_THINKING"
        else:
            decision = "UNCERTAIN"

        reasons = self._explain(ac[0], ling_fv, w_ac, w_ling)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return TurnPrediction(
            p_complete_v2=round(p_v2, 4),
            p_continue_v2=round(1.0 - p_v2, 4),
            p_complete_v1=round(p_v1, 4),
            p_complete_neural=round(p_neural, 4),
            p_complete_gbdt=round(p_gbdt, 4),
            p_complete_acoustic_only=round(p_ac, 4),
            p_complete_linguistic_only=round(p_ling, 4),
            acoustic_gate=round(w_ac, 4),
            linguistic_gate=round(w_ling, 4),
            decision=decision,
            inference_ms=round(elapsed_ms, 3),
            linguistic_cues=ling_fv.cues,
            top_reasons=reasons,
        )

    def _explain(
        self,
        ac: np.ndarray,
        ling_fv: LinguisticFeatureVector,
        w_ac: float,
        w_ling: float,
    ) -> list[dict[str, str | float]]:
        reasons: list[dict[str, str | float]] = []
        ld = ling_fv.as_dict

        if ld["ends_with_hinglish_dangling"] > 0.5:
            reasons.append({"signal": "Hinglish dangling postposition/conjunction", "direction": "HOLD", "impact": -0.38})
        if ld["ends_with_english_dangling"] > 0.5:
            reasons.append({"signal": "English dangling preposition/conjunction", "direction": "HOLD", "impact": -0.35})
        if ld["has_hold_phrase"] > 0.5:
            reasons.append({"signal": "Explicit hold/thinking phrase detected", "direction": "HOLD", "impact": -0.42})
        if ld["ends_with_filler"] > 0.5:
            reasons.append({"signal": "Trailing hesitation filler", "direction": "HOLD", "impact": -0.30})
        if ld["ends_with_hindi_terminal_verb"] > 0.5:
            reasons.append({"signal": "Hinglish SOV terminal verb completion", "direction": "COMPLETE", "impact": 0.34})
        if ld["is_short_confirmation"] > 0.5:
            reasons.append({"signal": "Complete short confirmation", "direction": "COMPLETE", "impact": 0.38})
        if ld["has_question_marker"] > 0.5 and ld["ends_with_any_dangling"] < 0.5:
            reasons.append({"signal": "Complete interrogative intent", "direction": "COMPLETE", "impact": 0.24})

        # Prosodic cues
        f0_slope = float(ac[8])
        rms_slope = float(ac[4])
        lengthening = float(ac[17])
        silence_ms = float(ac[0])

        if f0_slope < -1.1:
            reasons.append({"signal": f"Falling terminal pitch ({f0_slope:+.1f} Hz/frame)", "direction": "COMPLETE", "impact": 0.26})
        elif f0_slope > 1.8:
            reasons.append({"signal": f"Rising interrogative pitch ({f0_slope:+.1f} Hz/frame)", "direction": "COMPLETE", "impact": 0.22})
        elif -0.4 <= f0_slope <= 0.8 and silence_ms > 200:
            reasons.append({"signal": f"Flat hesitation pitch contour ({f0_slope:+.1f})", "direction": "HOLD", "impact": -0.18})

        if rms_slope < -0.45:
            reasons.append({"signal": f"Terminal energy decay ({rms_slope:+.2f} dB/frame)", "direction": "COMPLETE", "impact": 0.20})
        if lengthening > 1.35:
            reasons.append({"signal": f"Pre-pause vowel lengthening ({lengthening:.2f}x)", "direction": "HOLD", "impact": -0.22})

        ac_pct = int(round(w_ac * 100))
        ling_pct = 100 - ac_pct
        reasons.append({
            "signal": f"Neural gate: {ac_pct}% Acoustic / {ling_pct}% Linguistic",
            "direction": "INFO",
            "impact": 0.0,
        })
        return reasons[:6]


class StreamingTurnSession:
    """Stateful per-connection streaming pipeline: PCM16 -> VAD -> Acoustics -> TurnSense V2."""

    def __init__(self, engine: TurnSenseEngine, cfg: TurnDecisionConfig = TURN_CFG) -> None:
        self.engine = engine
        self.cfg = cfg
        self.vad = StreamingVAD()
        self.acoustics = StreamingAcousticExtractor()
        self.baselines = [FixedSilenceBaseline(ms) for ms in cfg.fixed_baselines_ms]
        self.transcript: str = ""
        self._consecutive_trigger_frames: int = 0
        self.turn_triggered: bool = False
        self.trigger_latency_ms: float | None = None
        self.baseline_triggers: dict[str, float | None] = {b.name: None for b in self.baselines}
        self.frame_index: int = 0

    def reset_turn(self) -> None:
        self.vad.reset()
        self.acoustics.reset()
        self.transcript = ""
        self._consecutive_trigger_frames = 0
        self.turn_triggered = False
        self.trigger_latency_ms = None
        self.baseline_triggers = {b.name: None for b in self.baselines}
        self.frame_index = 0

    def update_transcript(self, text: str) -> None:
        self.transcript = text or ""

    def process_audio_frame(self, frame: np.ndarray, transcript: str | None = None) -> dict:
        if transcript is not None:
            self.transcript = transcript

        self.frame_index += 1
        vad_res: VADFrameResult = self.vad.process_frame(frame)
        ac_vec: AcousticFeatureVector = self.acoustics.update(frame, vad_res)

        # Barge-in / continuation reset: if speaker resumes speaking, clear pending trigger
        if vad_res.is_speech:
            self._consecutive_trigger_frames = 0
            self.turn_triggered = False
            self.trigger_latency_ms = None
            for b in self.baselines:
                self.baseline_triggers[b.name] = None

        pred = self.engine.predict(
            acoustic_vec=ac_vec.values,
            transcript=self.transcript,
            is_currently_speaking=vad_res.is_speech,
            cfg=self.cfg,
        )

        # Hysteresis confirmation to avoid single-frame jitter
        if pred.decision == "TRIGGER_AI_RESPONSE" and self.vad.has_heard_speech:
            self._consecutive_trigger_frames += 1
            if self._consecutive_trigger_frames >= self.cfg.consecutive_trigger_frames and not self.turn_triggered:
                self.turn_triggered = True
                self.trigger_latency_ms = vad_res.silence_duration_ms
        else:
            self._consecutive_trigger_frames = 0

        # Track fixed-silence baselines side by side
        baseline_states: list[dict] = []
        for b in self.baselines:
            fired = self.vad.has_heard_speech and not vad_res.is_speech and b.predict_complete(vad_res.silence_duration_ms)
            if fired and self.baseline_triggers[b.name] is None:
                self.baseline_triggers[b.name] = vad_res.silence_duration_ms
            baseline_states.append({
                "name": b.name,
                "threshold_ms": b.threshold_ms,
                "triggered": self.baseline_triggers[b.name] is not None,
                "trigger_latency_ms": self.baseline_triggers[b.name],
            })

        return {
            "frame_index": self.frame_index,
            "timestamp_ms": round(self.frame_index * AUDIO_CFG.frame_duration_ms, 1),
            "transcript": self.transcript,
            "vad": {
                "state": vad_res.state.value,
                "is_speech": vad_res.is_speech,
                "speech_prob": vad_res.speech_prob,
                "rms": vad_res.rms,
                "snr_db": vad_res.snr_db,
                "silence_duration_ms": vad_res.silence_duration_ms,
                "speech_duration_ms": vad_res.speech_duration_ms,
            },
            "turn": {
                "p_complete": pred.p_complete_v2,
                "p_continue": pred.p_continue_v2,
                "p_complete_v1": pred.p_complete_v1,
                "p_complete_neural": pred.p_complete_neural,
                "p_complete_gbdt": pred.p_complete_gbdt,
                "p_complete_acoustic": pred.p_complete_acoustic_only,
                "p_complete_linguistic": pred.p_complete_linguistic_only,
                "acoustic_gate": pred.acoustic_gate,
                "linguistic_gate": pred.linguistic_gate,
                "decision": "TRIGGER_AI_RESPONSE" if self.turn_triggered else pred.decision,
                "ai_should_respond": self.turn_triggered,
                "trigger_latency_ms": self.trigger_latency_ms,
                "inference_ms": pred.inference_ms,
                "linguistic_cues": pred.linguistic_cues,
                "top_reasons": pred.top_reasons,
            },
            "baselines": baseline_states,
            "acoustics": ac_vec.as_dict,
        }
