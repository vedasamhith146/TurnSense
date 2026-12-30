"""Shared audio processing and decision rules for benchmark, upload and microphone."""
import numpy as np
from turnsense.config import AUDIO_CFG
from turnsense.audio.acoustic_features import StreamingAcousticExtractor
from turnsense.audio.vad import StreamingVAD

THRESHOLD = 0.50
WINDOW = 8 * AUDIO_CFG.sample_rate

def acoustic_state(wav):
    if not len(wav) or not np.isfinite(wav).all():
        raise ValueError("Expected nonempty finite audio")
    vad, ext = StreamingVAD(), StreamingAcousticExtractor()
    frame = AUDIO_CFG.frame_samples
    # Respect the training convention of using full frames and padding sub-frame clips.
    for i in range(max(1, len(wav) // frame)):
        x = wav[i*frame:(i+1)*frame]
        if len(x) < frame:
            x = np.pad(x, (0, frame - len(x)))
        result = vad.process_frame(x)
        features = ext.update(x, result)
    return features, result

def blend_logits(neural, trees):
    p = np.clip(0.60 * np.asarray(neural) + 0.40 * np.asarray(trees), 1e-4, 1 - 1e-4)
    return np.log(p/(1-p)).reshape(-1, 1)

def calibrated(model, neural, trees):
    return np.clip(model.predict_proba(blend_logits(neural, trees))[:, 1], 0.01, 0.99)
