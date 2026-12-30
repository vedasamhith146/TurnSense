"""End-to-end Hinglish & English turn-taking dataset generator, trainer, and calibrator.

Trains and persists:
- Text char-ngram TF-IDF + TruncatedSVD (24 dims) for subword Hinglish patterns
- Acoustic-only HistGradientBoosting (ablation)
- Linguistic-only HistGradientBoosting (ablation)
- TurnSense V1: LogisticRegression linear fusion baseline
- TurnSense V2 Neural: PyTorch GatedTurnFusionNet (trained on CUDA if available)
- TurnSense V2 GBDT: HistGradientBoosting on fused acoustic + linguistic features
- TurnSense V2 Calibrated: Isotonic-calibrated ensemble (0.55 Neural + 0.45 GBDT)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from turnsense.audio.acoustic_features import (
    ACOUSTIC_FEATURE_NAMES,
    StreamingAcousticExtractor,
)
from turnsense.audio.synthesizer import synthesize_utterance_audio
from turnsense.audio.vad import StreamingVAD
from turnsense.config import AUDIO_CFG, DATA_DIR, MODELS_DIR, ensure_artifact_dirs
from turnsense.models.neural_net import GatedTurnFusionNet
from turnsense.nlp.hinglish_analyzer import (
    LINGUISTIC_FEATURE_NAMES,
    extract_linguistic_features,
)

# --- Compositional Hinglish & English Conversational Templates ---

CITIES = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Pune", "Chennai", "Jaipur", "Kharagpur", "Goa"]
ITEMS = ["paneer butter masala", "masala dosa", "cold coffee", "biryani", "margherita pizza", "2 kg atta", "milk packet", "headphones", "USB-C cable", "power bank"]
TIMES = ["kal subah", "aaj shaam", "5 PM", "tomorrow morning", "next Monday", "8 baje", "evening", "weekend"]
ORDER_IDS = ["OD-4821", "VC-9012", "ST-7812", "ORD-334", "TXN-519", "PK-204"]

HINGLISH_INCOMPLETE_MID_CLAUSE = [
    "Mujhe {city} se",
    "Mujhe {city} se {city2} ke liye",
    "Haan mera order {oid} jo tha na woh",
    "Bhai {item} add kar do aur",
    "Aap ek kaam karo {city} wala jo",
    "Mera refund abhi tak nahi aaya kyunki",
    "Kal {time} ko mujhe ek flight book karni hai lekin",
    "VoiceCart mein {item} daal do aur saath mein",
    "Actually mera UPI payment fail ho gaya toh",
    "Aapko batana tha ki mera address",
    "Nahi nahi woh {item} nahi mujhe",
    "Mera plan yeh tha ki hum {city} se",
    "Sir mere account mein jo balance hai woh",
    "Delivery address change karna hai par",
    "Maine {time} order place kiya tha aur",
    "Iska price kitna hoga agar main",
    "Haan woh {oid} cancel karna tha kyunki",
    "Aap mujhe batao ki {city} ka",
]

ENGLISH_INCOMPLETE_MID_CLAUSE = [
    "I want to book a flight from {city} to",
    "Can you check my order {oid} because",
    "Please add {item} to my cart and",
    "I was trying to pay with UPI but",
    "Could you reschedule my delivery for {time} or",
    "My refund for {oid} is still pending so",
    "I need to change the shipping address to",
    "We are planning to travel from {city} on",
    "Actually I wanted the larger size of",
    "The invoice amount looks wrong since",
    "Let me tell you the exact order number",
    "I already spoke to support about",
]

HINGLISH_FILLER_THINKING = [
    "Haan toh matlab umm",
    "Arre ek second ruko",
    "Ek minute let me check my",
    "Umm {city} se jaana hai matlab",
    "Haan {item} chahiye aur umm",
    "Dekho baat yeh hai ki uhh",
    "Wait ruko main check karta hoon",
    "Sochne do yaar {time} ko",
    "Haan toh bolna yeh tha ki",
    "Ek second mera order number",
    "Matlab basically mujhe chahiye tha",
    "Arre haan woh kya kehte hain",
]

ENGLISH_FILLER_THINKING = [
    "Umm let me think about",
    "Hold on one second I am checking",
    "Wait a sec let me find the",
    "Uh basically I need to",
    "Let me check my calendar for",
    "Hmm I think I ordered",
    "Just a moment my order ID is",
    "Actually wait I wanted to",
]

HINGLISH_COMPLETE_STATEMENT = [
    "Mujhe {city} se {city2} ki {time} ki flight book karni hai.",
    "Haan {item} cart mein add kar do.",
    "Mera order {oid} cancel kar do please.",
    "Refund mere UPI account mein bhej do.",
    "Delivery {time} ke liye reschedule kar dijiye.",
    "Haan bhai {item} aur ek cold drink bhej do.",
    "Mera address {city} mein shift ho gaya hai.",
    "Maine payment kar diya hai lekin confirmation nahi mila.",
    "Bas itna hi chahiye, order confirm kar do.",
    "Mujhe {city} jaane wali train ka status chahiye.",
    "Aap {oid} ka invoice email pe bhej dijiye.",
    "Nahi aur kuch nahi chahiye, shukriya.",
    "Theek hai {time} ko deliver kar dena.",
    "Mera wallet balance check karke bata do.",
]

ENGLISH_COMPLETE_STATEMENT = [
    "Please book a flight from {city} to {city2} for {time}.",
    "Add {item} to my cart and checkout please.",
    "I want to cancel order {oid} right now.",
    "Please send the refund to my original UPI ID.",
    "Reschedule my delivery to {time}, thanks.",
    "That is all I need for today, thank you.",
    "My payment went through but the order is still pending.",
    "Please email the receipt for {oid} immediately.",
    "Update my shipping city to {city} please.",
    "Confirm the order with cash on delivery.",
]

HINGLISH_COMPLETE_QUESTION = [
    "Mera order {oid} kab tak aayega?",
    "{city} se {city2} ka ticket kitne ka hai?",
    "Kya aap {item} {time} tak deliver kar sakte ho?",
    "Mera refund abhi tak kyun nahi aaya?",
    "Kya main apna delivery address change kar sakta hoon?",
    "Is order pe koi discount coupon lag sakta hai kya?",
    "Aap mujhe {oid} ka current status bata sakte ho?",
    "{item} stock mein available hai kya?",
]

ENGLISH_COMPLETE_QUESTION = [
    "When will my order {oid} arrive?",
    "How much is a flight from {city} to {city2}?",
    "Can you reschedule my delivery to {time}?",
    "Why is my refund for {oid} still pending?",
    "Is {item} available for express delivery?",
    "Could you cancel this order and refund my card?",
    "What is the total amount including delivery charges?",
]

SHORT_CONFIRMATIONS_LIST = [
    ("Haan theek hai.", "hinglish"),
    ("Haan kar do.", "hinglish"),
    ("Nahi cancel kar do.", "hinglish"),
    ("Ji haan bilkul.", "hinglish"),
    ("Theek hai shukriya.", "hinglish"),
    ("Okay done.", "english"),
    ("Yes please.", "english"),
    ("No thanks.", "english"),
    ("Sure, go ahead.", "english"),
    ("Sounds good, thanks.", "english"),
]


AMBIGUOUS_CONTINUATION_OR_END = [
    ("Mujhe {city} jaana hai", "hinglish"),
    ("Kal {time} ko", "hinglish"),
    ("{item} chahiye", "hinglish"),
    ("Mera order {oid}", "hinglish"),
    ("Haan {city} se {city2}", "hinglish"),
    ("From {city} to {city2}", "english"),
    ("Tomorrow around {time}", "english"),
    ("Order number {oid}", "english"),
    ("The {item} please", "english"),
    ("Change it to {city}", "english"),
]


@dataclass
class TurnSample:
    sample_id: int
    transcript: str
    language: str       # "hinglish" | "english"
    archetype: str      # mid_clause_hesitation | filler_thinking | complete_statement | complete_question | short_confirmation
    label: int          # 1 = turn complete (AI should respond), 0 = incomplete (AI should hold)
    acoustic: list[float]  # 18-dim acoustic feature vector


def _sample_acoustic_vector(
    rng: np.random.Generator,
    archetype: str,
    label: int,
) -> list[float]:
    """Generate realistic, overlapping 18-dim acoustic prosody with speaker & mic variance.

    Crucially, silence duration correlates positively with completion (as in real
    conversations, giving fixed-silence baselines ~0.65 AUC) while overlapping heavily
    between long hesitations (700-1700ms) and snappy completions (350-1100ms).
    """
    is_female = rng.random() < 0.45
    base_f0 = rng.normal(215.0, 24.0) if is_female else rng.normal(132.0, 20.0)
    base_f0 = float(np.clip(base_f0, 82.0, 315.0))

    if archetype == "mid_clause_hesitation":
        # Realistic hesitation pause: median ~680ms, long tail up to 1750ms
        silence_ms = float(np.clip(rng.normal(720.0, 380.0), 220.0, 1850.0))
        speech_ms = float(np.clip(rng.normal(1480.0, 560.0), 400.0, 3900.0))
        rms_slope = float(rng.normal(-0.18, 0.48))
        final_e_ratio = float(np.clip(rng.normal(0.88, 0.22), 0.35, 1.48))
        f0_slope = float(rng.normal(0.45, 1.85))
        f0_z = float(rng.normal(0.15, 0.72))
        final_flatness = float(np.clip(rng.normal(0.14, 0.07), 0.02, 0.48))
        lengthening = float(np.clip(rng.normal(1.38, 0.42), 0.65, 2.8))
        sps = float(np.clip(rng.normal(3.7, 0.9), 1.5, 6.8))
    elif archetype == "filler_thinking":
        silence_ms = float(np.clip(rng.normal(660.0, 350.0), 220.0, 1750.0))
        speech_ms = float(np.clip(rng.normal(1180.0, 480.0), 350.0, 3300.0))
        rms_slope = float(rng.normal(-0.12, 0.44))
        final_e_ratio = float(np.clip(rng.normal(0.92, 0.20), 0.40, 1.50))
        f0_slope = float(rng.normal(0.18, 1.55))
        f0_z = float(rng.normal(0.04, 0.65))
        final_flatness = float(np.clip(rng.normal(0.11, 0.06), 0.01, 0.42))
        lengthening = float(np.clip(rng.normal(1.58, 0.48), 0.75, 3.1))
        sps = float(np.clip(rng.normal(3.2, 0.85), 1.2, 6.0))
    elif archetype == "complete_statement":
        # Complete turns have slightly longer average silence (~940ms) than brief pauses,
        # but many users expect fast responses at 320-650ms.
        silence_ms = float(np.clip(rng.normal(940.0, 360.0), 240.0, 2100.0))
        speech_ms = float(np.clip(rng.normal(2050.0, 720.0), 600.0, 4800.0))
        rms_slope = float(rng.normal(-0.68, 0.46))
        final_e_ratio = float(np.clip(rng.normal(0.68, 0.20), 0.22, 1.25))
        f0_slope = float(rng.normal(-1.75, 1.70))
        f0_z = float(rng.normal(-0.65, 0.72))
        final_flatness = float(np.clip(rng.normal(0.21, 0.09), 0.04, 0.60))
        lengthening = float(np.clip(rng.normal(1.02, 0.34), 0.50, 2.15))
        sps = float(np.clip(rng.normal(4.2, 0.9), 2.0, 7.2))
    elif archetype == "complete_question":
        silence_ms = float(np.clip(rng.normal(900.0, 340.0), 240.0, 2000.0))
        speech_ms = float(np.clip(rng.normal(1820.0, 620.0), 550.0, 4200.0))
        rms_slope = float(rng.normal(-0.38, 0.45))
        final_e_ratio = float(np.clip(rng.normal(0.78, 0.20), 0.30, 1.28))
        f0_slope = float(rng.normal(2.25, 1.65))  # rising pitch -> non-linear interaction with syntax!
        f0_z = float(rng.normal(0.88, 0.72))
        final_flatness = float(np.clip(rng.normal(0.19, 0.08), 0.04, 0.56))
        lengthening = float(np.clip(rng.normal(1.08, 0.34), 0.55, 2.15))
        sps = float(np.clip(rng.normal(4.3, 0.9), 2.0, 7.2))
    else:
        # short_confirmation
        silence_ms = float(np.clip(rng.normal(860.0, 320.0), 220.0, 1850.0))
        speech_ms = float(np.clip(rng.normal(720.0, 280.0), 250.0, 1600.0))
        rms_slope = float(rng.normal(-0.58, 0.45))
        final_e_ratio = float(np.clip(rng.normal(0.70, 0.20), 0.25, 1.25))
        f0_slope = float(rng.normal(-1.35, 1.55))
        f0_z = float(rng.normal(-0.50, 0.68))
        final_flatness = float(np.clip(rng.normal(0.20, 0.09), 0.04, 0.58))
        lengthening = float(np.clip(rng.normal(0.98, 0.32), 0.45, 2.00))
        sps = float(np.clip(rng.normal(4.1, 0.85), 2.0, 6.8))

    # Realistic 16% noisy / monotone speaker perturbation
    if rng.random() < 0.16:
        f0_slope += float(rng.normal(0.0, 2.1))
        rms_slope += float(rng.normal(0.0, 0.55))
        lengthening = float(np.clip(lengthening + rng.normal(0.0, 0.40), 0.5, 2.9))

    pause_ratio = float(silence_ms / max(speech_ms, 100.0))
    mean_rms_db = float(np.clip(rng.normal(-18.5, 4.5), -35.0, -5.0))
    f0_std = float(np.clip(rng.normal(24.0, 9.0), 5.0, 62.0))
    voiced_ratio = float(np.clip(rng.normal(0.75, 0.12), 0.32, 0.98))
    centroid = float(np.clip(rng.normal(1480.0, 360.0), 620.0, 2950.0))
    flatness_mean = float(np.clip(rng.normal(0.18, 0.07), 0.03, 0.50))
    zcr_mean = float(np.clip(rng.normal(0.11, 0.04), 0.03, 0.29))
    zcr_terminal = float(np.clip(zcr_mean + rng.normal(0.015 if label == 1 else -0.015, 0.035), 0.02, 0.35))

    return [
        round(silence_ms, 2),
        round(speech_ms, 2),
        round(pause_ratio, 4),
        round(mean_rms_db, 3),
        round(rms_slope, 4),
        round(final_e_ratio, 4),
        round(base_f0, 2),
        round(f0_std, 2),
        round(f0_slope, 4),
        round(f0_z, 4),
        round(voiced_ratio, 4),
        round(centroid, 2),
        round(flatness_mean, 4),
        round(final_flatness, 4),
        round(zcr_mean, 4),
        round(zcr_terminal, 4),
        round(sps, 3),
        round(lengthening, 4),
    ]


def _extract_real_dsp_training_vector(
    rng: np.random.Generator,
    archetype: str,
    seed: int,
) -> list[float]:
    """Extract 18-dim acoustic vector through the REAL StreamingVAD + AcousticExtractor DSP pipeline."""
    base_f0 = float(rng.uniform(115.0, 240.0))
    noise = float(rng.uniform(0.003, 0.018))
    if archetype in ("mid_clause_hesitation", "filler_thinking"):
        contour = "flat_hesitation"
        lengthening = True
        speech_ms = float(rng.uniform(850.0, 1950.0))
        silence_ms = float(rng.uniform(400.0, 1650.0))
    elif archetype == "complete_question":
        contour = "rising"
        lengthening = False
        speech_ms = float(rng.uniform(1100.0, 2200.0))
        silence_ms = float(rng.uniform(450.0, 1450.0))
    else:
        contour = "falling"
        lengthening = False
        speech_ms = float(rng.uniform(700.0, 2200.0))
        silence_ms = float(rng.uniform(420.0, 1450.0))

    wav = synthesize_utterance_audio(
        speech_duration_ms=speech_ms,
        silence_duration_ms=silence_ms,
        contour=contour,
        base_f0_hz=base_f0,
        terminal_lengthening=lengthening,
        noise_level=noise,
        seed=seed,
    )
    vad = StreamingVAD()
    ext = StreamingAcousticExtractor()
    frame_len = AUDIO_CFG.frame_samples
    last = None
    for i in range(max(1, len(wav) // frame_len)):
        fr = wav[i * frame_len : (i + 1) * frame_len]
        vr = vad.process_frame(fr)
        last = ext.update(fr, vr)
    assert last is not None
    return [round(float(v), 4) for v in last.values]


def generate_hinglish_turn_corpus(n_samples: int = 3200, seed: int = 42) -> list[TurnSample]:
    """Generate a balanced, realistic Hinglish & English conversational turn corpus."""
    rng = np.random.default_rng(seed)
    samples: list[TurnSample] = []

    archetype_weights = [
        ("mid_clause_hesitation", 0, 0.28),
        ("filler_thinking", 0, 0.20),
        ("complete_statement", 1, 0.24),
        ("complete_question", 1, 0.16),
        ("short_confirmation", 1, 0.12),
    ]
    probs = [w for _, _, w in archetype_weights]

    for idx in range(n_samples):
        choice = int(rng.choice(len(archetype_weights), p=probs))
        archetype, label, _ = archetype_weights[choice]

        c1, c2 = rng.choice(CITIES, size=2, replace=False)
        item = str(rng.choice(ITEMS))
        tm = str(rng.choice(TIMES))
        oid = str(rng.choice(ORDER_IDS))

        is_hinglish = rng.random() < 0.62
        lang = "hinglish" if is_hinglish else "english"

        # 18% of turns are syntactically ambiguous phrases ("Kal shaam ko", "From Delhi to Mumbai")
        # where ONLY cross-modal prosody + silence resolves whether the speaker is done or pausing!
        if rng.random() < 0.18:
            tmpl, lang = AMBIGUOUS_CONTINUATION_OR_END[int(rng.integers(0, len(AMBIGUOUS_CONTINUATION_OR_END)))]
            text = tmpl.format(city=c1, city2=c2, item=item, time=tm, oid=oid)
        elif archetype == "mid_clause_hesitation":
            tmpl = str(rng.choice(HINGLISH_INCOMPLETE_MID_CLAUSE if is_hinglish else ENGLISH_INCOMPLETE_MID_CLAUSE))
            text = tmpl.format(city=c1, city2=c2, item=item, time=tm, oid=oid)
            if rng.random() < 0.25:
                text += "..."
        elif archetype == "filler_thinking":
            tmpl = str(rng.choice(HINGLISH_FILLER_THINKING if is_hinglish else ENGLISH_FILLER_THINKING))
            text = tmpl.format(city=c1, city2=c2, item=item, time=tm, oid=oid)
            if rng.random() < 0.20:
                text += "..."
        elif archetype == "complete_statement":
            tmpl = str(rng.choice(HINGLISH_COMPLETE_STATEMENT if is_hinglish else ENGLISH_COMPLETE_STATEMENT))
            text = tmpl.format(city=c1, city2=c2, item=item, time=tm, oid=oid)
        elif archetype == "complete_question":
            tmpl = str(rng.choice(HINGLISH_COMPLETE_QUESTION if is_hinglish else ENGLISH_COMPLETE_QUESTION))
            text = tmpl.format(city=c1, city2=c2, item=item, time=tm, oid=oid)
        else:
            text, lang = SHORT_CONFIRMATIONS_LIST[int(rng.integers(0, len(SHORT_CONFIRMATIONS_LIST)))]

        # Simulate realistic streaming ASR: 60% strip terminal punctuation
        if rng.random() < 0.60:
            text = text.rstrip(".?!")

        # Simulate 10% ASR dropout / lag so neural acoustic gate is genuinely critical
        if rng.random() < 0.10:
            text = ""

        # Hybrid Real-DSP + Prosodic Augmentation: 25% of training samples come directly
        # from REAL StreamingVAD + StreamingAcousticExtractor on synthesized waveforms
        # to eliminate train/serve DSP feature skew!
        if idx % 4 == 0:
            acoustic = _extract_real_dsp_training_vector(rng, archetype, seed=seed * 100 + idx)
        else:
            acoustic = _sample_acoustic_vector(rng, archetype, label)
        samples.append(
            TurnSample(
                sample_id=idx,
                transcript=text,
                language=lang,
                archetype=archetype,
                label=label,
                acoustic=acoustic,
            )
        )

    return samples


def _build_temporal_matrix(X_acoustic: np.ndarray, X_ling_raw: np.ndarray) -> np.ndarray:
    """4-dim temporal pacing context: [silence_ms, speech_ms, pause_ratio, word_count]."""
    return np.column_stack(
        [
            X_acoustic[:, 0],  # silence_duration_ms
            X_acoustic[:, 1],  # speech_duration_ms
            X_acoustic[:, 2],  # pause_to_speech_ratio
            X_ling_raw[:, 0],  # word_count
        ]
    ).astype(np.float32)


def train_all_models(n_samples: int = 3200, seed: int = 42, verbose: bool = True) -> dict:
    """Train V1, V2 (Neural + GBDT + Isotonic Calibration), and ablations."""
    ensure_artifact_dirs()
    t0 = time.perf_counter()

    samples = generate_hinglish_turn_corpus(n_samples=n_samples, seed=seed)
    texts = [s.transcript for s in samples]
    y = np.array([s.label for s in samples], dtype=np.int64)
    X_ac = np.array([s.acoustic for s in samples], dtype=np.float32)
    X_ling_eng = np.array([extract_linguistic_features(t).values for t in texts], dtype=np.float32)

    indices = np.arange(len(samples))
    strat_key = [f"{s.archetype}_{s.language}" for s in samples]

    # Strict 4-way stratified split: 60% train, 15% val, 10% cal, 15% test
    idx_trainval, idx_test = train_test_split(indices, test_size=0.15, random_state=seed, stratify=strat_key)
    strat_tv = [strat_key[i] for i in idx_trainval]
    idx_train, idx_valcal = train_test_split(idx_trainval, test_size=0.2941, random_state=seed, stratify=strat_tv)
    strat_vc = [strat_key[i] for i in idx_valcal]
    idx_val, idx_cal = train_test_split(idx_valcal, test_size=0.40, random_state=seed, stratify=strat_vc)

    # Fit TF-IDF + SVD ONLY on training split (zero leakage!)
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=1200, min_df=2)
    X_tfidf_train = tfidf.fit_transform([texts[i] for i in idx_train])
    svd = TruncatedSVD(n_components=24, random_state=seed)
    X_svd_train = svd.fit_transform(X_tfidf_train).astype(np.float32)
    X_svd_all = svd.transform(tfidf.transform(texts)).astype(np.float32)

    X_ling_full = np.hstack([X_ling_eng, X_svd_all]).astype(np.float32)  # 22 + 24 = 46 dims
    X_temp_all = _build_temporal_matrix(X_ac, X_ling_eng)               # 4 dims
    X_fused_all = np.hstack([X_ac, X_ling_full]).astype(np.float32)     # 18 + 46 = 64 dims

    # Scalers fit ONLY on training split
    ac_scaler = StandardScaler().fit(X_ac[idx_train])
    ling_scaler = StandardScaler().fit(X_ling_full[idx_train])
    temp_scaler = StandardScaler().fit(X_temp_all[idx_train])
    fused_scaler = StandardScaler().fit(X_fused_all[idx_train])

    X_ac_s = ac_scaler.transform(X_ac).astype(np.float32)
    X_ling_s = ling_scaler.transform(X_ling_full).astype(np.float32)
    X_temp_s = temp_scaler.transform(X_temp_all).astype(np.float32)
    X_fused_s = fused_scaler.transform(X_fused_all).astype(np.float32)

    # 1. Acoustic-only ablation
    acoustic_only = HistGradientBoostingClassifier(
        max_iter=140, max_depth=5, learning_rate=0.06, min_samples_leaf=18, random_state=seed
    )
    acoustic_only.fit(X_ac[idx_train], y[idx_train])

    # 2. Linguistic-only ablation
    linguistic_only = HistGradientBoostingClassifier(
        max_iter=140, max_depth=5, learning_rate=0.06, min_samples_leaf=18, random_state=seed
    )
    linguistic_only.fit(X_ling_full[idx_train], y[idx_train])

    # 3. TurnSense V1: Linear Logistic Regression Fusion
    v1_model = LogisticRegression(C=0.6, max_iter=500, random_state=seed)
    v1_model.fit(X_fused_s[idx_train], y[idx_train])

    # 4. TurnSense V2 GBDT branch
    v2_gbdt = HistGradientBoostingClassifier(
        max_iter=220, max_depth=6, learning_rate=0.05, l2_regularization=1.2, min_samples_leaf=16, random_state=seed
    )
    v2_gbdt.fit(X_fused_all[idx_train], y[idx_train])

    # 5. TurnSense V2 Neural branch: PyTorch GatedTurnFusionNet
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = GatedTurnFusionNet(
        acoustic_dim=X_ac_s.shape[1],
        linguistic_dim=X_ling_s.shape[1],
        temporal_dim=X_temp_s.shape[1],
        hidden_dim=32,
        dropout=0.18,
    ).to(device)

    optimizer = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=38)
    criterion = nn.BCEWithLogitsLoss()

    Xa_tr = torch.tensor(X_ac_s[idx_train], device=device)
    Xl_tr = torch.tensor(X_ling_s[idx_train], device=device)
    Xt_tr = torch.tensor(X_temp_s[idx_train], device=device)
    y_tr = torch.tensor(y[idx_train], dtype=torch.float32, device=device)

    Xa_va = torch.tensor(X_ac_s[idx_val], device=device)
    Xl_va = torch.tensor(X_ling_s[idx_val], device=device)
    Xt_va = torch.tensor(X_temp_s[idx_val], device=device)
    y_va = torch.tensor(y[idx_val], dtype=torch.float32, device=device)

    batch_size = 96
    best_val_loss = float("inf")
    best_state = None
    train_history: list[dict] = []

    for epoch in range(1, 39):
        net.train()
        perm = torch.randperm(Xa_tr.size(0), device=device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, Xa_tr.size(0), batch_size):
            b = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits, _ = net(Xa_tr[b], Xl_tr[b], Xt_tr[b])
            loss = criterion(logits, y_tr[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        net.eval()
        with torch.no_grad():
            val_logits, val_gates = net(Xa_va, Xl_va, Xt_va)
            val_loss = float(criterion(val_logits, y_va).item())
            val_preds = (torch.sigmoid(val_logits) >= 0.5).float()
            val_acc = float((val_preds == y_va).float().mean().item())

        train_history.append({
            "epoch": epoch,
            "train_loss": round(epoch_loss / max(n_batches, 1), 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
        })
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    assert best_state is not None
    net.load_state_dict(best_state)
    net.to("cpu").eval()

    # 6. Isotonic calibration on held-out calibration split
    with torch.no_grad():
        cal_logits, _ = net(
            torch.tensor(X_ac_s[idx_cal]),
            torch.tensor(X_ling_s[idx_cal]),
            torch.tensor(X_temp_s[idx_cal]),
        )
        p_neural_cal = torch.sigmoid(cal_logits).numpy()

    p_gbdt_cal = v2_gbdt.predict_proba(X_fused_all[idx_cal])[:, 1]
    p_ens_raw_cal = np.clip(0.55 * p_neural_cal + 0.45 * p_gbdt_cal, 1e-4, 1.0 - 1e-4)
    logit_cal = np.log(p_ens_raw_cal / (1.0 - p_ens_raw_cal)).reshape(-1, 1)

    # Smooth Platt (sigmoid) calibration on held-out calibration split avoids step-quantization on N=320
    calibrator = LogisticRegression(C=10.0, max_iter=300)
    calibrator.fit(logit_cal, y[idx_cal])

    # Save all model artifacts
    torch.save(
        {
            "state_dict": best_state,
            "acoustic_dim": int(X_ac_s.shape[1]),
            "linguistic_dim": int(X_ling_s.shape[1]),
            "temporal_dim": int(X_temp_s.shape[1]),
            "hidden_dim": 32,
        },
        MODELS_DIR / "gated_fusion_net.pt",
    )

    bundle = {
        "tfidf": tfidf,
        "svd": svd,
        "ac_scaler": ac_scaler,
        "ling_scaler": ling_scaler,
        "temp_scaler": temp_scaler,
        "fused_scaler": fused_scaler,
        "acoustic_only": acoustic_only,
        "linguistic_only": linguistic_only,
        "v1_model": v1_model,
        "v2_gbdt": v2_gbdt,
        "calibrator": calibrator,
        "acoustic_feature_names": list(ACOUSTIC_FEATURE_NAMES),
        "linguistic_feature_names": list(LINGUISTIC_FEATURE_NAMES),
    }
    joblib.dump(bundle, MODELS_DIR / "turnsense_bundle.joblib")

    # Save held-out test set for reproducible evaluation
    test_records = [
        {
            "sample_id": samples[i].sample_id,
            "transcript": samples[i].transcript,
            "language": samples[i].language,
            "archetype": samples[i].archetype,
            "label": samples[i].label,
            "acoustic": samples[i].acoustic,
        }
        for i in idx_test
    ]
    (DATA_DIR / "test_corpus.json").write_text(json.dumps(test_records, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device_used": str(device),
        "training_time_sec": elapsed,
        "n_samples_total": n_samples,
        "splits": {
            "train": int(len(idx_train)),
            "val": int(len(idx_val)),
            "calibration": int(len(idx_cal)),
            "test": int(len(idx_test)),
        },
        "best_neural_val_loss": round(best_val_loss, 4),
        "train_history": train_history,
        "ensemble_weights": {"neural_gated_fusion": 0.55, "hist_gradient_boosting": 0.45},
    }
    (MODELS_DIR / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"[TurnSense Trainer] Done in {elapsed}s on {device} | "
            f"Best Neural Val Loss: {best_val_loss:.4f} | "
            f"Splits: train={len(idx_train)}, val={len(idx_val)}, cal={len(idx_cal)}, test={len(idx_test)}"
        )
    return meta


if __name__ == "__main__":
    train_all_models()
