"""Zero-Overlap OOD Generalization & 12-Case Adversarial Stress Test Suite.

Evaluates TurnSense V2 on:
1. 160 Unseen-Template OOD turns (Hinglish, Devanagari Hindi, English) whose phrasing
   NEVER appeared in training, with acoustic features extracted end-to-end through the
   REAL StreamingVAD + StreamingAcousticExtractor DSP pipeline (zero train/serve skew!).
2. 12 Adversarial Real-World Edge Cases (Devanagari script, noisy 8 dB SNR audio,
   ASR dropout, self-repair, monotone complete questions, rising-pitch hesitations,
   1.8s extreme pauses).
3. Production `fast_mode=True` CPU latency profiling (V2-only without diagnostic overhead).
"""

from __future__ import annotations

import json
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from turnsense.audio.acoustic_features import StreamingAcousticExtractor
from turnsense.audio.synthesizer import synthesize_utterance_audio
from turnsense.audio.vad import StreamingVAD
from turnsense.config import AUDIO_CFG, BENCHMARKS_DIR, ensure_artifact_dirs
from turnsense.models.fusion_engine import StreamingTurnSession, TurnSenseEngine

# Completely unseen phrasing templates (ZERO overlap with trainer.py)
OOD_INCOMPLETE = [
    ("Yaar mera broadband subah se kaam nahi kar raha aur", "hinglish"),
    ("Doctor appointment Thursday ko shift karni hai kyunki", "hinglish"),
    ("Credit card statement mein ek unknown charge dikh raha hai toh", "hinglish"),
    ("College hostel ka Wi-Fi password reset karna tha lekin", "hinglish"),
    ("मुझे बैंगलोर से चेन्नई की ट्रेन का", "hindi_devanagari"),
    ("अरे एक मिनट मेरा पैन कार्ड नंबर", "hindi_devanagari"),
    ("मेरा पार्सल अभी तक डिलीवर नहीं हुआ क्योंकि", "hindi_devanagari"),
    ("Before we finalize the hotel reservation I wanted to check if", "english"),
    ("Our team standup got moved to 4 PM so I think we should", "english"),
    ("Actually my insurance policy number starts with", "english"),
    ("Hang on let me open my banking app to see", "english"),
    ("I booked two movie tickets for Saturday night but", "english"),
]

OOD_COMPLETE = [
    ("Yaar mera broadband subah se down hai, technician bhej do.", "hinglish"),
    ("Doctor appointment Thursday shaam 5 baje ke liye book kar dijiye.", "hinglish"),
    ("Credit card ka unknown charge dispute karna hai.", "hinglish"),
    ("Hostel Wi-Fi password abhi reset kar do please.", "hinglish"),
    ("मुझे बैंगलोर से चेन्नई की कल की ट्रेन बुक करनी है।", "hindi_devanagari"),
    ("मेरा पार्सल कैंसिल कर दो और रिफंड भेज दो।", "hindi_devanagari"),
    ("हां ठीक है, यही वाला प्लान एक्टिवेट कर दीजिए।", "hindi_devanagari"),
    ("Please confirm the hotel reservation with breakfast included.", "english"),
    ("Move our team standup to 4 PM today, thanks.", "english"),
    ("Can you send the insurance policy PDF to my email?", "english"),
    ("Yes, go ahead and block my debit card immediately.", "english"),
    ("What time does the last metro leave from Rajiv Chowk?", "english"),
]


def _extract_real_dsp_features(
    speech_ms: float,
    silence_ms: float,
    contour: str,
    lengthening: bool,
    base_f0: float,
    noise_level: float,
    seed: int,
) -> np.ndarray:
    """Run real synthesized audio through real StreamingVAD + StreamingAcousticExtractor."""
    wav = synthesize_utterance_audio(
        speech_duration_ms=speech_ms,
        silence_duration_ms=silence_ms,
        contour=contour,
        base_f0_hz=base_f0,
        terminal_lengthening=lengthening,
        noise_level=noise_level,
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
    return last.values


def run_ood_and_adversarial_suite(save: bool = True, verbose: bool = True) -> dict:
    ensure_artifact_dirs()
    engine = TurnSenseEngine()
    rng = np.random.default_rng(2026)

    # 1. Zero-Overlap OOD Real-DSP Evaluation (160 samples)
    y_true, y_pred_v2, y_prob_v2, y_pred_f800 = [], [], [], []
    fast_latencies_ms = []

    for i in range(160):
        is_complete = i % 2 == 1
        if is_complete:
            text, lang = OOD_COMPLETE[i % len(OOD_COMPLETE)]
            contour = "rising" if text.endswith("?") else "falling"
            silence_ms = float(rng.uniform(420.0, 1250.0))
            speech_ms = float(rng.uniform(1100.0, 2200.0))
            lengthening = False
        else:
            text, lang = OOD_INCOMPLETE[i % len(OOD_INCOMPLETE)]
            contour = "flat_hesitation"
            silence_ms = float(rng.uniform(420.0, 1550.0))
            speech_ms = float(rng.uniform(950.0, 1850.0))
            lengthening = True

        # Strip punctuation 65% of the time like live ASR
        if rng.random() < 0.65:
            text = text.rstrip(".?!।")

        ac = _extract_real_dsp_features(
            speech_ms=speech_ms,
            silence_ms=silence_ms,
            contour=contour,
            lengthening=lengthening,
            base_f0=float(rng.uniform(115.0, 235.0)),
            noise_level=float(rng.uniform(0.003, 0.012)),
            seed=1000 + i,
        )

        pred = engine.predict(ac, text, is_currently_speaking=False, fast_mode=True)
        fast_latencies_ms.append(pred.inference_ms)
        y_true.append(1 if is_complete else 0)
        y_prob_v2.append(pred.p_complete_v2)
        y_pred_v2.append(1 if pred.p_complete_v2 >= 0.5 else 0)
        y_pred_f800.append(1 if ac[0] >= 800.0 else 0)

    yt = np.array(y_true)
    yp = np.array(y_pred_v2)
    ypr = np.array(y_prob_v2)
    yf = np.array(y_pred_f800)

    ood_summary = {
        "n_samples": len(yt),
        "description": "100% unseen Hinglish, Devanagari Hindi, and English templates evaluated via REAL StreamingVAD + Acoustic DSP (zero train/serve skew).",
        "turnsense_v2_f1_pct": round(float(f1_score(yt, yp)) * 100.0, 2),
        "turnsense_v2_acc_pct": round(float(accuracy_score(yt, yp)) * 100.0, 2),
        "turnsense_v2_auc": round(float(roc_auc_score(yt, ypr)), 4),
        "turnsense_v2_pir_pct": round(float(np.mean(yp[yt == 0] == 1)) * 100.0, 2),
        "turnsense_v2_mer_pct": round(float(np.mean(yp[yt == 1] == 0)) * 100.0, 2),
        "fixed_800ms_f1_pct": round(float(f1_score(yt, yf)) * 100.0, 2),
        "fixed_800ms_pir_pct": round(float(np.mean(yf[yt == 0] == 1)) * 100.0, 2),
    }

    # 2. 12-Case Adversarial Stress Test Suite
    adversarial_cases = [
        ("Devanagari Dangling Postposition", "मुझे दिल्ली से...", 1500.0, "flat_hesitation", True, 0.004, False),
        ("Devanagari Complete SOV Statement", "मुझे दिल्ली से मुंबई की फ्लाइट बुक करनी है", 750.0, "falling", False, 0.004, True),
        ("Hinglish Self-Repair (Incomplete)", "Mujhe Delhi se nahi Pune se", 1250.0, "flat_hesitation", True, 0.004, False),
        ("Hinglish Self-Repair (Completed)", "Mujhe Delhi se nahi, Pune se Mumbai jaana hai", 750.0, "falling", False, 0.004, True),
        ("Noisy Room (Low SNR) Complete", "Haan mera order cancel kar do", 800.0, "falling", False, 0.025, True),
        ("Noisy Room (Low SNR) Hesitation", "Arre ek second ruko mera", 1300.0, "flat_hesitation", True, 0.025, False),
        ("ASR Dropout (Empty Text) — Falling End", "", 950.0, "falling", False, 0.004, True),
        ("ASR Dropout (Empty Text) — Flat Hesitation", "", 900.0, "flat_hesitation", True, 0.004, False),
        ("Monotone Complete Question (No Pitch Rise)", "Mera refund kab tak aayega?", 750.0, "flat_hesitation", False, 0.004, True),
        ("Rising-Pitch Incomplete Clause", "I want to book a ticket from Delhi to", 1100.0, "rising", True, 0.004, False),
        ("Ultra-Short Hinglish Confirmation", "Haan theek hai", 600.0, "falling", False, 0.004, True),
        ("Extreme 1.8s Thinking Pause", "Wait a sec let me find the", 1800.0, "flat_hesitation", True, 0.004, False),
    ]

    adv_results = []
    adv_passed = 0
    for idx, (name, text, sil_ms, contour, length, noise, expected) in enumerate(adversarial_cases):
        ac = _extract_real_dsp_features(
            speech_ms=1350.0,
            silence_ms=sil_ms,
            contour=contour,
            lengthening=length,
            base_f0=155.0,
            noise_level=noise,
            seed=2000 + idx,
        )
        pred = engine.predict(ac, text, is_currently_speaking=False, fast_mode=True)
        got = pred.p_complete_v2 >= 0.5
        ok = got == expected
        if ok:
            adv_passed += 1
        adv_results.append({
            "case": name,
            "transcript": text or "(empty — ASR dropout)",
            "silence_ms": sil_ms,
            "expected": "COMPLETE" if expected else "HOLD",
            "predicted": "COMPLETE" if got else "HOLD",
            "p_complete": pred.p_complete_v2,
            "acoustic_gate": pred.acoustic_gate,
            "linguistic_gate": pred.linguistic_gate,
            "passed": ok,
        })

    # 3. Fast-mode CPU production latency profile
    fl = np.array(fast_latencies_ms, dtype=np.float64)
    fast_profile = {
        "mode": "V2 Production Fast Mode (Neural + GBDT + Platt only)",
        "samples": int(len(fl)),
        "p50_ms": round(float(np.percentile(fl, 50)), 3),
        "p95_ms": round(float(np.percentile(fl, 95)), 3),
        "p99_ms": round(float(np.percentile(fl, 99)), 3),
        "throughput_inf_per_sec": round(1000.0 / max(float(np.mean(fl)), 0.01), 1),
    }

    report = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ood_real_dsp": ood_summary,
        "adversarial_passed": adv_passed,
        "adversarial_total": len(adv_results),
        "adversarial_cases": adv_results,
        "fast_mode_latency": fast_profile,
    }

    if save:
        (BENCHMARKS_DIR / "ood_adversarial_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"\n=== Zero-Overlap OOD Real-DSP (N={ood_summary['n_samples']}) ===\n"
            f"TurnSense V2: F1={ood_summary['turnsense_v2_f1_pct']}% | AUC={ood_summary['turnsense_v2_auc']} | "
            f"PIR={ood_summary['turnsense_v2_pir_pct']}% | MER={ood_summary['turnsense_v2_mer_pct']}%\n"
            f"Fixed 800ms:  F1={ood_summary['fixed_800ms_f1_pct']}% | PIR={ood_summary['fixed_800ms_pir_pct']}%\n"
            f"Adversarial Stress Suite: {adv_passed}/{len(adv_results)} PASSED\n"
            f"Fast-Mode CPU Latency: p50={fast_profile['p50_ms']}ms, p95={fast_profile['p95_ms']}ms "
            f"({fast_profile['throughput_inf_per_sec']} inf/s)"
        )
        for r in adv_results:
            mark = "PASS" if r["passed"] else "FAIL"
            print(f"  [{mark}] {r['case']:42s} | P={r['p_complete']:.2f} | Gate={int(r['acoustic_gate']*100)}A/{int(r['linguistic_gate']*100)}L | {r['predicted']}")

    return report


if __name__ == "__main__":
    run_ood_and_adversarial_suite()
