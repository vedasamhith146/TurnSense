"""Fit and calibrate turn classifiers on Pipecat Smart Turn v3.2.
The data includes synthetic clips. Use verify.py for deployed-path metrics.
"""
from __future__ import annotations

from turnsense.v3.panels import select_subset
import json
import time
from pathlib import Path
import joblib
from turnsense.v3.policy import THRESHOLD, acoustic_state, calibrated, blend_logits
import numpy as np
import torch
import torch.nn as nn
from datasets import Audio, load_dataset
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from turnsense.audio.acoustic_features import StreamingAcousticExtractor
from turnsense.audio.synthesizer import save_wav_pcm16
from turnsense.audio.vad import StreamingVAD
from turnsense.config import ARTIFACTS_DIR, AUDIO_CFG, BENCHMARKS_DIR, MODELS_DIR, ensure_artifact_dirs
from turnsense.evaluation.benchmark import expected_calibration_error, reliability_curve_bins
from turnsense.v3.whisper_backbone import (
    SAMPLE_RATE,
    TurnSenseV3FusionNet,
    WhisperSpeechBackbone,
)

REAL_DEMOS_DIR = ARTIFACTS_DIR / "real_human_demos"

def _extract_dsp_from_wav(wav: np.ndarray) -> np.ndarray:
    return acoustic_state(wav)[0].values


def _stream_pipecat_subset(
    repo_id: str,
    target_total: int,
    max_scan: int = 8000,
) -> list[dict]:
    """Stream balanced English + Hindi/Indian clips from Pipecat Smart Turn v3.2."""
    ds = load_dataset(repo_id, split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    return select_subset(ds, target_total, max_scan)

def _eval_row(name: str, y_true: np.ndarray, y_prob: np.ndarray, thresh: float = THRESHOLD) -> dict:
    y_pred = (y_prob >= thresh).astype(int)
    neg = y_true == 0
    pos = y_true == 1
    pir = float(np.mean(y_pred[neg] == 1)) * 100.0 if np.any(neg) else 0.0
    mer = float(np.mean(y_pred[pos] == 0)) * 100.0 if np.any(pos) else 0.0
    return {
        "model": name,
        "premature_interruption_rate_pct": round(pir, 2),
        "missed_endpoint_rate_pct": round(mer, 2),
        "f1_pct": round(float(f1_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "precision_pct": round(float(precision_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "recall_pct": round(float(recall_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "ece": round(expected_calibration_error(y_true, y_prob), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def train_and_benchmark_v3(
    n_train: int = 1000,
    n_test: int = 300,
    seed: int = 42,
) -> dict:
    ensure_artifact_dirs()
    REAL_DEMOS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print(f"[TurnSense V3] Streaming {n_train} train + {n_test} official test clips from Pipecat Smart Turn v3.2...")
    train_rows = _stream_pipecat_subset("pipecat-ai/smart-turn-data-v3.2-train", target_total=n_train, max_scan=9000)
    test_rows = _stream_pipecat_subset("pipecat-ai/smart-turn-data-v3.2-test", target_total=n_test, max_scan=4500)
    print(f"[TurnSense V3] Streamed train={len(train_rows)}, test={len(test_rows)} in {time.perf_counter() - t0:.1f}s")

    if len(train_rows) != n_train or len(test_rows) != n_test:
        raise ValueError("Dataset smaller than requested. Refusing to replace the saved benchmark.")
    train_ids = {row["id"] for row in train_rows}
    test_ids = {row["id"] for row in test_rows}
    if train_ids & test_ids or len(train_ids) != n_train or len(test_ids) != n_test:
        raise ValueError("Duplicate clip IDs within or across splits")

    # Save 6 real held-out clips (3 Hindi/Indian + 3 English, mix of complete/incomplete) for live UI demo!
    demo_meta: list[dict] = []
    hin_demos = [r for r in test_rows if r["language"] in ("hin", "mar", "ben")][:3]
    eng_demos = [r for r in test_rows if r["language"] == "eng"][:3]
    for idx, r in enumerate(hin_demos + eng_demos):
        clip_id = f"real_{r['language']}_{idx}"
        wav_path = REAL_DEMOS_DIR / f"{clip_id}.wav"
        save_wav_pcm16(wav_path, r["audio"], sample_rate=SAMPLE_RATE)
        demo_meta.append({
            "id": clip_id,
            "source_id": r["id"],
            "language": r["language"],
            "dataset": r["dataset"],
            "expected_complete": bool(r["label"] == 1),
            "duration_ms": round(len(r["audio"]) / SAMPLE_RATE * 1000.0, 1),
            "audio_url": f"/api/v3/real-clips/{clip_id}/audio",
        })
    (REAL_DEMOS_DIR / "demos_meta.json").write_text(json.dumps(demo_meta, indent=2), encoding="utf-8")

    # Extract 768-dim Whisper-tiny embeddings on CUDA RTX 4050
    t_emb = time.perf_counter()
    backbone = WhisperSpeechBackbone()
    print(f"[TurnSense V3] Extracting Whisper-tiny 768-dim embeddings on {backbone.device}...")
    Xw_train_all = backbone.extract_batch([r["audio"] for r in train_rows], batch_size=24)
    Xw_test = backbone.extract_batch([r["audio"] for r in test_rows], batch_size=24)
    print(f"[TurnSense V3] Whisper extraction done in {time.perf_counter() - t_emb:.1f}s")

    # Extract 18-dim real DSP prosody features
    t_dsp = time.perf_counter()
    Xd_train_all = np.stack([_extract_dsp_from_wav(r["audio"]) for r in train_rows], axis=0).astype(np.float32)
    Xd_test = np.stack([_extract_dsp_from_wav(r["audio"]) for r in test_rows], axis=0).astype(np.float32)
    print(f"[TurnSense V3] Streaming DSP extraction done in {time.perf_counter() - t_dsp:.1f}s")

    y_train_all = np.array([r["label"] for r in train_rows], dtype=np.int64)
    y_test = np.array([r["label"] for r in test_rows], dtype=np.int64)
    langs_test = np.array([r["language"] for r in test_rows])

    # Split train_rows into train (75%) / val (15%) / calibration (10%)
    idx_all = np.arange(len(train_rows))
    idx_tr, idx_vc = train_test_split(idx_all, test_size=0.25, random_state=seed, stratify=y_train_all)
    idx_va, idx_cal = train_test_split(idx_vc, test_size=0.40, random_state=seed, stratify=y_train_all[idx_vc])

    w_scaler = StandardScaler().fit(Xw_train_all[idx_tr])
    d_scaler = StandardScaler().fit(Xd_train_all[idx_tr])

    Xw_tr_s = w_scaler.transform(Xw_train_all[idx_tr]).astype(np.float32)
    Xw_va_s = w_scaler.transform(Xw_train_all[idx_va]).astype(np.float32)
    Xw_cal_s = w_scaler.transform(Xw_train_all[idx_cal]).astype(np.float32)
    Xw_te_s = w_scaler.transform(Xw_test).astype(np.float32)

    Xd_tr_s = d_scaler.transform(Xd_train_all[idx_tr]).astype(np.float32)
    Xd_va_s = d_scaler.transform(Xd_train_all[idx_va]).astype(np.float32)
    Xd_cal_s = d_scaler.transform(Xd_train_all[idx_cal]).astype(np.float32)
    Xd_te_s = d_scaler.transform(Xd_test).astype(np.float32)

    # 1. DSP-Prosody-Only baseline (18-dim HGBT)
    dsp_only = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=seed)
    dsp_only.fit(Xd_train_all[idx_tr], y_train_all[idx_tr])
    p_dsp_test = dsp_only.predict_proba(Xd_test)[:, 1]

    # 2. Whisper-Tiny Linear Probe
    whisper_linear = LogisticRegression(C=0.15, max_iter=500, random_state=seed)
    whisper_linear.fit(Xw_tr_s, y_train_all[idx_tr])
    p_wlin_test = whisper_linear.predict_proba(Xw_te_s)[:, 1]

    # 3. Fused GBDT (Whisper-tiny PCA/raw + DSP)
    X_fused_tr = np.hstack([Xw_tr_s, Xd_tr_s])
    X_fused_cal = np.hstack([Xw_cal_s, Xd_cal_s])
    X_fused_te = np.hstack([Xw_te_s, Xd_te_s])
    v3_gbdt = HistGradientBoostingClassifier(
        max_iter=180, max_depth=5, learning_rate=0.05, l2_regularization=2.0, min_samples_leaf=20, random_state=seed
    )
    v3_gbdt.fit(X_fused_tr, y_train_all[idx_tr])
    p_gbdt_cal = v3_gbdt.predict_proba(X_fused_cal)[:, 1]
    p_gbdt_test = v3_gbdt.predict_proba(X_fused_te)[:, 1]

    # 4. TurnSense V3 Neural Gated Fusion Net on CUDA RTX 4050
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = TurnSenseV3FusionNet(whisper_dim=768, dsp_dim=18, dropout=0.30).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35)
    criterion = nn.BCEWithLogitsLoss()

    t_xw_tr = torch.tensor(Xw_tr_s, device=device)
    t_xd_tr = torch.tensor(Xd_tr_s, device=device)
    t_y_tr = torch.tensor(y_train_all[idx_tr], dtype=torch.float32, device=device)

    t_xw_va = torch.tensor(Xw_va_s, device=device)
    t_xd_va = torch.tensor(Xd_va_s, device=device)
    t_y_va = torch.tensor(y_train_all[idx_va], dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = None
    history = []
    bs = 64

    for epoch in range(1, 36):
        net.train()
        perm = torch.randperm(t_xw_tr.size(0), device=device)
        tr_loss = 0.0
        nb = 0
        for s in range(0, t_xw_tr.size(0), bs):
            b = perm[s : s + bs]
            optimizer.zero_grad()
            logits, _ = net(t_xw_tr[b], t_xd_tr[b])
            loss = criterion(logits, t_y_tr[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            optimizer.step()
            tr_loss += float(loss.item())
            nb += 1
        scheduler.step()

        net.eval()
        with torch.no_grad():
            vl, _ = net(t_xw_va, t_xd_va)
            val_loss = float(criterion(vl, t_y_va).item())
            val_acc = float(((torch.sigmoid(vl) >= 0.5).float() == t_y_va).float().mean().item())
        history.append({"epoch": epoch, "train_loss": round(tr_loss / max(nb, 1), 4), "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4)})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    assert best_state is not None
    net.load_state_dict(best_state)
    net.to("cpu").eval()

    with torch.no_grad():
        cal_logits, _ = net(torch.tensor(Xw_cal_s), torch.tensor(Xd_cal_s))
        p_net_cal = torch.sigmoid(cal_logits).numpy()
        te_logits, te_gates = net(torch.tensor(Xw_te_s), torch.tensor(Xd_te_s))
        p_net_test = torch.sigmoid(te_logits).numpy()
        gates_np = te_gates.numpy()

    # 5. Platt Sigmoid Calibration on held-out calibration split
    logit_cal = blend_logits(p_net_cal, p_gbdt_cal)
    calibrator = LogisticRegression(C=10.0, max_iter=300)
    calibrator.fit(logit_cal, y_train_all[idx_cal])

    p_v3_cal_test = calibrated(calibrator, p_net_test, p_gbdt_test)

    # Fixed silence baseline on real audio (trailing VAD silence >= 500ms / 800ms)
    sil_test = Xd_test[:, 0]
    p_f500 = 1.0 / (1.0 + np.exp(-np.clip((sil_test - 500.0) / 140.0, -15, 15)))
    p_f800 = 1.0 / (1.0 + np.exp(-np.clip((sil_test - 800.0) / 140.0, -15, 15)))

    # Benchmark inference latency on 30 real clips (Whisper GPU + Fusion CPU)
    lat_ms = []
    for r in test_rows[:30]:
        t1 = time.perf_counter()
        ew = backbone.extract_one(r["audio"])
        ed = _extract_dsp_from_wav(r["audio"])
        ew_s = w_scaler.transform(ew.reshape(1, -1)).astype(np.float32)
        ed_s = d_scaler.transform(ed.reshape(1, -1)).astype(np.float32)
        with torch.no_grad():
            lg, _ = net(torch.from_numpy(ew_s), torch.from_numpy(ed_s))
            pn = float(torch.sigmoid(lg).item())
        pg = float(v3_gbdt.predict_proba(np.hstack([ew_s, ed_s]))[0, 1])
        pe = float(np.clip(0.60 * pn + 0.40 * pg, 1e-4, 1.0 - 1e-4))
        _ = float(calibrator.predict_proba([[np.log(pe / (1.0 - pe))]])[0, 1])
        lat_ms.append((time.perf_counter() - t1) * 1000.0)

    # Save V3 artifacts
    torch.save({"state_dict": best_state, "whisper_dim": 768, "dsp_dim": 18}, MODELS_DIR / "turnsense_v3_net.pt")
    joblib.dump(
        {
            "w_scaler": w_scaler,
            "d_scaler": d_scaler,
            "v3_gbdt": v3_gbdt,
            "calibrator": calibrator,
            "whisper_linear": whisper_linear,
            "dsp_only": dsp_only,
        },
        MODELS_DIR / "turnsense_v3_bundle.joblib",
    )

    models_table = [
        _eval_row("Fixed Silence (500ms) [Real Audio]", y_test, p_f500),
        _eval_row("Fixed Silence (800ms) [Real Audio]", y_test, p_f800),
        _eval_row("Streaming DSP-Only (18-dim HGBT)", y_test, p_dsp_test),
        _eval_row("Whisper-Tiny Linear Probe (768-dim)", y_test, p_wlin_test),
        _eval_row("TurnSense V3 GBDT (Whisper + DSP)", y_test, p_gbdt_test),
        _eval_row("TurnSense V3 Neural (Gated Whisper+DSP)", y_test, p_net_test),
        _eval_row("TurnSense V3 (Calibrated Real-Speech Ensemble)", y_test, p_v3_cal_test),
    ]

    # Language breakdown: English vs Hindi/Indian
    eng_mask = langs_test == "eng"
    ind_mask = ~eng_mask
    lang_breakdown = {}
    if np.any(eng_mask):
        lang_breakdown["english"] = {
            "count": int(np.sum(eng_mask)),
            "turnsense_v3": _eval_row("TurnSense V3", y_test[eng_mask], p_v3_cal_test[eng_mask]),
            "fixed_800ms": _eval_row("Fixed 800ms", y_test[eng_mask], p_f800[eng_mask]),
        }
    if np.any(ind_mask):
        lang_breakdown["hindi_and_indian"] = {
            "count": int(np.sum(ind_mask)),
            "languages_included": sorted(list(set(langs_test[ind_mask].tolist()))),
            "turnsense_v3": _eval_row("TurnSense V3", y_test[ind_mask], p_v3_cal_test[ind_mask]),
            "fixed_800ms": _eval_row("Fixed 800ms", y_test[ind_mask], p_f800[ind_mask]),
        }

    held_out = [dict(id=r["id"], language=r["language"], synthetic=r["synthetic"],
                     label=int(r["label"]), probability=float(p))
                for r,p in zip(test_rows,p_v3_cal_test)]
    (BENCHMARKS_DIR / "v3_predictions.json").write_text(json.dumps(held_out, indent=2), encoding="utf-8")
    report = {
        "decision_threshold": THRESHOLD,
        "synthetic_tag_count": sum(r["synthetic"] for r in test_rows),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_train": "pipecat-ai/smart-turn-data-v3.2-train",
        "dataset_test": "pipecat-ai/smart-turn-data-v3.2-test",
        "backbone": "openai/whisper-tiny (encoder, 768-dim mean+terminal) + 18-dim Streaming DSP",
        "device": str(backbone.device),
        "n_train_total": len(train_rows),
        "n_test_official": len(test_rows),
        "best_val_loss": round(best_val_loss, 4),
        "total_pipeline_sec": round(time.perf_counter() - t0, 1),
        "models": models_table,
        "language_breakdown": lang_breakdown,
        "mean_gates": {
            "whisper_speech_gate": round(float(np.mean(gates_np[:, 0])), 4),
            "dsp_prosody_gate": round(float(np.mean(gates_np[:, 1])), 4),
        },
        "calibration_curve_v3": reliability_curve_bins(y_test, p_v3_cal_test),
        "end_to_end_latency_ms": {
            "p50": round(float(np.percentile(lat_ms, 50)), 2),
            "p95": round(float(np.percentile(lat_ms, 95)), 2),
            "mean": round(float(np.mean(lat_ms)), 2),
        },
        "train_history": history,
        "real_demo_clips": demo_meta,
    }
    (BENCHMARKS_DIR / "v3_real_speech_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== TurnSense V3 Official Real-Speech Benchmark (N={len(test_rows)} Pipecat v3.2 Test Clips) ===")
    for m in models_table:
        print(
            f"{m['model']:48s} | PIR: {m['premature_interruption_rate_pct']:5.2f}% | "
            f"MER: {m['missed_endpoint_rate_pct']:5.2f}% | F1: {m['f1_pct']:5.2f}% | "
            f"AUC: {m['roc_auc']:.4f} | ECE: {m['ece']:.4f}"
        )
    print(f"End-to-End Real-Audio Latency (Whisper-Tiny {backbone.device} + DSP + V3): p50={report['end_to_end_latency_ms']['p50']}ms, p95={report['end_to_end_latency_ms']['p95']}ms")
    return report


if __name__ == "__main__":
    train_and_benchmark_v3()
