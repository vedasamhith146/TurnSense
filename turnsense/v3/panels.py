"""Read local benchmark data without initializing models or dataset clients."""
import hashlib
import io
import json

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from turnsense.config import ARTIFACTS_DIR, AUDIO_CFG
from turnsense.audio.synthesizer import save_wav_pcm16

TARGET_LANGS = {"eng", "hin", "mar", "ben"}
SAMPLE_RATE = AUDIO_CFG.sample_rate
URL = "https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test/resolve/main/data/train-00000-of-00010.parquet"


def select_subset(ds, target_total, max_scan, exclude=()):
    """Deterministic class-balanced selection from HF streaming or local Parquet."""
    if target_total <= 0 or target_total % 2:
        raise ValueError("Expected a positive even number of clips")
    seen = set(exclude)
    pos_rows: list[dict] = []
    neg_rows: list[dict] = []
    half = target_total // 2

    for scanned, row in enumerate(ds):
        if scanned >= max_scan or (len(pos_rows) >= half and len(neg_rows) >= half):
            break
        if row.get("id") in seen:
            continue
        lang = str(row.get("language", "")).lower()
        if lang not in TARGET_LANGS:
            continue
        label = 1 if bool(row.get("endpoint_bool", False)) else 0
        if label == 1 and len(pos_rows) >= half:
            continue
        if label == 0 and len(neg_rows) >= half:
            continue

        raw_bytes = row["audio"]["bytes"]
        if not raw_bytes:
            continue
        try:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception:
            continue
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != SAMPLE_RATE and wav.size > 1:
            target_len = int(round(wav.size * SAMPLE_RATE / sr))
            wav = np.interp(
                np.linspace(0.0, 1.0, max(target_len, 1), dtype=np.float32),
                np.linspace(0.0, 1.0, wav.size, dtype=np.float32),
                wav,
            ).astype(np.float32)

        # Keep last 8 seconds
        if wav.size > int(8.0 * SAMPLE_RATE):
            wav = wav[-int(8.0 * SAMPLE_RATE) :]
        if wav.size < int(0.35 * SAMPLE_RATE):
            continue

        rec = {
            "id": str(row.get("id", f"clip_{scanned}")),
            "language": lang,
            "label": label,
            "synthetic": bool(row.get("synthetic", False)),
            "dataset": str(row.get("dataset", "pipecat_v3.2")),
            "spoken_text": str(row.get("spoken_text") or ""),
            "audio": wav,
        }
        seen.add(rec["id"])
        if label == 1:
            pos_rows.append(rec)
        else:
            neg_rows.append(rec)

    combined = pos_rows + neg_rows
    rng = np.random.default_rng(42)
    rng.shuffle(combined)
    return combined


def records(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=80):
        yield from batch.to_pylist()


def load_panels(path):
    with path.open("rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
    if sha != "a87c75806b814ee7379998b6f9dc65a6433c01bfec2875e62c5d1ccd2b37257a":
        raise ValueError("Use the original first test shard. Its SHA-256 differs from this benchmark.")
    original = select_subset(records(path),300,4500)
    ids = {r["id"] for r in original}
    more = select_subset(records(path),300,4500,ids)
    assert len(ids)==len(more)==300 and not ids.intersection(r["id"] for r in more)
    return original, more, sha


def restore_waveforms(rows):
    folder = ARTIFACTS_DIR / "real_human_demos"
    manifest = json.loads((folder / "demos_meta.json").read_text(encoding="utf8"))
    by_id = {r["id"]: r["audio"] for r in rows}
    for item in manifest:
        save_wav_pcm16(folder / (item["id"] + ".wav"), by_id[item["source_id"]], sample_rate=16000)
    print(f"Restored {len(manifest)} demo clips")
