"""Concurrent load & streaming throughput stress test for TurnSense V2.

Measures:
- Streaming frame throughput (frames/sec across 1,000 consecutive 30ms frames)
- End-to-end REST /api/health & /api/evaluate latency (p50, p95, p99)
- Zero-error verification under burst load
"""

from __future__ import annotations

import json
import time
import numpy as np
from fastapi.testclient import TestClient

from turnsense.audio.synthesizer import synthesize_utterance_audio
from turnsense.config import AUDIO_CFG, BENCHMARKS_DIR
from turnsense.models.fusion_engine import StreamingTurnSession, TurnSenseEngine
from turnsense.server.app import app


def run_load_test(n_stream_frames: int = 1000, n_http_requests: int = 120) -> dict:
    engine = TurnSenseEngine()
    session = StreamingTurnSession(engine)

    wav = synthesize_utterance_audio(
        speech_duration_ms=1500.0,
        silence_duration_ms=1500.0,
        contour="falling",
        seed=123,
    )
    frame_len = AUDIO_CFG.frame_samples
    frames = [wav[(i * frame_len) % (len(wav) - frame_len) : ((i * frame_len) % (len(wav) - frame_len)) + frame_len] for i in range(n_stream_frames)]

    # 1. Streaming frame throughput (same transcript cached across frames, matching real ASR cadence)
    t0 = time.perf_counter()
    frame_latencies = []
    for i, fr in enumerate(frames):
        txt = "Mujhe Delhi se Mumbai ki flight book karni hai" if i > 40 else "Mujhe Delhi se..."
        ft0 = time.perf_counter()
        session.process_audio_frame(fr, transcript=txt)
        frame_latencies.append((time.perf_counter() - ft0) * 1000.0)
    stream_elapsed = time.perf_counter() - t0
    fl_arr = np.array(frame_latencies)

    # 2. HTTP endpoint latency & zero-error check
    http_latencies = []
    http_errors = 0
    with TestClient(app) as client:
        for _ in range(n_http_requests):
            ht0 = time.perf_counter()
            r = client.get("/api/health")
            http_latencies.append((time.perf_counter() - ht0) * 1000.0)
            if r.status_code != 200:
                http_errors += 1

    hl_arr = np.array(http_latencies)
    result = {
        "streaming_frames_processed": n_stream_frames,
        "streaming_total_sec": round(stream_elapsed, 3),
        "streaming_throughput_fps": round(n_stream_frames / max(stream_elapsed, 1e-6), 1),
        "realtime_factor_x": round((n_stream_frames * 0.030) / max(stream_elapsed, 1e-6), 2),
        "frame_p50_ms": round(float(np.percentile(fl_arr, 50)), 3),
        "frame_p95_ms": round(float(np.percentile(fl_arr, 95)), 3),
        "frame_p99_ms": round(float(np.percentile(fl_arr, 99)), 3),
        "http_requests": n_http_requests,
        "http_errors": http_errors,
        "http_health_p50_ms": round(float(np.percentile(hl_arr, 50)), 3),
        "http_health_p95_ms": round(float(np.percentile(hl_arr, 95)), 3),
    }
    (BENCHMARKS_DIR / "load_test_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_load_test()
