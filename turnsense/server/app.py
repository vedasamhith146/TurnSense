"""FastAPI REST & WebSocket streaming server for TurnSense V2."""

from __future__ import annotations

import io
import json
import asyncio
from threading import Lock
from turnsense.v3.policy import WINDOW
import time
import uuid
import wave
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from turnsense import __version__
from turnsense.audio.acoustic_features import ACOUSTIC_FEATURE_NAMES
from turnsense.audio.synthesizer import synthesize_utterance_audio
from turnsense.config import (
    ARTIFACTS_DIR,
    AUDIO_CFG,
    BASE_DIR,
    BENCHMARKS_DIR,
    MODELS_DIR,
    SCENARIOS_AUDIO_DIR,
    TURN_CFG,
)
from turnsense.evaluation.scenarios import (
    SCENARIO_MAP,
    SCENARIOS,
    build_scenario_audio,
    ensure_scenario_wavs,
)
from turnsense.models.fusion_engine import StreamingTurnSession, TurnSenseEngine
from turnsense.nlp.hinglish_analyzer import LINGUISTIC_FEATURE_NAMES
from turnsense.server.telemetry import TelemetryStore

FRONTEND_DIR = BASE_DIR / "frontend"

_START_TIME = time.time()
_engine: TurnSenseEngine | None = None
_telemetry: TelemetryStore | None = None
_v3_engine = None


_model_lock = Lock()


def get_v3_engine():
    global _v3_engine
    with _model_lock:
        if _v3_engine is None:
            try:
                from turnsense.v3.engine_v3 import TurnSenseV3Engine
                _v3_engine = TurnSenseV3Engine()
            except (ImportError, OSError, RuntimeError) as exc:
                raise HTTPException(503, "V3 unavailable. Install requirements and cache Whisper Tiny.") from exc
    return _v3_engine


async def send_snapshot(ws, audio):
    try:
        def infer():
            return get_v3_engine().predict_audio(audio)
        result = await asyncio.to_thread(infer)
        await ws.send_json({"type": "v3_snapshot", "samples": len(audio), "payload": result})
    except HTTPException as exc:
        await ws.send_json({"type": "v3_error", "detail": exc.detail})
    except (RuntimeError, ValueError, OSError):
        await ws.send_json({"type": "v3_error", "detail": "Snapshot unavailable. Try another recording."})


def get_engine() -> TurnSenseEngine:
    global _engine
    if _engine is None:
        _engine = TurnSenseEngine()
    return _engine


def get_telemetry() -> TelemetryStore:
    global _telemetry
    if _telemetry is None:
        _telemetry = TelemetryStore()
    return _telemetry


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_engine()
    get_telemetry()
    ensure_scenario_wavs()
    yield


app = FastAPI(
    title="TurnSense — Real-Time Conversational Intelligence Engine",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8095", "http://localhost:8095"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class EvaluateRequest(BaseModel):
    transcript: str = Field(default="", description="Current partial or full Hinglish/English transcript")
    silence_duration_ms: float = Field(default=650.0, ge=0.0, le=5000.0)
    speech_duration_ms: float = Field(default=1400.0, ge=100.0, le=15000.0)
    contour: str = Field(default="falling", pattern="^(falling|rising|flat_hesitation)$")
    terminal_lengthening: bool = Field(default=False)


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health():
    engine = get_engine()
    telemetry = get_telemetry()
    return {
        "status": "ok",
        "service": "TurnSense",
        "version": __version__,
        "uptime_sec": round(time.time() - _START_TIME, 1),
        "model_loaded": engine is not None,
        "telemetry_events": telemetry.get_summary(limit=1)["total_events"],
        "config": {
            "sample_rate": AUDIO_CFG.sample_rate,
            "frame_duration_ms": AUDIO_CFG.frame_duration_ms,
            "trigger_threshold": TURN_CFG.trigger_threshold,
            "hold_threshold": TURN_CFG.hold_threshold,
            "min_silence_for_trigger_ms": TURN_CFG.min_silence_for_trigger_ms,
        },
    }


@app.get("/api/benchmarks")
def get_benchmarks():
    report_path = BENCHMARKS_DIR / "benchmark_report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not generated yet.")
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.get("/api/ood-adversarial")
def get_ood_adversarial():
    report_path = BENCHMARKS_DIR / "ood_adversarial_report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="OOD & adversarial report not generated yet.")
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.get("/api/v3/benchmarks")
def get_v3_benchmarks():
    report_path = BENCHMARKS_DIR / "v3_real_speech_report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="TurnSense V3 real-speech benchmark not generated yet.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["replays"] = []
    for name in ("original", "replication"):
        path = BENCHMARKS_DIR / f"verified_{name}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            report["replays"].append({k:v for k,v in data.items() if k!="predictions"})
    return report


@app.get("/api/v3/real-clips")
def list_real_clips():
    meta_path = ARTIFACTS_DIR / "real_human_demos" / "demos_meta.json"
    if not meta_path.exists():
        return []
    clips = json.loads(meta_path.read_text(encoding="utf-8"))
    return [clip for clip in clips if (meta_path.parent / (clip["id"] + ".wav")).is_file()]


@app.get("/api/v3/real-clips/{clip_id}/audio")
def get_real_clip_audio(clip_id: str):
    wav_path = ARTIFACTS_DIR / "real_human_demos" / f"{clip_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail=f"Real clip not found: {clip_id}")
    return FileResponse(str(wav_path), media_type="audio/wav", filename=f"{clip_id}.wav")


@app.post("/api/v3/real-clips/{clip_id}/analyze")
def analyze_real_clip(clip_id: str):
    wav_path = ARTIFACTS_DIR / "real_human_demos" / f"{clip_id}.wav"
    meta_path = ARTIFACTS_DIR / "real_human_demos" / "demos_meta.json"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail=f"Real clip not found: {clip_id}")
    v3 = get_v3_engine()
    if v3 is None:
        raise HTTPException(status_code=503, detail="TurnSense V3 model not loaded.")
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    v3_out = v3.predict_audio(audio, sample_rate=sr)
    meta_list = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    clip_meta = next((m for m in meta_list if m["id"] == clip_id), {"id": clip_id})
    return {"clip": clip_meta, "v3": v3_out}


@app.post("/api/analyze-wav")
def analyze_wav(
    file: UploadFile = File(...),
    transcript: str = Form(default=""),
):
    """Analyze any uploaded PCM WAV recording through the real streaming VAD + TurnSense V2 pipeline."""
    raw = file.file.read(12_000_001)
    if len(raw)>12_000_000:
        raise HTTPException(413, "Maximum WAV upload size is 12 MB")
    if not raw:
        raise HTTPException(status_code=400, detail="Empty WAV file uploaded")
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid WAV file: {exc}") from exc

    if not frames or sr < 8000 or sr > 192000 or n_channels not in (1, 2):
        raise HTTPException(400, "Use a non-empty mono or stereo WAV at 8–192 kHz")
    if len(frames) % (n_channels * sampwidth) or len(frames) > 60 * sr * n_channels * sampwidth:
        raise HTTPException(400, "Provide complete audio frames of up to 60 seconds")
    if sampwidth == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported WAV sample width: {sampwidth} bytes (use 16-bit PCM)")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    # Linear resample to 16 kHz if needed
    if sr != AUDIO_CFG.sample_rate and audio.size > 1:
        target_len = int(round(audio.size * AUDIO_CFG.sample_rate / sr))
        x_old = np.linspace(0.0, 1.0, audio.size, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, max(target_len, 1), dtype=np.float32)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    engine = get_engine()
    session = StreamingTurnSession(engine)
    frame_len = AUDIO_CFG.frame_samples
    n_frames = max(1, len(audio) // frame_len)
    timeline = []
    last_res = None
    for i in range(n_frames):
        fr = audio[i * frame_len : (i + 1) * frame_len]
        if fr.size < frame_len:
            fr = np.pad(fr, (0, frame_len - fr.size))
        res = session.process_audio_frame(fr, transcript=transcript)
        last_res = res
        if i % 2 == 0 or res["turn"]["ai_should_respond"]:
            timeline.append({
                "t_ms": round(i * AUDIO_CFG.frame_duration_ms, 1),
                "transcript": res["transcript"],
                "vad": res["vad"],
                "turn": res["turn"],
                "baselines": res["baselines"],
            })

    assert last_res is not None
    v3_error = None
    try:
        v3_out = get_v3_engine().predict_audio(audio, sample_rate=AUDIO_CFG.sample_rate)
    except HTTPException as exc:
        v3_out, v3_error = None, exc.detail
    return {
        "filename": file.filename,
        "original_sample_rate": sr,
        "duration_ms": round(len(audio) / AUDIO_CFG.sample_rate * 1000.0, 1),
        "final": last_res,
        "v3_whisper": v3_out, "v3_error": v3_error,
        "timeline": timeline,
    }


@app.get("/api/model-insights")
def get_model_insights():
    meta_path = MODELS_DIR / "training_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return {
        "training_meta": meta,
        "architecture": {
            "name": "TurnSense V2 Calibrated Cross-Modal Fusion",
            "branches": [
                "PyTorch GatedTurnFusionNet (Acoustic 18->32, Linguistic 46->32, Temporal 4->16, Softmax Cross-Modal Gate, Hadamard Interaction)",
                "HistGradientBoostingClassifier (64 fused acoustic + Hinglish/English + char-ngram SVD features)",
            ],
            "calibration": "Platt (Sigmoid) Logit Calibration on held-out calibration split (10%)",
            "post_processing": "2-frame hysteresis confirmation + barge-in reset state machine",
        },
        "features": {
            "acoustic_count": len(ACOUSTIC_FEATURE_NAMES),
            "acoustic_names": list(ACOUSTIC_FEATURE_NAMES),
            "linguistic_count": len(LINGUISTIC_FEATURE_NAMES),
            "linguistic_names": list(LINGUISTIC_FEATURE_NAMES),
            "char_ngram_svd_dims": 24,
            "total_fused_dims": len(ACOUSTIC_FEATURE_NAMES) + len(LINGUISTIC_FEATURE_NAMES) + 24,
        },
        "telemetry": get_telemetry().get_summary(limit=15),
    }


@app.get("/api/telemetry")
def get_telemetry_endpoint():
    return get_telemetry().get_summary(limit=30)


@app.get("/api/scenarios")
def list_scenarios():
    return [
        {
            "id": s.id,
            "title": s.title,
            "language": s.language,
            "domain": s.domain,
            "description": s.description,
            "audio_url": f"/api/scenarios/{s.id}/audio",
            "segments": [
                {
                    "transcript": seg.transcript,
                    "speech_ms": seg.speech_ms,
                    "pause_ms": seg.pause_ms,
                    "contour": seg.contour,
                    "expected_complete": seg.expected_complete,
                    "note": seg.note,
                }
                for seg in s.segments
            ],
        }
        for s in SCENARIOS
    ]


@app.get("/api/scenarios/{scenario_id}/audio")
def get_scenario_audio(scenario_id: str):
    if scenario_id not in SCENARIO_MAP:
        raise HTTPException(status_code=404, detail=f"Unknown scenario: {scenario_id}")
    ensure_scenario_wavs()
    wav_path = SCENARIOS_AUDIO_DIR / f"{scenario_id}.wav"
    return FileResponse(str(wav_path), media_type="audio/wav", filename=f"{scenario_id}.wav")


@app.post("/api/scenarios/{scenario_id}/simulate")
def simulate_scenario(scenario_id: str):
    """Run full audio + streaming transcript of a scenario through TurnSense V2 & baselines."""
    if scenario_id not in SCENARIO_MAP:
        raise HTTPException(status_code=404, detail=f"Unknown scenario: {scenario_id}")

    scenario = SCENARIO_MAP[scenario_id]
    audio, schedule = build_scenario_audio(scenario)
    engine = get_engine()
    session = StreamingTurnSession(engine)

    frame_len = AUDIO_CFG.frame_samples
    n_frames = len(audio) // frame_len
    timeline: list[dict] = []

    for i in range(n_frames):
        t_ms = i * AUDIO_CFG.frame_duration_ms
        # Determine active segment & progressive ASR transcript
        active_seg = schedule[-1]
        for seg in schedule:
            if seg["start_ms"] <= t_ms < seg["end_ms"]:
                active_seg = seg
                break

        # Progressive word reveal during speech portion of active segment
        words = active_seg["transcript"].split()
        speech_dur = max(active_seg["speech_end_ms"] - active_seg["start_ms"], 1.0)
        prog = np.clip((t_ms - active_seg["start_ms"]) / speech_dur, 0.0, 1.0)
        n_revealed = max(1, int(np.ceil(prog * len(words)))) if words else 0
        partial_text = " ".join(words[:n_revealed])

        frame = audio[i * frame_len : (i + 1) * frame_len]
        res = session.process_audio_frame(frame, transcript=partial_text)

        # Keep every 2nd frame (60ms resolution) for crisp, fast UI playback
        if i % 2 == 0 or res["turn"]["ai_should_respond"]:
            timeline.append({
                "t_ms": round(t_ms, 1),
                "segment_index": active_seg["segment_index"],
                "expected_complete": active_seg["expected_complete"],
                "transcript": res["transcript"],
                "vad": res["vad"],
                "turn": res["turn"],
                "baselines": res["baselines"],
            })

    # Compute scenario comparison summary
    premature_events = {"TurnSense V2": 0, "Fixed Silence (500ms)": 0, "Fixed Silence (800ms)": 0, "Fixed Silence (1200ms)": 0}
    for seg in schedule:
        if not seg["expected_complete"]:
            seg_frames = [f for f in timeline if f["segment_index"] == seg["segment_index"]]
            if any(f["turn"]["ai_should_respond"] for f in seg_frames):
                premature_events["TurnSense V2"] += 1
            for bname in ("Fixed Silence (500ms)", "Fixed Silence (800ms)", "Fixed Silence (1200ms)"):
                if any(
                    any(b["name"] == bname and b["triggered"] for b in f["baselines"])
                    for f in seg_frames
                ):
                    premature_events[bname] += 1

    # Record final frame in telemetry
    if timeline:
        last = timeline[-1]
        bmap = {b["name"]: b["triggered"] for b in last["baselines"]}
        get_telemetry().record_turn(
            session_id=f"sim-{scenario_id}",
            source="scenario_sim",
            transcript=last["transcript"],
            silence_ms=last["vad"]["silence_duration_ms"],
            speech_ms=last["vad"]["speech_duration_ms"],
            p_complete_v2=last["turn"]["p_complete"],
            p_continue_v2=last["turn"]["p_continue"],
            acoustic_gate=last["turn"]["acoustic_gate"],
            linguistic_gate=last["turn"]["linguistic_gate"],
            decision=last["turn"]["decision"],
            inference_ms=last["turn"]["inference_ms"],
            fixed_500=bmap.get("Fixed Silence (500ms)", False),
            fixed_800=bmap.get("Fixed Silence (800ms)", False),
            fixed_1200=bmap.get("Fixed Silence (1200ms)", False),
        )

    return {
        "scenario": {
            "id": scenario.id,
            "title": scenario.title,
            "language": scenario.language,
            "domain": scenario.domain,
            "description": scenario.description,
            "ai_reply": scenario.ai_reply,
            "fixed_interrupt_ghost": scenario.fixed_interrupt_ghost,
            "audio_url": f"/api/scenarios/{scenario.id}/audio",
            "total_duration_ms": round(len(audio) / AUDIO_CFG.sample_rate * 1000.0, 1),
        },
        "schedule": schedule,
        "premature_interruptions": premature_events,
        "timeline": timeline,
    }


@app.post("/api/evaluate")
def evaluate_single_turn(req: EvaluateRequest):
    """Stateless turn evaluation using synthesized prosody + live Hinglish/English text."""
    engine = get_engine()
    session = StreamingTurnSession(engine)
    wav = synthesize_utterance_audio(
        speech_duration_ms=req.speech_duration_ms,
        silence_duration_ms=req.silence_duration_ms,
        contour=req.contour,
        terminal_lengthening=req.terminal_lengthening,
        seed=77,
    )
    frame_len = AUDIO_CFG.frame_samples
    n_frames = max(1, len(wav) // frame_len)
    last_out = None
    for i in range(n_frames):
        frame = wav[i * frame_len : (i + 1) * frame_len]
        last_out = session.process_audio_frame(frame, transcript=req.transcript)

    assert last_out is not None
    bmap = {b["name"]: b["triggered"] for b in last_out["baselines"]}
    get_telemetry().record_turn(
        session_id=f"rest-{uuid.uuid4().hex[:8]}",
        source="rest_evaluate",
        transcript=req.transcript,
        silence_ms=last_out["vad"]["silence_duration_ms"],
        speech_ms=last_out["vad"]["speech_duration_ms"],
        p_complete_v2=last_out["turn"]["p_complete"],
        p_continue_v2=last_out["turn"]["p_continue"],
        acoustic_gate=last_out["turn"]["acoustic_gate"],
        linguistic_gate=last_out["turn"]["linguistic_gate"],
        decision=last_out["turn"]["decision"],
        inference_ms=last_out["turn"]["inference_ms"],
        fixed_500=bmap.get("Fixed Silence (500ms)", False),
        fixed_800=bmap.get("Fixed Silence (800ms)", False),
        fixed_1200=bmap.get("Fixed Silence (1200ms)", False),
    )
    return last_out


@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket):
    """Real-time bidirectional PCM16 audio + live transcript streaming endpoint."""
    await ws.accept()
    engine = get_engine()
    session = StreamingTurnSession(engine)
    session_id = f"ws-{uuid.uuid4().hex[:8]}"
    pcm_buffer = np.zeros(0, dtype=np.float32)
    frame_len = AUDIO_CFG.frame_samples
    recorded_trigger = False

    tail = np.empty(0, dtype=np.float32)
    pending = None
    await ws.send_json({"type": "ready", "session_id": session_id, "sample_rate": AUDIO_CFG.sample_rate})

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("text") is not None:
                try:
                    data = json.loads(msg["text"])
                    if not isinstance(data, dict):
                        raise ValueError
                except ValueError:
                    await ws.send_json({"type":"error", "detail":"Expected a JSON object"})
                    continue
                mtype = data.get("type")
                if mtype == "transcript":
                    session.update_transcript(data.get("text", ""))
                elif mtype == "snapshot":
                    if tail.size < int(0.35 * AUDIO_CFG.sample_rate):
                        await ws.send_json({"type":"v3_error", "detail":"Record at least 350 ms first."})
                    elif pending is not None and not pending.done():
                        await ws.send_json({"type":"v3_error", "detail":"A snapshot is already running."})
                    else:
                        pending = asyncio.create_task(send_snapshot(ws, tail.copy()))
                elif mtype == "reset":
                    if pending is not None:
                        pending.cancel()
                    tail = np.empty(0, dtype=np.float32)
                    session.reset_turn()
                    pcm_buffer = np.zeros(0, dtype=np.float32)
                    recorded_trigger = False
                    await ws.send_json({"type": "reset_ack"})
                elif mtype == "ping":
                    await ws.send_json({"type": "pong", "ts": time.time()})

            elif msg.get("bytes") is not None:
                raw_bytes = msg["bytes"]
                if not raw_bytes:
                    continue
                if len(raw_bytes) % 2 or len(raw_bytes)>2*WINDOW:
                    await ws.send_json({"type":"error","detail":"Expected up to 8 s of aligned PCM16"})
                    continue
                samples = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
                tail = np.concatenate((tail, samples))[-WINDOW:]
                pcm_buffer = np.concatenate([pcm_buffer, samples])

                last_frame_payload = None
                while pcm_buffer.size >= frame_len:
                    frame = pcm_buffer[:frame_len]
                    pcm_buffer = pcm_buffer[frame_len:]
                    last_frame_payload = session.process_audio_frame(frame)

                    if last_frame_payload["turn"]["ai_should_respond"] and not recorded_trigger:
                        recorded_trigger = True
                        bmap = {b["name"]: b["triggered"] for b in last_frame_payload["baselines"]}
                        get_telemetry().record_turn(
                            session_id=session_id,
                            source="live_mic_ws",
                            transcript=last_frame_payload["transcript"],
                            silence_ms=last_frame_payload["vad"]["silence_duration_ms"],
                            speech_ms=last_frame_payload["vad"]["speech_duration_ms"],
                            p_complete_v2=last_frame_payload["turn"]["p_complete"],
                            p_continue_v2=last_frame_payload["turn"]["p_continue"],
                            acoustic_gate=last_frame_payload["turn"]["acoustic_gate"],
                            linguistic_gate=last_frame_payload["turn"]["linguistic_gate"],
                            decision=last_frame_payload["turn"]["decision"],
                            inference_ms=last_frame_payload["turn"]["inference_ms"],
                            fixed_500=bmap.get("Fixed Silence (500ms)", False),
                            fixed_800=bmap.get("Fixed Silence (800ms)", False),
                            fixed_1200=bmap.get("Fixed Silence (1200ms)", False),
                        )
                    elif last_frame_payload["vad"]["is_speech"]:
                        recorded_trigger = False

                if last_frame_payload is not None:
                    await ws.send_json({"type": "telemetry", "payload": last_frame_payload})
    except WebSocketDisconnect:
        pass
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
