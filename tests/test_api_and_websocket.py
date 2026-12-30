"""End-to-end FastAPI REST & WebSocket streaming tests."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from turnsense.audio.synthesizer import synthesize_utterance_audio
from turnsense.server.app import app


def test_rest_endpoints_health_benchmarks_scenarios_evaluate():
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        b = client.get("/api/benchmarks")
        assert b.status_code == 200
        assert len(b.json()["models"]) >= 9

        ins = client.get("/api/model-insights")
        assert ins.status_code == 200
        assert ins.json()["features"]["total_fused_dims"] == 64

        sc = client.get("/api/scenarios")
        assert sc.status_code == 200
        scenarios = sc.json()
        assert len(scenarios) >= 6

        sim = client.post(f"/api/scenarios/{scenarios[0]['id']}/simulate")
        assert sim.status_code == 200
        sim_data = sim.json()
        assert len(sim_data["timeline"]) > 10
        assert sim_data["premature_interruptions"]["TurnSense V2"] == 0

        ev = client.post(
            "/api/evaluate",
            json={
                "transcript": "Mera order cancel kar do please.",
                "silence_duration_ms": 750.0,
                "speech_duration_ms": 1400.0,
                "contour": "falling",
                "terminal_lengthening": False,
            },
        )
        assert ev.status_code == 200
        assert ev.json()["turn"]["p_complete"] >= 0.65

        # Test real WAV upload endpoint
        import io
        import wave
        wav = synthesize_utterance_audio(speech_duration_ms=900.0, silence_duration_ms=700.0, contour="falling", seed=7)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())
        buf.seek(0)
        up = client.post(
            "/api/analyze-wav",
            files={"file": ("sample.wav", buf.read(), "audio/wav")},
            data={"transcript": "Haan mera order confirm kar do."},
        )
        assert up.status_code == 200
        assert up.json()["final"]["turn"]["p_complete"] >= 0.65

        ood = client.get("/api/ood-adversarial")
        assert ood.status_code == 200
        assert ood.json()["adversarial_passed"] >= 11

        v3b = client.get("/api/v3/benchmarks")
        assert v3b.status_code == 200
        assert v3b.json()["n_test_official"] == 300

        clips = client.get("/api/v3/real-clips")
        assert clips.status_code == 200
        import json
        from turnsense.config import ARTIFACTS_DIR
        folder = ARTIFACTS_DIR / "real_human_demos"
        manifest = json.loads((folder / "demos_meta.json").read_text())
        assert len(manifest) == 22
        assert clips.json() == [c for c in manifest if (folder / (c["id"] + ".wav")).exists()]
        if not clips.json():
            assert client.get("/api/v3/real-clips/missing/audio").status_code == 404


def test_websocket_pcm16_streaming():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"

            ws.send_json({"type": "transcript", "text": "Mujhe Delhi se..."})
            wav = synthesize_utterance_audio(
                speech_duration_ms=450.0,
                silence_duration_ms=450.0,
                contour="flat_hesitation",
                seed=99,
            )
            pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            ws.send_bytes(pcm16)
            msg = ws.receive_json()
            assert msg["type"] == "telemetry"
            assert "turn" in msg["payload"]
            assert msg["payload"]["turn"]["ai_should_respond"] is False

            ws.send_json({"type": "reset"})
            ack = ws.receive_json()
            assert ack["type"] == "reset_ack"
