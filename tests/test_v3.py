import io
import wave
import numpy as np
from fastapi.testclient import TestClient
from turnsense.v3.policy import THRESHOLD, WINDOW, blend_logits, acoustic_state
from turnsense.server.app import app
from turnsense.config import ARTIFACTS_DIR


def test_shared_calibration_and_dsp():
    from turnsense.v3.train_and_eval_v3 import _extract_dsp_from_wav
    assert THRESHOLD == 0.50
    audio = np.zeros(16000,dtype="float32")
    assert np.allclose(_extract_dsp_from_wav(audio),acoustic_state(audio)[0].values)
    assert np.isfinite(blend_logits([0, 1],[0, 1])).all()
    assert np.isclose(blend_logits(.5,.5)[0,0],0)


def test_bad_wav_and_empty_pcm():
    raw = io.BytesIO()
    with wave.open(raw,"wb") as stream:
        stream.setparams((1,2,16000,0,"NONE",""))
        stream.writeframes(b"")
    with TestClient(app) as client:
        for payload in [b"broken",raw.getvalue()]:
            assert client.post("/api/analyze-wav",files={"file":("a.wav",payload)}).status_code==400


def test_stream_invalid_frames_and_reset():
    with TestClient(app) as client, client.websocket_connect("/ws/stream") as ws:
        assert ws.receive_json()["type"]=="ready"
        ws.send_bytes(b"x")
        assert ws.receive_json()["type"]=="error"
        ws.send_text("oops")
        assert ws.receive_json()["type"]=="error"
        ws.send_json({"type":"reset"})
        assert ws.receive_json()["type"]=="reset_ack"
        ws.send_json({"type":"snapshot"})
        assert ws.receive_json()["type"]=="v3_error"


def test_v3_clip_upload_and_microphone_agree(tmp_path, monkeypatch):
    from turnsense.config import SCENARIOS_AUDIO_DIR
    from turnsense.evaluation.scenarios import ensure_scenario_wavs
    with TestClient(app) as client:
        clips = client.get("/api/v3/real-clips").json()
        base = ARTIFACTS_DIR
        if not clips:
            # A clean checkout has no third-party recordings. Exercise the
            # same endpoints using a generated scenario in an isolated folder.
            ensure_scenario_wavs()
            base = tmp_path
            folder = base / "real_human_demos"
            folder.mkdir()
            (folder / "demo.wav").write_bytes(next(SCENARIOS_AUDIO_DIR.glob("*.wav")).read_bytes())
            (folder / "demos_meta.json").write_text('[{"id":"demo"},{"id":"missing"}]')
            from importlib import import_module
            monkeypatch.setattr(import_module("turnsense.server.app"), "ARTIFACTS_DIR", tmp_path)
            clips = client.get("/api/v3/real-clips").json()
            assert clips == [{"id":"demo"}]
        item = clips[0]
        raw = (base / "real_human_demos" / (item["id"]+".wav")).read_bytes()
        with wave.open(io.BytesIO(raw),"rb") as stream:
            pcm = stream.readframes(stream.getnframes())
        a = client.post("/api/v3/real-clips/"+item["id"]+"/analyze").json()["v3"]
        b = client.post("/api/analyze-wav",files={"file":("test.wav",raw)}).json()["v3_whisper"]
        with client.websocket_connect("/ws/stream") as ws:
            ws.receive_json()
            ws.send_bytes(pcm)
            assert ws.receive_json()["type"]=="telemetry"
            ws.send_json({"type":"snapshot"})
            msg=ws.receive_json()
            assert msg["type"]=="v3_snapshot" and msg["samples"]==min(WINDOW,len(pcm)//2)
            for other in [b,msg["payload"]]:
                assert other["threshold"]==a["threshold"]==THRESHOLD
                assert abs(other["p_complete"]-a["p_complete"]) < .002
                assert other["ai_should_respond"]==a["ai_should_respond"]


def test_verified_prediction_sets_are_disjoint_and_metrics_recompute():
    import json
    from turnsense.v3.train_and_eval_v3 import _eval_row
    ids=set()
    for name in ("original", "replication"):
        path=ARTIFACTS_DIR / "benchmarks" / f"verified_{name}.json"
        d=json.loads(path.read_text())
        rows=d["predictions"]
        row_ids={r["id"] for r in rows}
        assert len(row_ids)==len(rows)==300 and not row_ids.intersection(ids)
        ids.update(row_ids)
        labels=np.array([r["label"] for r in rows])
        assert labels.sum()==150
        predictions=np.array([float(r["decision"]) for r in rows])
        scores=np.array([r["p"] for r in rows])
        assert d["threshold"]==THRESHOLD
        assert _eval_row("v3",labels,predictions)["f1_pct"]==d["models"][0]["f1_pct"]
        assert _eval_row("v3",labels,scores)["roc_auc"]==d["models"][0]["roc_auc"]
