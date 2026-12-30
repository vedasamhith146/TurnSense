"""Replay every restored WAV through the app without tuning to the demo set."""
import json
from fastapi.testclient import TestClient
from turnsense.server.app import app
from turnsense.config import BENCHMARKS_DIR
from turnsense.v3.policy import THRESHOLD


def replay():
    rows = []
    with TestClient(app) as client:
        for clip in client.get("/api/v3/real-clips").json():
            path = "/api/v3/real-clips/" + clip["id"] + "/analyze"
            resp = client.post(path)
            resp.raise_for_status()
            pred = resp.json()["v3"]
            rows.append(dict(id=clip["id"], expected=clip["expected_complete"],
                             response=pred["ai_should_respond"], p=pred["p_complete"],
                             neural=pred["p_neural"], tree=pred["p_gbdt"]))
    if not rows:
        raise SystemExit("Restore the demo clips using python -m turnsense.v3.restore_demos SHARD.parquet")
    report = {"threshold": THRESHOLD, "n": len(rows),
              "correct": sum(r["expected"] == r["response"] for r in rows),
              "scope": "Restored demo examples only, not an independent test set", "rows": rows}
    (BENCHMARKS_DIR / "v3_replay.json").write_text(json.dumps(report,indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    replay()
