"""Recompute the pooled metrics and latency percentiles without ML packages."""
import json
from pathlib import Path
from statistics import mean, quantiles

DATA = Path(__file__).resolve().parents[1] / "artifacts" / "benchmarks"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def evaluate(rows, score, decide):
    positive = [score(r) for r in rows if r["label"]]
    negative = [score(r) for r in rows if not r["label"]]
    auc = mean((a > b) + 0.5 * (a == b) for a in positive for b in negative)
    tp = sum(decide(r) and r["label"] for r in rows)
    fp = sum(decide(r) for r in rows) - tp
    fn = len(positive) - tp
    f1 = 2 * tp / (2 * tp + fp + fn)
    return f"F1 {f1:.2%} | ROC-AUC {auc:.4f} | early {fp} | missed {fn}"


if __name__ == "__main__":
    rows = []
    for panel in ("original", "replication"):
        rows.extend(load(f"verified_{panel}.json")["predictions"])
    assert len(rows) == len({r["id"] for r in rows}) == 600
    print(f"{len(rows)} clips, {sum(r['synthetic'] for r in rows)} tagged synthetic")
    silence = lambda r: r["silence"] >= 800
    print("800 ms", evaluate(rows, silence, silence))
    for key in ("net", "tree"):
        print(key, evaluate(rows, lambda r: r[key], lambda r: r[key] >= 0.5))
    # Use saved decisions because a rounded score can fall exactly on the threshold.
    print("V3", evaluate(rows, lambda r: r["p"], lambda r: r["decision"]))
    for name, times in load("latency_ms.json").items():
        p95 = quantiles(times, n=100, method="inclusive")[94]
        print(f"{name}, n={len(times)}, p95 {p95:.1f} ms")
