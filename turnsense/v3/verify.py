"""Verify saved weights with the deployed per-clip path. No fitting or threshold search."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

from turnsense.config import ARTIFACTS_DIR, BENCHMARKS_DIR
from turnsense.v3.engine_v3 import TurnSenseV3Engine
from turnsense.v3.train_and_eval_v3 import _eval_row
from turnsense.v3.panels import URL, load_panels, restore_waveforms
from turnsense.v3.policy import THRESHOLD
from turnsense.audio.synthesizer import save_wav_pcm16


def balanced_demos(rows, exclude):
    # Choose before inference. Independent of correctness, confidence and model output.
    folder = ARTIFACTS_DIR / "real_human_demos"
    meta = folder / "demos_meta.json"
    original = [r for r in json.loads(meta.read_text()) if not r["id"].startswith("panel_")]
    selected = []
    for lang in ("eng", "hin", "mar", "ben"):
        for label in (0,1):
            pool = [r for r in rows if r["language"] == lang and r["label"] == label and r["id"] not in exclude]
            for j,r in enumerate(sorted(pool, key=lambda r:r["id"])[:2]):
                name = f"panel_{lang}_{label}_{j}"
                save_wav_pcm16(folder / (name+".wav"), r["audio"], sample_rate=16000)
                selected.append(dict(id=name, source_id=r["id"], language=lang, dataset=r["dataset"],
                                     expected_complete=bool(label), synthetic=r["synthetic"],
                                     duration_ms=round(len(r["audio"])/16,1),
                                     audio_url=f"/api/v3/real-clips/{name}/audio"))
    meta.write_text(json.dumps(original+selected,indent=2), encoding="utf8")


def verify(path, add_demos=False):
    original, more, sha = load_panels(path)
    ids = {r["id"] for r in original}
    demos = json.loads((ARTIFACTS_DIR/"real_human_demos"/"demos_meta.json").read_text())
    old = {r["source_id"] for r in demos if not r["id"].startswith("panel_")}
    print("Original demos present",len(old & ids), "of",len(old),flush=True)
    if add_demos:
        balanced_demos(more,ids)
        restore_waveforms(original + more)
    engine = TurnSenseV3Engine()
    for name,rows in (("original",original),("replication",more)):
        preds=[]
        for r in rows:
            result=engine.predict_audio(r["audio"])
            preds.append(dict(id=r["id"], language=r["language"], label=r["label"],
                              synthetic=r["synthetic"], dataset=r["dataset"],
                              p=result["p_complete"], decision=result["ai_should_respond"],
                              net=result["p_neural"], tree=result["p_gbdt"],
                              silence=result["trailing_silence_ms"]))
            if len(preds)%50==0:
                print(name,len(preds),flush=True)
        y=np.array([r["label"] for r in preds])
        scores=np.array([r["p"] for r in preds])
        # Preserve full-precision decisions for a value rounded to the threshold.
        scores[(scores==THRESHOLD) & ~np.array([r["decision"] for r in preds])] = THRESHOLD-1e-8
        methods={"V3":scores,"Neural":np.array([r["net"] for r in preds]),
                 "GBDT":np.array([r["tree"] for r in preds]),
                 "Fixed 800 ms":np.array([int(r["silence"]>=800) for r in preds])}
        groups={k:np.array([r["language"]==k for r in preds]) for k in ("eng","hin","mar","ben")}
        groups["non_synthetic_tag"]=np.array([not r["synthetic"] for r in preds])
        report=dict(dataset=URL,sha256=sha, evaluation=name, device=str(engine.backbone.device),
                    n=len(y), threshold=THRESHOLD, synthetic_tags=sum(r["synthetic"] for r in preds),
                    languages=dict(Counter(r["language"] for r in preds)), original_demo_overlap=len(old & {r["id"] for r in rows}),
                    models=[_eval_row(k,y,a) for k,a in methods.items()],
                    slices={k:dict(n=int(mask.sum()),metrics=_eval_row(k,y[mask],scores[mask]))
                            for k,mask in groups.items() if len(set(y[mask]))==2},predictions=preds)
        print(report["models"][0],report["languages"],report["synthetic_tags"],flush=True)
        (BENCHMARKS_DIR/("verified_"+name+".json")).write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet",type=Path,help=URL)
    parser.add_argument("--add-demos",action="store_true")
    args=parser.parse_args()
    verify(args.parquet,args.add_demos)
