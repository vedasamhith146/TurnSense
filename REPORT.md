# TurnSense | Recorded-clip verification

The deployed path processes the final eight seconds at 16 kHz. It pools the frozen Whisper Tiny encoder over the utterance and its last 1.5 seconds, concatenating two 384-dimensional vectors. It also extracts 18 acoustic features. Neural fusion and boosted trees contribute 60% and 40% of the score respectively. Logistic calibration maps the blended logit to a probability. The original training used 750 fitting, 150 validation and 100 calibration clips. This upgrade reused the trained weights. Threshold 0.50, the acoustic extractor and the calibration formula are now shared across benchmark and app.

## Run results

Pipecat Smart Turn Data v3.2 test shard 0 contains the original sample. The selector takes the first 150 eligible examples of each class, then shuffles with seed 42. Replication excludes those IDs and repeats the selection with no refit or tuning. Each record goes through the deployed inference method. The JSON reports in artifacts/benchmarks retain the IDs, decisions, rounded probabilities, source digest and metrics.

| Subset | Total | Synthetic tag | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Original | 300 | 160 | 82.62% | 0.9058 |
| Next disjoint sample | 300 | 156 | 81.33% | 0.8959 |
| Pooled | 600 | 316 | 81.98% | 0.9009 |

The pooled sample has 420 English, 64 Hindi, 68 Bengali and 48 Marathi clips. 491 of 600 decisions matched the labels. There were 57 early responses and 52 misses. The neural head alone scored 82.82% F1 and 0.8933 AUC. The ensemble improved ranking but did not maximize F1 at 0.50. The 284 clips without a synthetic tag had 88.59% F1. A missing flag does not establish a verified human speaker.

## What failed

Only one original demo out of six matched at 0.50. Five examples were unfinished. The new panel uses the first two IDs per language and class after lexicographic sorting of replication examples, chosen before inference. It matched 12 of 16. Both sets remain visible. These clips are part of the 600 and do not constitute extra tests. Review individual outcomes in v3_replay.json.

Neither set proves speaker-disjointness, code-switch robustness or live call performance. Distinct IDs may share speakers or sources. The microphone test replays PCM through the WebSocket. Test longer, consented live conversations on target hardware before deploying.
