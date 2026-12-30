# TurnSense

**Should a voice assistant answer now, or give the speaker another second?**

Try saying “I need a ticket from Delhi to…” and pause. Then finish with “Mumbai, tomorrow morning.” A silence timer hears two pauses. TurnSense lets you inspect what the timing, intonation and speech representation contribute to the decision.

[Start the demo](#start-the-demo) · [Evaluation report](REPORT.md) · [Predictions](artifacts/benchmarks) · [Model](turnsense/v3/whisper_backbone.py)

## Start the demo

Use Python 3.13 in an activated virtual environment. The repository includes the trained classifiers. The first Whisper run needs access to [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) or a populated Hugging Face cache.

```sh
git clone https://github.com/vedasamhith146/TurnSense.git
cd TurnSense
python -m pip install -r requirements.txt
python -m uvicorn turnsense.server.app:app --host 127.0.0.1 --port 8095
```

Open [TurnSense](http://127.0.0.1:8095). Choose a generated scenario to see a decision timeline without a microphone. Then start **Live Microphone**, try the sentence above and press **Check last 8 s** during each pause. Reset between trials to clear the buffer.

You can also upload a mono or stereo PCM WAV, 8 or 16 bit, up to 60 seconds and 12 MB. Use non-sensitive samples. Browser speech recognition may contact the browser provider and local telemetry can retain transcripts.

## Two different timing budgets

| Path | What happens | Measured p95 |
| --- | --- | ---: |
| [Streaming V2](turnsense/models/fusion_engine.py) | A WebSocket receives 30 ms PCM frames at 16 kHz. Acoustic cues and available transcript features produce live decisions. | 13.1 ms per round trip, 4,009 frames |
| [On-demand V3](turnsense/v3/engine_v3.py) | A snapshot of up to eight seconds runs through Whisper Tiny and two prediction heads. It leaves the ongoing stream unchanged. | 278.7 ms per snapshot, 22 requests |

Warm local measurements on a Ryzen 7 8845HS and RTX 4050 Laptop GPU. [Timing samples in milliseconds](artifacts/benchmarks/latency_ms.json) exclude the time spent gathering speech. The snapshot sample is small. Neither figure measures the time until a downstream voice agent speaks.

### How V3 makes a decision

The frozen Whisper Tiny encoder produces 384 features per step. Mean pooling over the clip and over the final 1.5 seconds yields **two 384-dimensional vectors**. Concatenation retains information about how the utterance ends.

A gated network combines that 768-dimensional representation with 18 acoustic features. The [shared policy](turnsense/v3/policy.py) blends the neural and boosted-tree probabilities at 60/40, calibrates the logit and uses a 0.50 threshold. Training used 750 examples for fitting, 150 for validation and 100 for calibration.

## What happens when the model gets it wrong?

![At the evaluated threshold the ensemble produces 57 early replies and 52 missed endings. The neural model alone produces 82 early replies and 30 misses.](docs/errors.svg)

On **600 balanced clips** from [Pipecat Smart Turn v3.2](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test), the ensemble made 25 fewer premature responses than the neural head alone, at the cost of 22 more missed endings. Whether that trade is worthwhile depends on the cost of interrupting the speaker.

| Recorded-clip method | F1 | ROC-AUC |
| --- | ---: | ---: |
| Fixed 800 ms silence | 42.06% | 0.5317 |
| Boosted trees | 80.71% | 0.8895 |
| Gated neural network | **82.82%** | 0.8933 |
| Calibrated ensemble | 81.98% | **0.9009** |

These are **V3 clip results**. The [first 300 clips](artifacts/benchmarks/verified_original.json) and [next 300](artifacts/benchmarks/verified_replication.json) have disjoint IDs from the same shard. There are 420 English, 64 Hindi, 68 Bengali and 48 Marathi clips. The dataset tags 316 as synthetic. The test does not establish speaker independence or live call performance.

## Reproduce the checks

```sh
python scripts/results.py
python -m pytest -q
```

The first command needs only the standard library. It recalculates F1, ROC-AUC, error counts and p95 from the saved data. The tests exercise PCM streaming, WAV uploads, snapshot consistency and evaluation splits.

### Optional audio panel and full evaluation

Recordings are excluded from Git. Download the [first test shard](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test/resolve/main/data/train-00000-of-00010.parquet) as `test0.parquet` in the repository. The loader checks its SHA-256. Run the first command and reload the page to enable 22 examples.

```sh
python -m turnsense.v3.restore_demos test0.parquet
python -m turnsense.v3.replay
python -m turnsense.v3.verify test0.parquet
```

Replay scores the example panel. Verification runs the deployed predictor on all 600 clips and replaces both reports. The example clips overlap the evaluation. See [failure cases](REPORT.md#what-failed) before interpreting the demo. To retrain from the public streams, run `python -m turnsense.v3.train_and_eval_v3` in a separate checkout, then repeat verification with `--add-demos`.
