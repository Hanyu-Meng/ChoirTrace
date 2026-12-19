# ChoirTrace

**Which voice sang each note?** ChoirTrace transcribes a mixed choir recording into notes with a part label, MIDI pitch, onset and release. We study whether listening to isolated vocal parts during training helps a model assign notes to the right voice at inference.

[**Open the research dashboard ↗**](https://hanyu-meng.github.io/ChoirTrace/) · [中文说明](README.zh-CN.md) · [Experiment archive](experiments/) · [Reproduction guide](REPRODUCE.md)

## Validation at a glance

| Task | Evaluation set | Result |
|---|---|---|
| Voice-labeled notes | 98 synthetic mixes | D2 leads the eight study arms at **57.93%** onset macro F1. [Dettato + Post-VA](experiments/dettato/) scored **68.56%** without repair and **65.90%** with repair. |
| Four-part notation | 19 eligible works from those mixes | [CT-Score v1](experiments/ct_score/) reached **40.05%** macro F1 for part, pitch, bar and beat, or **33.45%** including written duration. |
| Meter and tempo calibration | Same 19 works and frozen D2 notes | [CT-Score v2](experiments/ct_score_v2/) identified **9/19** meters versus **8/19** for v1. Strict F1 fell to **31.76%** and both missed all three 4/2 works. We retain v1 as the baseline. |
| Real choir recordings | 40 YouChorale recordings | A1 leads the eight study arms at **6.49%**. D2 scored **4.54%**. |

The [results page](https://hanyu-meng.github.io/ChoirTrace/#results) separates the matched study from exploratory baselines. Post-VA learned from real choirs. Training data and budgets differ. The notation baseline converts D2 events to MusicXML with rules. It exported all 98 scores but evaluated only works passing predeclared reference checks.

The [v3 meter probe](experiments/ct_score_v3/) identified 68 of 130 training works in three-fold cross-validation, including 2 of 13 in 4/2. The [v4 joint objective](experiments/ct_score_v4/) has passed synthetic gradient checks. Joint training on recordings awaits verified timing supervision.

### [How much training data can support notation?](https://hanyu-meng.github.io/ChoirTrace/#recovery)

Of 792 training recordings, **689** have verified notes and bar positions throughout the score. The other **103** retain partial labels. Audio checks identified 591 whole recordings and 38 with usable passages for further alignment. The [interactive diagram](https://hanyu-meng.github.io/ChoirTrace/#recovery) also shows why correcting the meter in MIDI copies for 11 works changes the bar lines while preserving the sound. These data checks leave the published validation results unchanged.

### A failure worth studying

In a 30-second synthetic check, the model found all four pitches of the opening chord within 30 ms. It assigned **all four to alto A2**.

| MIDI pitch | 67 | 60 | 57 | 48 |
|---|---:|---:|---:|---:|
| Reference part | S1 | A1 | T1 | B1 |
| Predicted part | A2 | A2 | A2 | A2 |

Across the full signal, the initial D2 model emitted **1,061 notes for 60 reference notes**. The median predicted duration was 30 ms. These [archived predictions](experiments/d2/standard.json) come from synthesized tones before choral fine-tuning. They diagnose a failure of note detection and part assignment. No real-recording benchmark score is implied.

The [dashboard](https://hanyu-meng.github.io/ChoirTrace/#results) lets you inspect the piano roll, isolate SATB families, listen to the reference pitches and compare windows. It separates this fixed diagnostic from actual training and validation. The last published status is in [progress.json](docs/progress.json).

## Research question

Given the same mixtures and part-labeled MIDI, does adding a masked, part-conditioned prediction task improve attribution on real choirs?

```mermaid
flowchart LR
  X[Choir mix] --> M[Mel frames]
  X --> E[Frozen MERT-v2]
  E --> R[Zero-initialized adapter · D only]
  R --> F[Audio prefix]
  M --> F
  F --> B[MuScriptor + LoRA]
  B --> O[Part, pitch, onset, release]
  X --> W[Mask waveform before Mel]
  W --> S[Shared backbone]
  S --> P[Part and time queries]
  H[Aligned solo stem] --> T[Frozen MERT-v2]
  P --> L[Masked cosine loss]
  T --> L
```

The diagram shows the C/D models. The masked branch receives neither clean MERT mixture features nor reference events. At inference, only the mixture is available. A causal decoder tracks ties by **part and pitch**, so two parts singing the same note can survive a window boundary. The model is offline because it can use future audio within a context window.

| Family | Transcription path | Supervised | With aligned stem prediction |
|---|---|---|---|
| A | MERT-v2 + TCN + FiLM | A1 | A2 |
| B | MERT-v2 + local Conformer + FiLM | B1 | B2 |
| C | MuScriptor-small + part tokens | C1 | C2 |
| D | MuScriptor-small + MERT-v2 mixture adapter | D1 | D2 |

**C2 − C1** is the primary contrast. **D2 − D1** checks whether the effect persists with additional mixture context. **D2 − C2** changes inference cost and context length. We report both. Family identifiers such as A2 are separate from musical part names such as alto 2.

## Try it without weights or recordings

Use Python 3.11 from the repository root. The first command verifies checksums and recomputes the diagnostic counts using the standard library. The second serves the dashboard locally.

```bash
python3 -B experiments/replay.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [localhost:8000](http://127.0.0.1:8000/). See [REPRODUCE.md](REPRODUCE.md) for the environment, model checks, pilot commands, data gates and publishing format.

## Study design

- **Synthetic collection** — 1,000 source IDs, grouped by work. The final split has 792 training, 101 validation, 100 held-out and 7 excluded. Three validation recordings failed label checks, leaving 98 recordings of 97 works.
- **Real-recording validation** — the [YouChorale protocol](protocols/) uses 40 recordings of 24 works after internal selection. The other 39 recordings are reserved. Internal held-out testing requires a frozen decision.
- **Scoring** — collapse 12 named parts into S/A/T/B families. Match pitch and family within 50 ms of onset. Report macro onset F1, offset-aware F1, activity F1, voice-agnostic F1, real-time factor and peak memory. For common unambiguous detections compare voice confusions and coverage. For unisons compare the set of active families.

## Code map

| Area | Entry points |
|---|---|
| Work grouping, annotation QA and caching | [split.py](split.py), [protocol.py](protocol.py), [dataset.py](dataset.py), [alignment.py](alignment.py), [crops.py](crops.py) |
| Parallel models | [model.py](model.py), [Conformer](variants/conformer/), [train.py](train.py), [evaluate.py](evaluate.py) |
| Autoregressive models | [backbone](d2/backbone.py), [conditioning](d2/bridge.py), [model](d2/model.py), [training](d2/train.py), [decoder](d2/inference.py) |
| Metrics and comparisons | [metrics.py](metrics.py), [attribution](d2/attribution.py), [paired bootstrap](uncertainty.py), [final lock](d2/final.py) |
| Note and notation baselines | [PagCT / PawCT + shared voice assignment](experiments/legacy/), [Dettato](experiments/dettato/), [MusicXML and CT-Score](experiments/ct_score/) |
| Paired control timing | [E1 supervisor and diagnostics](experiments/e1_duo/) |
| Evidence and visualization | [replay](experiments/replay.py), [aggregate exporter](tools/export_runs.py), [dashboard](docs/) |

## Models and related work

The implementation uses [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) and the [MuScriptor-small checkpoint](https://huggingface.co/MuScriptor/muscriptor-small). The local PyTorch transcription path follows the [pinned MuScriptor interface](https://github.com/muscriptor/muscriptor/tree/2d8f3289cd65b743fb2aee9ce78131214a744ca4), with a choral vocabulary, event-order constraints and adapted conditioning. Exact numerical parity with upstream inference has not been established. The study builds on [PawCT](https://arxiv.org/abs/2610.09861), [Stem-JEPA](https://arxiv.org/abs/2408.02514) and [YouChorale](https://github.com/ella-granger/YouChorale).

Model weights, private audio, training labels, raw run logs and machine-specific orchestration stay outside the repository. Obtain access to each resource from its provider under its own terms.
