# ChoirTrace experiments

| Question | Code and checks |
|---|---|
| How well do historical transcribers assign SATB notes? | [PagCT, Post-VA and PawCT](legacy/) |
| Does repairing notes improve voice assignment? | [Dettato comparison](dettato/) |
| Can predicted notes recover bar, beat and written duration? | [CT-Score v1](ct_score/) |
| Do more meter and tempo choices improve bar placement? | [CT-Score v2 paired comparison](ct_score_v2/) |
| Can the mix predict the meter? | [CT-Score v3 training-only probe](ct_score_v3/) |
| How do we mask unreliable alignment targets? | [CT-Score v4 joint loss prototype](ct_score_v4/) |
| Do concurrent controls finish faster? | [E1 timing, diagnostics and supervision](e1_duo/) |

See the [validation results](https://hanyu-meng.github.io/ChoirTrace/#results) for aggregate scores. The archived examples below precede fine-tuning.

## Synthetic diagnostics before fine-tuning

**The unadapted D2 model emitted 1,061 notes for 60 input notes.** All six windows ended normally. This failure shows why a valid event stream alone cannot establish transcription quality.

These CPU checks used a [30-second fixture](../variants/conformer/probe.py) of four simultaneous synthetic voices, each playing fifteen two-second notes. They used zero songs and zero optimizer updates. Choral fine-tuning, validation on real recordings and held-out testing were still pending at this snapshot.

## Inspect the evidence

Run this command from the repository root with Python 3. It uses only the standard library and reads the archived files.

```bash
python3 -B experiments/replay.py
```

The script checks [SHA-256 digests](SHA256SUMS), counts decoded notes by part and onset window, and recomputes durations from each prediction tuple `[part, MIDI pitch, onset seconds, offset seconds]`.

| D2 decoding budget per 5 s | Notes | Missing end tokens | Median duration | Notes ≤ 50 ms |
|---|---:|---:|---:|---:|
| [2,000 tokens](d2/standard.json) | 1,061 | 0 | 30 ms | 895 |
| [256 tokens](d2/sequence.json) | 168 | 1 | 2,840 ms | 77 |

The first chord contained MIDI pitches 48, 57, 60 and 67 in B1, T1, A1 and S1 respectively. D2 detected all four at 30 ms and assigned every pitch to A2. At the standard budget, 849 predictions began in just two windows, 5–10 s and 25–30 s. The shorter budget truncated the second window. Predicted ties feed subsequent windows, so the lower note count cannot establish an improvement.

## What changed during debugging

1. The [random backbone](d2/history/random.json) exercised tensor shapes and gradients before pretrained weights were available.
2. With pretrained weights and [recomputed Mel buffers](d2/history/analytic.json), the first allowed token ended the sequence. A [generic voice hint](d2/history/hint.json) did not change this outcome. Using the stored checkpoint buffers changed the first selection to a time shift.
3. The [static vocabulary](d2/history/static.json) still yielded 119 invalid events and zero notes in a short decode. With the [event grammar](../d2/grammar.py), the [first five seconds](d2/cache.json) yielded eight notes and a clean end token. The diagnostics used different token budgets. The earlier JSON files document failures in superseded code.
4. The [full D2 probe](d2/probe.json) found finite gradients and a nonzero auxiliary gradient into the shared low-rank adapter. The mixture projection starts at zero. D1 and D2 had identical initial logits on a shared prefix. All eight tested greedy choices matched between cached and full local decoding. This comparison covers the local implementation only.

## Controls and tests

The [parallel decoder summary](parallel.json) records four forward and backward checks. A1/A2 use a TCN and B1/B2 use a local Conformer. In each pair the second model includes the stem prediction objective. All produced an onset tensor of shape `[1, 3000, 12, 88]`. Timings exclude feature extraction and event decoding.

The C1/C2 comparison tests whether aligned stem supervision improves voice attribution with MuScriptor. D1/D2 repeat the comparison with a MERT mixture adapter. Follow-up controls substitute the mixture, shift the stem in time, hide the voice ID or remove masking.

The original offline suite passed 129 tests. Run the current suite with `python3 -B -m unittest discover -q` in the project environment. Some tests use small simulated update steps, independently of these diagnostics.

## Optional CPU reruns

The original environment used Python 3.11.9, PyTorch 2.10.0, NumPy 2.2.6, SciPy 1.14.0, Transformers 5.26.0, SoundFile 0.13.1, safetensors 0.8.0 and Mido 1.3.3. Runs used two CPU threads and seed 6416. The FP32 decoder used MERT features rounded through FP16. Greedy event streams can diverge across numerical backends.

Use authorized local snapshots only. The [MERT loader](../frontend.py) verifies the files in `mert/` against [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong/tree/ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683). Review the pinned Python files before running them. The [MuScriptor check](../d2/train.py) requires the private `muscriptor/model.safetensors` and matching `receipt.json` for [MuScriptor-small](https://huggingface.co/MuScriptor/muscriptor-small/tree/8c127f603b807520fa465c838e9bfee8a91ada4e). Each command prints fresh JSON and leaves this archive unchanged.

```bash
# MuScriptor only
python3 -B experiments/replay.py --run cache
# MERT only
python3 -B experiments/replay.py --run parallel
# Both models
python3 -B experiments/replay.py --run probe
python3 -B experiments/replay.py --run standard
python3 -B experiments/replay.py --run sequence
```
