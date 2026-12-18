# CT-Score v2

CT-Score v2 takes the same frozen D2 greedy SATB events as [v1](../ct_score/README.md) and predicts four-part MusicXML. A 4/2 bar spans eight quarter notes. At the same quarter-note tempo, forcing 4/4 would split it into two bars. V2 considers six signatures (2/2, 3/2, 4/2, 2/4, 3/4, 4/4) at half, original and double the initial pulse. Each candidate has its own bar spacing and pickup. A single tempo and meter still apply throughout a recording. Identical bar lengths such as 2/2 and 4/4 can remain ambiguous.

## Synthetic checks

From the repository root on a Unix host with Python 3.11, NumPy, Mido and scikit-learn, run

```bash
CUDA_VISIBLE_DEVICES="" python -I -B experiments/ct_score_v2/run_tests.py
```

These checks use synthetic notes and temporary files only. A music21 readback check can skip here. The registered smoke stage requires it to pass. The two sibling directories each contain a SHA256SUMS file covering their Python code.

## Registered validation

Use the private project, host configuration, verified archive and sealed split described in [REPRODUCE.md](../../REPRODUCE.md#3-private-training-inputs). Complete both stages of the public [v1 runner](../ct_score/README.md) first. Pin the following inputs to independently reviewed lowercase SHA-256 values.

| Shell variable | Input |
| --- | --- |
| `SPLIT_SHA256` | `manifests/final/splits.csv` |
| `V1_TRAIN_SHA256` | `runs/ct-score-train01/result.json` |
| `D2_SHA256` | `runs/d201/val_greedy/result.json` |
| `V1_VAL_SHA256` | `runs/ct-score-val01/result.json` |
| `V1_EXPORTS_SHA256` | `runs/ct-score-val01/exports.json` |

Run one stage at a time. Review each successful stage's `runs/ct-score-v2-<stage>01/result.json` and set `SMOKE_SHA256`, `TRAIN_SHA256` and `EXPORT_SHA256` respectively to its printed digest before continuing.

```bash
export CUDA_VISIBLE_DEVICES=""
runner=experiments/ct_score_v2/ct_v2.py
python -I -B "$runner" smoke --split-sha256 "$SPLIT_SHA256"

python -I -B "$runner" train --split-sha256 "$SPLIT_SHA256" \
  --previous-sha256 "$SMOKE_SHA256" --v1-train-sha256 "$V1_TRAIN_SHA256"

python -I -B "$runner" export --split-sha256 "$SPLIT_SHA256" \
  --previous-sha256 "$TRAIN_SHA256" --d2-sha256 "$D2_SHA256"

python -I -B "$runner" score --split-sha256 "$SPLIT_SHA256" \
  --previous-sha256 "$EXPORT_SHA256" --v1-val-sha256 "$V1_VAL_SHA256" \
  --v1-exports-sha256 "$V1_EXPORTS_SHA256"
```

Each CPU stage takes the project lock, refuses to overwrite a run and stops if the final decision exists. There is no test-fold command. Keep the archive, individual records, XML, fitted tables and local receipts private.

## Interpretation

- **Train** fits a 128-tree ExtraTrees classifier with maximum depth 13 and seed 6416. Only the 151 eligible training scores out of 792 contribute MIDI examples. Four-fold cross-validation groups each clean and three perturbed versions by work to select the pulse penalty. This measures calibration on simulated events.
- **Export** uses only predicted events from aligned D2 greedy at 2,000 steps with seed 6416. It exports and rereads 98 estimates on a sixteenth-note grid before scoring. D2 weights and seconds-based MIDI predictions stay fixed.
- **Score** pairs the same 19 eligible validation works, checks the v1 counts and treats failed exports as empty estimates. The report shows exact meter accuracy, mean absolute bar-count error, onset F1 and strict F1. Onset requires the same SATB family, pitch, bar and position. Strict adds tied duration. Macro F1 averages voice F1 after pooling matched counts by voice. These written-score metrics are separate from MIDI F1.
- **Uncertainty** uses 2,000 paired bootstrap resamples of whole works. Deltas are v2 minus v1, so lower bar-count error is better. The 95% percentile intervals are exploratory on this small validation subset. The comparison includes the meter, pickup and serialization changes together.
