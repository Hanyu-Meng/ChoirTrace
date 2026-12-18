# CT-Score v3 · Meter from the mixture

**68 of 130 works** had the right predicted meter in three-fold cross-validation within training. The majority baseline, always 4/4, got 61. Mean recall across six meters was 28.11%. The model identified only 2 of 13 works in 4/2. We keep [v1](../ct_score/) as the notation baseline. This study produces no MusicXML and has no validation or test endpoint.

## What the model sees

We intersected 151 structurally and symbolically eligible scores with 659 training recordings accepted for D2. The resulting 130 works span 6,131 bars. Requiring a cache for every window of the recording initially left only 29. Before fitting we checked the missing windows. All 551 windows containing a labeled note were cached. Each work had one uninterrupted span. The missing windows covered unlabeled leading or trailing audio.

We kept all 130 works and used training labels to identify the continuous active span. This crop is an experimental convenience. Deployment would require an audio-only alternative. We average up to 25 frames per second of frozen MERT-v2 mixture features, standardize using the training portion of each fold, apply a temporal convolutional network and pool the masked mean and standard deviation. The network sees no part labels or stems.

The 104,070-parameter head uses 64 channels, dilations 1, 2 and 4, and dropout 0.1. Each fold uses AdamW with learning rate 0.001 for 12 epochs, inverse square-root class weighting, gradient clipping at 1 and batch size 8. Fold assignment uses seed 6416 and stratifies by meter with one recording per work. Each fold initializes with 6416 plus its zero-based index.

| True meter | 2/4 | 3/4 | 4/4 | 2/2 | 3/2 | 4/2 |
|---|---:|---:|---:|---:|---:|---:|
| Correct / total | 0/1 | 3/10 | 38/61 | 25/41 | 0/4 | 2/13 |

The only 2/4 work has no class peer in its training partition. A single recording cannot establish generalization. See the [aggregate confusion matrix](../../docs/voices.json) under `scoreV3Train`, in the same row and column order as the table.

## Reproduction

Run `python -I -B -m unittest discover -s experiments/ct_score_v3` from the project root. The three synthetic CPU tests cover length masks, gradients and two updates. For authorized replication use the [private input protocol](../../REPRODUCE.md) and the original D2 and v1 training audits. First verify `SHA256SUMS` against the sources. Set these local environment variables to independently reviewed SHA-256 hex values.

| Variable | File |
|---|---|
| CT_CODE_SHA256 | This directory's SHA256SUMS |
| CT_SPLIT_SHA256 | manifests/final/splits.csv |
| CT_CACHE_AUDIT_SHA256 | audit.json in the training feature cache |
| CT_D2_AUDIT_SHA256 | runs/d201/audit.json |
| CT_TRAIN_RECORDS_SHA256 | runs/ct-score-train01/records.jsonl |
| CT_PREVIOUS_SHA256 | result.json of the preceding completed stage |

Run `CUDA_VISIBLE_DEVICES="" python -I -B experiments/ct_score_v3/ct_v3.py smoke` from the private project root. Review the output, set CT_PREVIOUS_SHA256 and replace `smoke` with `s30` to audit active spans. Check the inventory and update CT_PREVIOUS_SHA256 again before running `s31`. The portable runner combines the final activity rule with the audit and writes separate private output directories under `runs/ct-score-v3-active-*`. Keep all caches, per-work outputs and fitted parameters private.
