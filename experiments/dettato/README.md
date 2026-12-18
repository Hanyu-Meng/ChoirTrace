# Dettato with fixed SATB voice assignment

Does repairing detected notes improve the four voice parts? The frozen transcriber produces note events from the mixture. Evidence repair edits them. The same [Post-VA BiLSTM](../legacy/) assigns soprano, alto, tenor and bass to each version separately. The model sees the 24 kHz mix resampled to 16 kHz. There is no instrument grouping, drum detection or tuning correction.

The published run used 98 synthetic validation recordings from 97 works. Repair increased pooled, voice-blind onset F1 from 92.52% to 93.10%. After assignment, SATB macro onset F1 fell from **68.56% to 65.90%**. Post-VA was trained with real choir data, including YouChorale. This comparison is exploratory and cannot establish performance on unseen real choirs.

## Check the scoring rules

Run from the repository root in the base ChoirTrace environment. The tests use synthetic events and need no Dettato installation, credentials, data or checkpoints.

```bash
python -I -B experiments/dettato/test_det_eval.py -v
```

Voice-blind scoring preserves distinct unison references and merges predictions with equal pitch in the same 10 ms onset bin. Post-VA receives all valid predictions before merging. Voice-aware scoring merges within each SATB family. [Metrics](../../metrics.py) match onsets within 50 ms and optionally offsets within the greater of 50 ms or 20% of reference duration. Paired intervals resample whole works 2,000 times with seed 42.

## Run with authorized inputs

Use [the private input protocol](../../REPRODUCE.md#3-private-training-inputs) and the [legacy dependencies](../legacy/). The full run requires the original sealed validation split, D2 greedy validation JSON, PagCT + Post-VA validation JSONL and the same frozen Post-VA model. No private inputs, upstream source or weights are distributed here.

1. Use Python 3.10+ and the reviewed [Dettato 2.0.1 wheel](https://pypi.org/project/dettato/2.0.1/) with its dependencies. The runner verifies the installed Python sources.
2. Under `DETTATO_WEIGHTS`, place `config.json` and `model.safetensors` from [the transcriber](https://huggingface.co/kobimusic/dettato/tree/a0d1e354d282c4ed458b83b287065587979b053e) in `dettato/` and from [the repairer](https://huggingface.co/kobimusic/dettato-evidence/tree/5633f28ee330a48bc31bdd3f9f98bb1a71206141) in `dettato-evidence/`. The runner checks their digests before model loading.
3. Set `CHOIRTRACE_LEGACY_SRC` to the absolute directory of reviewed legacy modules, `CHOIRTRACE_VA` to the Post-VA checkpoint and `CHOIRTRACE_VA_SHA256` to its trusted digest. Use the same frozen checkpoint as the PagCT comparison. Keep the files outside tracked paths.
4. Run the offline CPU smoke check and confirm `SMOKE_OK`. This step uses the frozen models with a generated chord.

```bash
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES='' python -I -B experiments/dettato/det_eval.py smoke --run dettato-smoke01
```

Set `D2_RESULT` and `PAGCT_RECORDS` to the two validation file paths and supply the previously recorded SHA-256 values. Start validation on the designated idle GPU before the project decision freeze. The repository's single-GPU lock and RTX 5090 memory checks apply.

```bash
python -I -B experiments/dettato/det_eval.py val --run dettato-val01 \
  --d2 "$D2_RESULT" --d2-sha256 "$D2_SHA256" \
  --pagct "$PAGCT_RECORDS" --pagct-sha256 "$PAGCT_SHA256"
```

Validation requires a fresh run name. The runner checks work membership, durations, reference counts and exclusions against D2 and computes paired comparisons with both baselines. Keep the generated `runs/<run>/records.jsonl` and `result.json` private. The code accepts only the synthetic validation fold.
