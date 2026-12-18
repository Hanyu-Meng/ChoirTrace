# PagCT, Post-VA and PawCT

These runners compare two historical checkpoints on the same 98 synthetic validation mixes as D2. None of the models was fine-tuned in these runs. The original training included YouChorale material and used different training budgets. These scores do not establish generalization to unseen real choirs.

| System | What is predicted | Pooled onset F1 ignoring voice | SATB onset macro F1 |
|---|---|---:|---:|
| PagCT | One merged note track | 54.90% | — |
| PagCT + Post-VA | The same notes, then BiLSTM voice assignment | 54.90% | 38.53% |
| PawCT base | Native four-part heads with presence gating | 12.87% | 10.57% |

Onsets match by pitch within 50 ms. The voice-aware score also requires the correct SATB family. The same Post-VA model labels [Dettato predictions](../dettato/). PagCT and PawCT both used iteration 299,999. The two JSON files preserve the configuration overrides and thresholds.

## Offline checks

Run from the repository root in the base project environment. The tests use synthetic events and stub inputs. They check voice order, preservation of unisons, native stream decoding, invalid notes, thresholds and digest validation.

```bash
CUDA_VISIBLE_DEVICES='' python -I -B experiments/legacy/test_legacy.py -v
```

## Reproducing the comparison with private inputs

The runners require the [authorized validation setup](../../REPRODUCE.md#3-private-training-inputs), the matching greedy D2 reference and compatible legacy code. Historical models, dependencies, datasets, weights and validation outputs are not bundled. Use a trusted local copy of the original transcriber's Python modules, including `config.yaml`, `inference.py` with `ChoralAMTTranscriber`, checkpoint and feature helpers, and their dependencies including Hydra and OmegaConf. For PagCT and Dettato, include `infer_midi_voice_assignment.py`, `train_midi_voice_assignment.py` and `evaluate_audio_midi_voice_assignment.py`. The supplied source directory contains executable Python. Review it before running.

| Environment variable | Local input |
|---|---|
| `CHOIRTRACE_LEGACY_SRC` | Absolute path to that reviewed module directory |
| `CHOIRTRACE_PAGCT` and `CHOIRTRACE_PAGCT_SHA256` | Absolute PagCT checkpoint path and trusted digest |
| `CHOIRTRACE_VA` and `CHOIRTRACE_VA_SHA256` | Absolute Post-VA checkpoint path and trusted digest |
| `CHOIRTRACE_PAWCT` and `CHOIRTRACE_PAWCT_SHA256` | Absolute PawCT checkpoint path and trusted digest |
| `CHOIRTRACE_D2_SHA256` | Previously recorded digest of `runs/d201/val_greedy/result.json` for validation |

Use each model's variables only when needed. The PagCT smoke check uses an artificial signal and assigned chord. The PawCT smoke check compares native and independently decoded tensors on two training excerpts and needs the verified archive. Use a fresh, private output directory per stage. The following CPU examples assume the project environment is ready and no decision lock has been created.

```bash
umask 077
export CUDA_VISIBLE_DEVICES=''
mkdir -m 700 runs/pagct-smoke01
python -I -B experiments/legacy/legacy_val.py pagct-smoke01 smoke cpu
mkdir -m 700 runs/pawct-smoke01
python -I -B experiments/legacy/pawct_val.py pawct-smoke01 smoke cpu
```

After reviewing each check, run one validation at a time. Both published evaluations ran on CPU with the [historical model configurations](https://huggingface.co/Hanyu-Meng/PawCT-PagCT/tree/main).

```bash
mkdir -m 700 runs/pagct-val01
CUDA_VISIBLE_DEVICES='' python -I -B experiments/legacy/legacy_val.py pagct-val01 val cpu
```

```bash
mkdir -m 700 runs/pawct-val01
CUDA_VISIBLE_DEVICES='' python -I -B experiments/legacy/pawct_val.py pawct-val01 val cpu
```

The runners check D2 work membership, durations, reference totals and exclusions. Keep the resulting `records.jsonl` and `result.json` private. Use the PagCT records for Dettato paired comparisons.
