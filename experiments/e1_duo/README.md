# E1 paired training

This supervisor measures whether running two controls together saves GPU time. Each command executes one stage. Two training processes share the project lock and read an existing feature cache. Evaluation and the final D2 unmasked control run separately.

## CPU checks

From the repository root on a POSIX system with Python 3.11, run

```bash
CUDA_VISIBLE_DEVICES="" python -I -B experiments/e1_duo/test_e1.py -v
```

These synthetic tests use the standard library, temporary files, simulated GPU readings and subprocesses. They test schedule matching, the memory reserve, file locks, timing and failure handling. They provide no measurement of CUDA speed.

## What the GPU stages require

- Follow the [private training guide](../../REPRODUCE.md#3-private-training-inputs) first. Both weights, the verified archive, sealed split and earlier checkpoints must already be available locally. This release contains no training data, run logs, machine configuration or model files.
- Use a dedicated Linux host, an unprivileged user, a private checkout, at least 50 GiB of free disk, a working `flock` and one idle RTX 5090. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0` and `HF_HUB_OFFLINE=1`. Verify GPU processes, sessions, available memory and prior outputs before every stage. The public guard rejects all unrelated GPU processes. It replaces deployment-specific host and service checks with explicit project and host bindings and exclusive GPU access.
- Use the same checkout for all reference runs. The source fingerprints of code in another checkout can differ. Keep the original cohort sizes of 792 training IDs, 732 training QA entries and 659 fully annotated songs with 15,056 C/D clips. The limited index must have 5 songs and 138 clips. Cache all scheduled training features in serial first. Missing, modified or redirected entries prevent approval.
- Supply six independently reviewed SHA-256 values as lowercase hexadecimal environment variables. Treat them as fixed across all stages. The two embedded digests in `e1.py` cover only this directory's public guard and memory rules.

| Variable | Reference |
|---|---|
| `CHOIRTRACE_E1_SPLIT` | `manifests/final/splits.csv` |
| `CHOIRTRACE_E1_SUMMARY` | `manifests/final/summary.json` |
| `CHOIRTRACE_E1_AUDIT` | `audit.json` in the cache returned by `crops.cache_root(protocol())` |
| `CHOIRTRACE_E1_CLIPS` | Shared `clip_sha` value from the full C2 and D2 aligned configurations |
| `CHOIRTRACE_E1_C2` | `runs/c201/latest.pt` |
| `CHOIRTRACE_E1_D2` | `runs/d201/latest.pt` |

Use seed 6416 throughout, with `d2.train` defaults for learning rate and auxiliary weight. Each family needs its original aligned references. For C2 these are `c2smoke01` (2 steps, accumulation 1), `c2smoke101` (20 steps, accumulation 2), `c2smoke301` (100 steps, accumulation 2 if used) and `c201` (2,000 steps, accumulation 2). Substitute the `d2` prefix for D2. Smoke runs use `--limit 8`. Complete and inspect the preceding C2 mixture, shifted and anonymous controls before pair one. Pair two requires both earlier full fits.

## One stage at a time

Use a wrapper that records the actual exit status and captures both output streams. Keep all output private. An example Bash function follows.

```bash
choirtrace_stage() (
    umask 077
    set -C
    [[ "$1" =~ ^[a-z0-9-]+$ && -d runs && ! -L runs ]] || exit 2
    folder="runs/$1"
    shift
    mkdir "$folder" || exit 2
    code=0
    "$@" >"$folder/stage.log" 2>&1 || code=$?
    printf '%s\n' "$code" >"$folder/stage.exit" || exit 2
    exit "$code"
)
```

Record ordinary training under `job-RUN`, including `job-c2anonymous01`. Run a two-step training pilot for each control, review it, then run its training-only diagnostic under `diag-RUN`. For example, the first pilot uses

```bash
choirtrace_stage job-c2smoke701 python -B -m d2.train --run c2smoke701 \
    --arm C2 --control unmasked --seed 6416 --steps 2 --limit 8 --accum 1
```

After checking the exit, configuration, steps and checkpoint, decode its first training prefix and a synthetic signal.

```bash
choirtrace_stage diag-c2smoke701 python -I -B experiments/e1_duo/diagnose.py pilot c2unmasked
```

Inspect empty output, missing ends, very short notes and voice concentration. For flagged runs also do a separate 100-step pilot with accumulation 2 and use `diagnose.py long ARM` for training coverage. The two pilot suffixes are `01` and `02` after each prefix below. The timing runs use `03` and `04`.

| Pair | Control | Pilot prefix | Full run |
|---|---|---|---|
| 1 | C2 unmasked | c2smoke7 | c2unmasked01 |
| 1 | D2 mixture | d2smoke4 | d2mixture01 |
| 2 | D2 shifted | d2smoke5 | d2shifted01 |
| 2 | D2 anonymous | d2smoke6 | d2anonymous01 |

Check a stage with `--preview` before running it. This acquires the lock and checks inputs without launching a training process or consuming a run ID.

```bash
python -I -B experiments/e1_duo/e1.py solo c2unmasked --preview
```

For an admitted stage, use the matching wrapper name. Replace both occurrences of the stage and lead for each subsequent command.

```bash
choirtrace_stage op-e1-solo-c2unmasked python -I -B -u experiments/e1_duo/e1.py solo c2unmasked
```

| Stage | Pair 1 argument | Pair 2 argument |
|---|---|---|
| First solo timing | `solo c2unmasked` | `solo d2shifted` |
| Second solo timing | `solo d2mixture` | `solo d2anonymous` |
| Paired timing | `trial c2unmasked` | `trial d2shifted` |
| Full fits | `main c2unmasked` | `main d2shifted` |

## Interpreting the results

The timed span runs from the first optimizer's start through the last optimizer's exit, including synchronization. Compare 20 updates per control with the sum of two warm solo timings. Report `launch_to_exit` separately. The main pair requires real overlap, at least 5% time saved, clean exits and at least 4 GiB free at every memory sample. Each launch requires at least 16 GiB free. A short timing result does not establish the full training speedup.

Check `runs/e1-duo/STAGE-LEAD/complete.json`, child logs and exits, the wrapper exit and each run's checkpoint. Review the 4,000 draws per full fit against the aligned reference, including training membership, crop order, tokens, learning rates, finite gradients and matching first event loss. The controller checks inputs and initial loss without requiring identical final weights. Preserve failed attempts and investigate any missing record or `review.json`. If a timing or memory check fails, continue only with separately reviewed serial training for unused IDs. No sibling process is killed or retried.
