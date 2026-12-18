# Reproduction guide

Run commands from the repository root. This release includes the research code, the public validation protocol, synthetic predictions and the dashboard. Machine-specific host checks in the deployment are configured through environment variables in this copy. Training is tied to the verified private collection. Use the replay below to inspect the results without that collection.

## 1. Inspect the fixed diagnostic

```bash
python3 -B experiments/replay.py
python3 -B tools/build_roll.py
python3 -B -m unittest discover -s tools -q
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

The first command verifies [archived checksums](experiments/SHA256SUMS) and recomputes counts from saved, synthetic predictions. The second rebuilds the chart inputs in [roll.json](docs/roll.json). The browser plays a synthesized preview of the reference pitches. It loads no recordings. The last command serves the [dashboard locally](http://127.0.0.1:8000/).

## 2. Check the model code

Use a separate Python 3.11 environment. Select a PyTorch build appropriate to your platform. [requirements.txt](requirements.txt) lists the project dependencies. The original inference environment is recorded in the [experiment archive](experiments/README.md). FFmpeg and ffprobe are needed for the external recording loader.

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=2 python -B -m unittest discover -q
```

Unit tests use simulated inputs. Running a fresh pretrained probe also requires local snapshots from the providers. Review model code before use. The publisher does not distribute weights.

| Snapshot | Required local files |
|---|---|
| [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong/tree/ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683) | Place the four files listed in [frontend.HASHES](frontend.py) under `mert/`. The loader verifies hashes before importing the model. |
| [MuScriptor-small](https://huggingface.co/MuScriptor/muscriptor-small/tree/8c127f603b807520fa465c838e9bfee8a91ada4e) | Obtain access from the model provider. Place the pinned `model.safetensors` and its local verification record in `muscriptor/`. |

Use a private directory owned by the running user (0700) and a private checkpoint (0600). The following snippet writes the MuScriptor receipt only after verifying the file against the pinned digest. An existing receipt is checked by the loader.

```bash
umask 077
python -B - <<'PY'
import json
from d2 import backbone
from d2.train import WEIGHTS, check_weights
from frontend import checksum
from protocol import private
p = WEIGHTS
if not (private(p.parent) and p.is_file() and not p.is_symlink()
        and p.stat().st_size == 411888600 and checksum(p) == backbone.SHA):
    raise SystemExit("Check checkpoint, directory permissions and revision")
receipt = p.parent / "receipt.json"
if not receipt.exists():
    with receipt.open("x") as stream:
        json.dump(dict(name="MuScriptor/muscriptor-small", revision=backbone.REV,
                       bytes=p.stat().st_size, sha256=backbone.SHA), stream)
check_weights()
PY
CUDA_VISIBLE_DEVICES='' python -B experiments/replay.py --run probe
CUDA_VISIBLE_DEVICES='' python -B experiments/replay.py --run standard
```

The probe checks the adapter, freezing and gradients. The standard diagnostic runs free decoding on the 30-second mixture. Neither performs an optimizer update. The model uses the saved analysis window and Mel filters. Recreating those buffers from analytic values changed the token choice on low-energy tones. [Earlier failures](experiments/d2/history/) are retained for comparison.

## 3. Private training inputs

The GPU entry points use Linux, one RTX 5090, a local file lock, at least 16 GiB free at launch, and a process allocator limit of at most 12 GiB. Inspect existing workloads and avoid concurrent runs. These deployment guards are preserved.

```bash
umask 077
export CHOIRTRACE_ROOT="$(pwd -P)"
export CHOIRTRACE_HOST="$(hostname -s)"
export CHOIRTRACE_DATA="/absolute/path/to/verified-archive-directory"
export CHOIRTRACE_YOUCHORALE="/absolute/path/to/authorized-validation-directory"
export HF_HUB_OFFLINE=1
```

Replace the two example paths. Both the working directory and archive directory must be real, distinct, owner-only directories (0700). The protected archive stays outside the Git checkout. Use fresh run IDs and keep any cache or credentials outside tracked paths.

- The original archive contains 1,000 source IDs, 18,005 files and 5,087 MP3s. Each ID includes a mix, individual parts and symbolic annotations. The [dataset loader](dataset.py) verifies the mapping.
- The source ingest process provides `organized_mp3_200.zip`, its `.sha256` sidecar, the `files.json` member manifest and a `verified.json` receipt after archive and member verification. [protocol.py](protocol.py) specifies and checks the receipt, file identity and final work-disjoint manifest. A partial ZIP or an unverified copy cannot be used.
- The [external protocol](protocols/) describes the permitted 40-recording validation subset, the public repertoire list and reference normalization. The collection, private manifests and external audio are separate from this repository.

```bash
CUDA_VISIBLE_DEVICES='' python -B protocol.py
CUDA_VISIBLE_DEVICES='' python -B -c 'from train import audit_train; audit_train()'
```

Inspect the final group assignments, external overlaps, aliasing and audit exclusions before fitting. The QA pass uses the training set only. C/D require complete voice labels. Unverified tracks never supply targets.

## 4. Paired pilot and evaluation

Examples below describe a plan. A command in this guide does not mean a run has completed. Inspect each pilot before advancing to the next stage.

```bash
python -B -m d2.train --run d2smoke01 --arm D2 --steps 2 --limit 8 --accum 1
python -B -m d2.train --run d1smoke01 --arm D1 --steps 2 --limit 8 --accum 1
```

Check event loss at initialization, auxiliary gradients, clip IDs, decoded durations and empty or repetitive output. Smoke checkpoints cannot enter evaluation. For matched runs compare identical seeds, clip digests, audio budgets and optimizer schedules within each family.

```bash
python -B -m d2.train --run d101 --arm D1 --steps 2000
python -B -m d2.train --run d201 --arm D2 --steps 2000
python -B -m d2.evaluate val d101
python -B -m d2.evaluate val d201
```

Use `--arm C1` and `--arm C2` with new IDs for the primary comparison. The `--control` options for auxiliary arms are `aligned`, `mixture`, `shifted`, `anonymous` and `unmasked`. For A/B use `train.py --decoder tcn|conformer --mode base|aligned --run NAME --steps 2000` and `evaluate.py val NAME`. Each vertical bar denotes a choice of one value. A/B use 30-second crops. C/D decode 5-second windows. A shared step count alone does not equalize audio exposure.

Close internal selection for every registered candidate before any external scoring. Record candidate IDs, exclusions, checkpoints, seeds, split hashes, decoding settings and comparisons. Report failures. Never tune on external scores.

```bash
python -B -m d2.evaluate you d101
python -B -m d2.evaluate you d201
CUDA_VISIBLE_DEVICES='' python -B -m d2.compare you d101 d201
```

The [paired comparison](d2/compare.py) resamples works and reports attribution on common, unambiguous detections. Record coverage, confusion and same-attack family sets alongside F1. The interval describes variability across works for a fixed training seed. Use paired seeds to measure training variability.

Only after final selection, use [d2.final](d2/final.py) to freeze all chosen run IDs in one decision. Each frozen C/D run gets one internal test invocation. A/B use [evaluate.py](evaluate.py) with the same lock. Do not open reserved YouChorale test recordings.

## 5. Dashboard snapshots

[export_runs.py](tools/export_runs.py) reads run summaries and a sparse set of loss points. It emits an allowlisted JSON array. Validate the aggregate before publishing.

```bash
python3 -B tools/export_runs.py --runs runs --output -
```

[progress.json](docs/progress.json) contains the UTC snapshot time, acknowledged and total bytes, pack status, split counts, eligible-song count and this run array. Unknown counts stay null. Approximate totals use the uncompressed input size until the ZIP is finalized. Verification is a separate step. A running status reflects the most recent persisted log, not a process-health signal.

The supervised publisher checks for changes hourly while active. It updates only the training snapshot. [voices.json](docs/voices.json) holds separately reviewed, aggregate validation and pilot results. No browser has direct access to the training machine. The site fetches the published data on load and periodically when visible. To use a different deployment, replace the aggregate source with a private exporter using the same schema. Publish the `docs/` folder as a static site.

## 6. Additional experiments

Run the following checks from the repository root with the base dependencies. They use synthetic fixtures and require no access to the training machine.

```bash
export CUDA_VISIBLE_DEVICES=''
python -I -B experiments/legacy/test_legacy.py
python -I -B experiments/dettato/test_det_eval.py
python -I -B experiments/ct_score/run_tests.py
python -I -B experiments/ct_score_v2/run_tests.py
python -I -B -m unittest discover -s experiments/ct_score_v3
python -I -B -m unittest discover -s experiments/ct_score_v4
python -I -B experiments/e1_duo/test_e1.py
```

[CT-Score v2](experiments/ct_score_v2/) adds scikit-learn for the training-only calibration. It compares the same D2 note events with v1. [V3](experiments/ct_score_v3/) evaluates a separate train-only meter probe. [V4](experiments/ct_score_v4/) checks loss masking on synthetic tensors. Only v1 and v2 have notation validation results.

For an authorized replication, verify the [D2 greedy validation output](d2/evaluate.py) first. [CT-Score](experiments/ct_score/) consumes those predictions. [Dettato](experiments/dettato/) also requires the [PagCT + Post-VA](experiments/legacy/) validation records for paired comparison. The [paired timing study](experiments/e1_duo/) uses training clips only. Public runners use explicit local paths and reference digests in place of deployment-specific bindings. Keep the archive, work labels, per-recording outputs and checkpoints private.
