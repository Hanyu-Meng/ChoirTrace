"""Frozen Dettato with a shared Post-VA model, synthetic validation only."""

import argparse
import collections
import contextlib
import fcntl
import hashlib
import io
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import resample_poly
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import subset, LOCK
from protocol import protocol, read, RUNS, must, safe_name
from frontend import SR, checksum
from metrics import evaluate, _canonical, _matches, _counts
from uncertainty import paired
from train import gpu

KINDS = ("raw", "repair")
BATCH = 8
VERSION = "2.0.1"

# Published upstream snapshots. The local Post-VA model and references are
# supplied separately, with digests pinned by the experiment owner.
OFFICIAL = {
    "dettato/config.json": "d56621d0485d9372c96a5a49279217bed7848b3a6c0290af44caf9f63facb0ff",
    "dettato/model.safetensors": "696d22c5341c6e3df1bdb5670cb7945b65aa36f06811dfa5dfe73dc06cd53be5",
    "dettato-evidence/config.json": "5052292c6442556ffc86a849842b227f8a78a31580caa69b63057b2462c769cd",
    "dettato-evidence/model.safetensors": "25f06767a6ad72a9d409701b11ae500bd54622b3d7ddde8dd51152a148a3833a",
}


def pinned(path, expected):
    data = Path(path).read_bytes()
    must(hashlib.sha256(data).hexdigest() == expected, "digest mismatch for " + Path(path).name)
    return data


def references(args, info):
    audit = json.loads(pinned(args.d2, args.d2_sha256))
    must(
        audit["data"] == info
        and audit["fold"] == "val"
        and audit["arm"] == "D2"
        and audit["decoding"]["method"] == "greedy",
        "expected matching greedy D2 validation",
    )
    pag = [json.loads(line) for line in pinned(args.pagct, args.pagct_sha256).splitlines()]
    # Validate work IDs and SATB reference counts before running inference.
    paired(audit["records"], pag, n=1)
    return audit, pag


@contextlib.contextmanager
def cpu():
    with (ROOT / "gpu.lock").open("a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_available()
        yield torch.device("cpu")


def package_check():
    # Fingerprint the public 2.0.1 wheel's Python sources before importing it.
    spec = find_spec("dettato")
    must(spec is not None and spec.origin, "install the reviewed Dettato package")
    package = Path(spec.origin).parent
    tree = hashlib.sha256()
    for source in sorted(package.rglob("*.py")):
        tree.update(source.relative_to(package).as_posix().encode("utf8") + bytes(1))
        tree.update(hashlib.sha256(source.read_bytes()).digest())
    must(
        tree.hexdigest() == "0d342325e1ded62f4801da9bbaea71d07819311af063e4bcfe9ae99c55611472",
        "unexpected Dettato package sources",
    )


def initialize(dev):
    package_check()
    weights = Path(os.environ["DETTATO_WEIGHTS"])
    must(weights.is_absolute() and weights.is_dir(), "set DETTATO_WEIGHTS to a local snapshot root")
    for name, digest in OFFICIAL.items():
        must(checksum(weights / name) == digest, "unexpected public snapshot for " + name)

    import dettato
    from dettato.transcriber import Transcriber
    from dettato.evidence import EvidenceRepairer
    from experiments.legacy import legacy_val as va

    must(SR == 24000 and dettato.__version__ == VERSION, "incorrect frontend or Dettato version")
    must(tuple(va.VOICE_NAMES) == tuple("SATB"), "unexpected voice order")

    tc = Transcriber.from_pretrained(dev)
    rp = EvidenceRepairer.from_pretrained(dev)
    assert tc.channels == 368 and not tc.model.training and not rp.model.training
    assert tc.th == read(weights / "dettato/config.json")["thresholds"]
    assert (rp.keep_th, rp.insert_th) == (0.4, 0.6)
    data = pinned(os.environ["CHOIRTRACE_VA"], os.environ["CHOIRTRACE_VA_SHA256"])
    ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    net = va.build_model_from_checkpoint(ck, dev).eval()
    a = ck["args"]
    settings = dict(
        segment_notes=int(a["segment_notes"]),
        eval_stride=int(a["segment_stride"]),
        range_margin=float(a.get("range_margin", 2)),
        onset_hz=int(a["onset_quantization_hz"]),
    )
    assert 0 < settings["eval_stride"] <= settings["segment_notes"]
    sizes = [sum(p.numel() for p in model.parameters()) for model in (tc.model, rp.model)]
    assert sizes == [15285216, 4930929], sizes
    assert all(bool(torch.isfinite(p).all()) for m in [tc.model, rp.model, net] for p in m.parameters())
    print("READY", sizes, settings, str(dev))
    return tc, rp, net, settings, dev


def peak(dev):
    if dev.type == "cpu":
        return {}
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    assert free >= 4 * 2**30
    return dict(
        allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        free_mib=free / 2**20,
    )


def unpack_events(y):
    # Dettato's sub-frame interpolation may cross t=0.
    assert all(v.ndim == 1 and len(v) == len(y["onset"]) and np.isfinite(v).all() for v in y.values())
    events = []
    for p, on, off in zip(y["pitch"], y["onset"], y["offset"]):
        assert 0 <= p <= 127 and int(p) == p
        if 0 <= on < off:
            events.append(dict(midi_note=int(p), onset_time=float(on), offset_time=float(off)))
    return events, len(y["onset"]) - len(events)


@torch.no_grad()
def predict(wav, state):
    from dettato.evidence.features import MAX_S_1PASS
    from experiments.legacy import legacy_val as va

    tc, rp, net, settings, dev = state
    assert wav.ndim == 1 and np.isfinite(wav).all()
    audio = np.ascontiguousarray(resample_poly(wav, 2, 3), dtype=np.float32)
    fixed, raw, info = rp(tc, audio, batch=(BATCH if dev.type == "cuda" else 2))
    assert info["transcribed"] == len(raw["pitch"]) == info["kept"] + info["dropped"]
    assert len(fixed["pitch"]) == info["kept"] + info["inserted"]
    info.update(slot2=int((raw["slot"] == 2).sum()), two_pass=int(len(audio) > MAX_S_1PASS * 16000))
    preds = {}
    for kind, y in zip(KINDS, (raw, fixed)):
        events, info[kind + "_invalid"] = unpack_events(y)
        assigned = va.assign(events, net, settings, dev)
        assert len(assigned) == len(events)
        _canonical(assigned, False)
        preds[kind] = assigned
    return preds, info


def score(ref, preds, duration):
    # Retain distinct SATB references. Merge same 10ms pitch attacks
    # only on the predicted side in the note-only score. VA receives unmerged events.
    truth = _canonical(ref, True)
    unique = {}
    for p, on, off in sorted(set(z[1:] for z in preds)):
        key = (p, round(on * 100))
        a, b = unique.get(key, (on, off))
        unique[key] = min(on, a), max(off, b)
    guesses = sorted([(None, p, a, b) for (p, _), (a, b) in unique.items()], key=lambda z: z[2:])
    blind = [
        len(truth),
        len(guesses),
        len(_matches(truth, guesses, False, False)),
        len(_matches(truth, guesses, True, False)),
    ]
    diag = dict(
        empty=int(not preds),
        notes=len(preds),
        short=sum(t - s < 0.05 for _, _, s, t in preds),
        over30=sum(t - s > 30 for _, _, s, t in preds),
        five=sum(abs(t - s - 5) < 1e-6 for _, _, s, t in preds),
        overrun=sum(t > duration + 0.05 for _, _, _, t in preds),
        invalid=0,
        same_grid_blind=len(preds) - len(guesses),
        same_grid_va=len(preds) - len(_canonical(preds, True)),
    )
    return blind, diag, evaluate([(ref, preds)])


def smoke(state):
    from experiments.legacy import legacy_val as va

    # Smoke uses synthetic notes and waveforms with the same frozen models.
    t = np.arange(6 * SR) / SR
    x = sum(0.045 * np.sin(2 * np.pi * f * t) for f in (110.0, 165.0, 220.0, 330.0))
    wave = (x * (np.mod(t, 1.0) < 0.72)).astype(np.float32)
    preds, changes = predict(wave, state)
    notes = [dict(midi_note=p, onset_time=0.25, offset_time=0.8) for p in (48, 55, 60, 67)]
    fake = va.assign(notes, *state[2:])
    assert len(fake) == 4 and evaluate([(fake, fake)])["macro_f1"] == 1
    unison = [("S", 60, 1, 1.4), ("A", 60, 1, 1.4)]
    blind, d, sc = score(unison, unison, 2)
    assert blind == [2, 1, 1, 1] and sc["macro_f1"] == 1 and d["same_grid_va"] == 0
    assert score([("S", 60, 1, 1.2)], [("A", 60, 1, 1.2)], 2)[2]["macro_f1"] == 0
    assert score(unison, [], 2)[0] == [2, 0, 0, 0]
    y = dict(
        pitch=np.array([60, 62, 64]), onset=np.array([-0.01, 0.0, 1.0]), offset=np.array([0.2, 0.8, 0.9])
    )
    assert unpack_events(y) == ([dict(midi_note=62, onset_time=0.0, offset_time=0.8)], 2)
    assert score([("A", 60, 1, 1.2)], [("A", 60, 1.05, 1.24)], 2)[0] == [1, 1, 1, 1]
    print("SMOKE_OK", changes, {k: len(v) for k, v in preds.items()})


def validate(state, folder, args):
    info = protocol()
    audit, pag = references(args, info)
    exp = {r["id"]: r for r in audit["records"]}
    assert len(exp) == len(audit["records"]) == 98 and len({r["group"] for r in exp.values()}) == 97
    failures = {}
    seen = set()
    duration = seconds = 0.0
    edits = collections.Counter()
    stats = {k: collections.Counter() for k in KINDS}
    blind = {k: np.zeros(4, dtype=np.int64) for k in KINDS}
    rows = {k: [] for k in KINDS}
    pairs = {k: [] for k in KINDS}
    t0 = time.perf_counter()
    min_free = peak(state[-1])["free_mib"]
    with (folder / "records.jsonl").open("x") as out:
        for rid, group, wav, ref, read_s in subset("val", failures):
            assert rid in exp and rid not in seen and group == exp[rid]["group"]
            secs = len(wav) / SR
            assert abs(secs - exp[rid]["duration"]) < 1e-6
            seen.add(rid)
            duration += secs
            t = time.perf_counter()
            preds, changes = predict(wav, state)
            mem = peak(state[-1])
            seconds += time.perf_counter() - t + read_s
            min_free = min(min_free, mem["free_mib"])
            edits.update(changes)
            record = dict(id=rid, group=group, duration=secs, edits=changes, memory=mem)
            for kind, events in preds.items():
                counts, diag, sc = score(ref, events, secs)
                diag["invalid"] = changes[kind + "_invalid"]
                assert all(
                    sc["per_family"][v]["onset"]["reference"]
                    == exp[rid]["scores"]["per_family"][v]["onset"]["reference"]
                    for v in "SATB"
                )
                blind[kind] += counts
                stats[kind].update(diag)
                pairs[kind].append((ref, events))
                rows[kind].append(dict(id=rid, group=group, scores=sc))
                record[kind] = dict(predictions=events, scores=sc, blind=counts, diagnostics=diag)
            out.write(json.dumps(record, allow_nan=False) + "\n")
            out.flush()
            print(
                "val",
                len(seen),
                "of 98",
                round(duration, 2),
                "audio_s",
                round(time.perf_counter() - t0, 2),
                "elapsed_s",
                "peak_MiB",
                round(mem["allocated_mib"]),
                "free_MiB",
                round(mem["free_mib"]),
            )
    assert seen == set(exp) and failures == audit["excluded"] and len(failures) == 3
    assert abs(duration - audit["audio_seconds"]) < 0.001 and protocol() == info and not LOCK.exists()
    results = {}
    for kind in KINDS:
        a, b, c, d = map(int, blind[kind])
        scores = evaluate(pairs[kind])
        assert a == 44874 == scores["micro"]["onset"]["reference"] and scores["recordings"] == 98
        assert (
            abs(scores["macro_f1"] - sum(scores["per_family"][v]["onset"]["f1"] for v in "SATB") / 4)
            < 1e-10
        )
        results[kind] = dict(
            merged=_counts(a, b, c),
            merged_offset=_counts(a, b, d),
            assigned=scores,
            diagnostics=dict(stats[kind]),
        )
    ci = dict(repair_minus_raw=paired(rows["raw"], rows["repair"]))
    for k in KINDS:
        ci[k + "_minus_pagct"] = paired(pag, rows[k])
        ci[k + "_minus_d2"] = paired(audit["records"], rows[k])
    result = dict(
        fold="val",
        recordings=98,
        works=97,
        excluded=failures,
        protocol=info,
        d2=args.d2_sha256,
        pagct_records=args.pagct_sha256,
        version=VERSION,
        postva=os.environ["CHOIRTRACE_VA_SHA256"],
        postva_settings=state[3],
        batch=BATCH,
        device=str(state[-1]),
        edits=dict(edits),
        results=results,
        postva_paired=ci,
        peak=peak(state[-1]),
        min_sampled_free_mib=min_free,
        seconds=seconds,
        audio_seconds=duration,
        rtf=seconds / duration,
        elapsed=time.perf_counter() - t0,
        records_sha=checksum(folder / "records.jsonl"),
        source_sha=checksum(Path(__file__)),
    )
    must(not LOCK.exists() and not LOCK.is_symlink(), "decision lock appeared")
    must(protocol() == info, "protocol changed")
    must(
        checksum(args.d2) == args.d2_sha256 and checksum(args.pagct) == args.pagct_sha256,
        "comparison file changed",
    )
    with (folder / "result.json").open("x") as out:
        json.dump(result, out, allow_nan=False)
    print(
        "VALIDATION_OK",
        checksum(folder / "result.json"),
        [(k, v["merged"]["f1"], v["assigned"]["macro_f1"]) for k, v in results.items()],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "val"))
    parser.add_argument("--run", required=True, help="new private run name")
    parser.add_argument("--d2", type=Path, help="D2 greedy validation result.json")
    parser.add_argument("--d2-sha256")
    parser.add_argument("--pagct", type=Path, help="PagCT + Post-VA validation records.jsonl")
    parser.add_argument("--pagct-sha256")
    args = parser.parse_args()
    if args.mode == "val" and not all((args.d2, args.d2_sha256, args.pagct, args.pagct_sha256)):
        parser.error("val requires D2 and PagCT references and their SHA-256 digests")

    must(
        __debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode,
        "use python -I -B without optimization",
    )
    must(ROOT == Path.cwd(), "start in the repository root")
    must(os.environ.get("HF_HUB_OFFLINE") == "1", "set HF_HUB_OFFLINE=1")
    must(not LOCK.exists() and not LOCK.is_symlink(), "decision lock present")
    os.umask(0o077)
    folder = RUNS / safe_name(args.run)
    must(folder.resolve() == folder and not folder.exists(), "run must be fresh and local")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(6416)
    with cpu() if args.mode == "smoke" else gpu() as dev:
        state = initialize(dev)
        if args.mode == "smoke":
            smoke(state)
        else:
            folder.mkdir(parents=True, mode=0o700, exist_ok=False)
            validate(state, folder, args)


if __name__ == "__main__":
    main()
