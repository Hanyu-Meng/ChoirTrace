"""Fixed greedy validation of a verified MuScriptor adaptation. No test entry point."""
import argparse
from collections import Counter
import csv
import json
import os
import re
import time

import torch

from evaluate import LOCK, subset
from frontend import SR, checksum, encoder, write_json
from metrics import evaluate
from protocol import CSV, RUNS, must, protocol, read, safe_name
from train import gpu
from youchorale import valid_ids
from . import events
from .inference import transcribe
from .model import ARMS

DECODE = dict(method="greedy", grammar="part_event_v1", tie_source="previous_prediction", window_s=events.WINDOW,
              token_limit=events.MAX_LEN, merge_same_attack=True)


def _restore(run, device):
    # Training owns receipt, run state, code hashes and strict checkpoint loading.
    from .train import restore
    return restore(run, device)


def _expected(fold):
    if fold == "you":
        return set(valid_ids())
    must(fold == "val", "validation only")
    with CSV.open(encoding="utf-8", newline="") as stream:
        return {row["song_id"] for row in csv.DictReader(stream) if row["split"] == "val"}


def _guard(root, fold):
    must(fold in ("val", "you"), "validation only")
    must(not (LOCK.exists() or LOCK.is_symlink()), "validation closed after decision lock")
    must(root.is_dir() and root.resolve() == root, "missing or redirected run")
    out = root / (fold + "_greedy")
    must(not (out.exists() or out.is_symlink()), "validation output already exists")
    if fold == "val":
        must(not any(root.glob("you_*")), "external validation already opened")
    return out


def _identity(run, net, cfg, digest, info):
    must(cfg.get("run") == run and cfg.get("data") == info, "run or protocol mismatch")
    must(not any(cfg.get(k) for k in ("limit", "smoke", "synthetic")), "ineligible smoke run")
    must(cfg.get("decoder") == "muscriptor-small" and cfg.get("arm") in ARMS
         and net.arm == cfg["arm"] and net.use_mix == net.arm.startswith("D"),
         "wrong model family or arm")
    must(re.fullmatch("[0-9a-f]{64}", digest), "invalid checkpoint digest")
    return dict(run=run, checkpoint=digest, data=info, decoding=DECODE,
                **{k: cfg[k] for k in ("arm", "mode", "decoder", "seed", "steps", "clip_sha")})


def _prior(root, identity):
    path = root / "val_greedy" / "result.json"
    must(path.is_file() and path.resolve() == path, "run internal validation first")
    prior = read(path)
    must(prior.get("fold") == "val" and all(prior.get(k) == v for k, v in identity.items()),
         "internal validation used different weights, data or decoding")
    _coverage("val", prior["records"], prior["excluded"], prior["scores"])
    return checksum(path)


def _coverage(fold, records, excluded, scores):
    seen = {r["id"] for r in records}
    must(records and len(seen) == len(records) == scores["recordings"]
         and seen.isdisjoint(excluded) and seen.union(excluded) == _expected(fold),
         "incomplete or duplicate validation recordings")
    if fold == "you":
        must(len(records) == 40 and len({r["group"] for r in records}) == 24 and not excluded,
             "expected all 40 YouChorale validation recordings of 24 works")


def _measure(fold, net, enc, device):
    must(fold in ("val", "you"), "validation only")
    pairs, records, excluded = [], [], {}
    totals, issues = Counter(), Counter()
    runtime = duration = 0.
    for rid, group, wav, ref, read_s in subset(fold, excluded):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        audit = {}
        start = time.perf_counter()
        est = transcribe(enc, net, wav, device, audit=audit, limit=DECODE["token_limit"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = read_s + (time.perf_counter() - start)
        runtime += seconds
        duration += len(wav) / SR
        pairs.append((ref, est))
        totals.update({k: audit[k] for k in ("windows", "tokens", "limit_hits", "missing_eos", "notes")})
        issues.update(audit["issues"])
        records.append(dict(id=rid, group=group, scores=evaluate([(ref, est)]), predictions=est,
                            seconds=seconds, duration=len(wav) / SR, generation=audit))
        if len(records) % 5 == 0:
            print(fold, len(records), "tracks", round(runtime / duration, 4), "RTF",
                  totals["missing_eos"], "missing EOS", flush=True)
    scores = evaluate(pairs)
    _coverage(fold, records, excluded, scores)
    return dict(fold=fold, scores=scores, records=records, excluded=excluded,
                generation=dict(totals, issues=dict(issues)),
                seconds=runtime, audio_seconds=duration, rtf=runtime / duration,
                peak_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.,
                rtf_scope="Audio read, resampling, Mel, optional MERT and greedy decoding including ties. "
                          "Excludes model loading, reference preparation and scoring.")


def score(run, fold):
    must(fold in ("val", "you"), "validation only")
    root = RUNS / safe_name(run)
    info = protocol()
    _guard(root, fold)
    with gpu() as device:
        out = _guard(root, fold)
        net, cfg, digest = _restore(run, device)
        identity = _identity(run, net, cfg, digest, info)
        prior = _prior(root, identity) if fold == "you" else None
        net.eval()
        enc = encoder(device) if net.use_mix else None
        report = dict(identity, val_sha256=prior, **_measure(fold, net, enc, device))
        must(protocol() == info, "protocol changed during validation")
        _guard(root, fold)
        if fold == "you":
            must(_prior(root, identity) == prior, "internal validation changed")
        out.mkdir(mode=0o700, exist_ok=False)
        write_json(out / "result.json", report)
        print(json.dumps({k: v for k, v in report.items() if k != "records"},
                         allow_nan=False, ensure_ascii=False), flush=True)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=("val", "you"))
    parser.add_argument("run", type=safe_name)
    args = parser.parse_args()
    score(args.run, args.fold)


if __name__ == "__main__":
    os.umask(0o077)
    main()
