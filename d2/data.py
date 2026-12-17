"""Training clips for D2, using the sealed training index from crops.get_index.

The 30 s MERT context is aligned to the same grid as the main experiments.
It can include future audio, so this is an offline task. Isolated stems,
chosen voice IDs, and reference ties are restricted to training.
"""
from collections import Counter
import os
from pathlib import Path
import random

import numpy as np
from scipy.signal import resample_poly
import torch

import crops
from dataset import _label
from frontend import LABELS, PART, SR, HOP, read_audio, embed
from . import events
from .mel import FRAMES, SAMPLES

STEP = SR * events.WINDOW
MERT_HOP = SR // 25


def _check(item, sid):
    qc = item["qc"]
    if (not sid.isdecimal() or sid != item["id"] or qc["song_id"] != sid
            or qc["split"] != "train" or tuple(LABELS) != events.LABELS):
        raise ValueError("Mismatched training item or label vocabulary")
    if len(item["valid"]) != len(LABELS):
        raise ValueError("Incomplete voice mask")
    if not all(item["valid"]) or qc["invalid_voices"]:
        return False
    if (set(item["stems"]) != set(qc["per_voice"])
            or set(item["stems"]) != {n[0] for n in item["notes"]}
            or any(not q["ok"] for q in qc["per_voice"].values())):
        raise ValueError("Inconsistent voice metadata")
    return True


def _active(notes, start, size):
    # Use the same global grid as the tokenizer. A release on the first
    # tick is encoded but does not count as activity in this new clip.
    left = start // HOP
    right = left + round(size / SR * events.FPS)
    return sorted({v for v, _, a, b in notes
                   if round(a * events.FPS) < right and round(b * events.FPS) > left})


def clips(items, jobs, *, audit=None):
    """Return (song ID, start, size, target label) jobs in 24 kHz samples.

    Pass audit={} to collect a per-song map of masked exclusions, per-window
    counts (short_tail, silent, unencodable) and coverage. The original index
    has already removed some unusable tracks and silent 30 s blocks. A single
    failed stem excludes its whole song because the event loss needs complete
    labels. Choose uniformly from active parts with a stable seed per clip.
    """
    result, skipped, counts = [], {}, Counter()
    kept = set()
    for sid, base, length, _ in jobs:
        item = items[sid]
        if base < 0 or base % crops.SAMPLES or length != min(crops.SAMPLES, item["samples"] - base):
            raise ValueError("Invalid 30 s parent job")
        if not _check(item, sid):
            skipped[sid] = "masked_voice"
            continue
        for start in range(base, base + length, STEP):
            size = min(STEP, base + length - start)
            if size < SR:
                counts["short_tail"] += 1
                continue
            active = _active(item["notes"], start, size)
            if not active:
                counts["silent"] += 1
                continue
            try:
                events.encode_clip(item["notes"], start / SR, size / SR)
            except ValueError:
                # Quantizing repeated attacks can create an unrepresentable
                # same-part unison. Never silently truncate or relabel notes.
                counts["unencodable"] += 1
                continue
            voice = random.Random(f"d2_v1_{sid}_{start}").choice(active)
            result.append((sid, start, size, voice))
            kept.add(sid)
    if audit is not None:
        audit.update(songs=len(kept), clips=len(result), excluded=skipped,
                     skipped_windows=dict(counts), seconds=sum(c[2] for c in result) / SR,
                     by_voice=dict(Counter(c[3] for c in result)))
    return result


def _members(db, item, sid, voice):
    master = item["master"]
    row = next((r for r in db.rows("train") if r["song_id"] == sid), None)
    prefix = f"organized_mp3_200/{sid}/{sid}_"
    if (row is None or row["review_part_map"] != "0" or master != row["master"]
            or master != prefix + "master.mp3"):
        raise ValueError("Unverified training master")
    stem = item["stems"][voice]
    if (not stem.startswith(prefix) or not stem.lower().endswith(".mp3")
            or _label(stem[len(prefix):-4]) != voice):
        raise ValueError("Unverified training stem")
    return master, stem


def _save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    with tmp.open("xb") as f:
        np.save(f, array, allow_pickle=False)
    os.replace(tmp, path)


def _feature(original, extra, load, base, first, enc, device):
    # Never call crops.features on the original cache. A D2 target may
    # differ across subwindows of the same parent, and from its A/B target.
    if original.is_file() and original.suffix == ".npz":
        with np.load(original, allow_pickle=False) as f:
            data = f["hidden"]
    elif original.is_file() or extra.is_file():
        data = np.load(original if original.is_file() else extra, allow_pickle=False)
    else:
        wave = torch.from_numpy(crops.crop(load(), base))[None].to(device)
        data = embed(enc, wave)[0].cpu().numpy().astype(np.float16)
        if data.shape != (750, 1024) or not np.isfinite(data).all():
            raise ValueError("Unexpected MERT output")
        _save(extra, data)
    if data.shape != (750, 1024) or not np.isfinite(data).all():
        raise ValueError("Invalid MERT cache")
    return torch.from_numpy(data[first:first + 125].astype(np.float32))[None].to(device)


@torch.no_grad()
def fetch(db, cache, item, clip, enc, device):
    """Return wav16, mix, stem, valid, voice, tokens. All tensors are batched.

    The first three are float32. valid is bool on the 501-frame mel grid,
    with frame 500 always masked. voice is a zero-based PART index. Tokens
    include the tie section and EOS, excluding BOS. Use valid after projection.
    Only missing MERT tensors are written under cache/d2-v1, in float16.
    """
    sid, start, size, voice = clip
    if (not _check(item, sid) or start < 0 or start % STEP or size < SR
            or size != min(STEP, item["samples"] - start)
            or voice not in _active(item["notes"], start, size)):
        raise ValueError("Ineligible training clip")
    master, stem = _members(db, item, sid, voice)
    ids = events.encode_clip(item["notes"], start / SR, size / SR)
    audio = read_audio(db.read_member(master))
    if len(audio) != item["samples"]:
        raise ValueError("Training audio duration changed")
    # Include 10 ms at either edge for the FIR. This preserves the resampling
    # phase and matches slicing a whole-song resample without processing it all.
    left = max(0, start - HOP)
    skip = (start - left) * 2 // 3
    n = (size * 2 + 2) // 3
    signal = resample_poly(audio[left:start + size + HOP], 2, 3)
    wave = np.zeros(SAMPLES, dtype=np.float32)
    wave[:n] = signal[skip:skip + n]
    base = start // crops.SAMPLES * crops.SAMPLES
    first = (start - base) // MERT_HOP
    ab = Path(cache) / "features" / sid
    d2 = Path(cache) / "d2-v1" / sid
    mixed = _feature(ab / f"{base}.npz", d2 / f"{base}_mix.npy",
                     lambda: audio, base, first, enc, device)
    target = f"{base}_{voice}.npy"
    teacher = _feature(ab / target, d2 / target, lambda: read_audio(db.read_member(stem)),
                       base, first, enc, device)
    valid = torch.arange(FRAMES, device=device)[None] * HOP < size
    return (torch.from_numpy(wave)[None].to(device), mixed, teacher, valid,
            torch.tensor([PART[voice]], dtype=torch.long, device=device),
            torch.tensor([ids], dtype=torch.long, device=device))
