"""Verify the archived diagnostics with the standard library, or run a CPU probe."""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def analyze(doc):
    notes, audit = doc["predictions"], doc["audit"]
    require(doc["songs"] == doc["steps"] == 0 and doc["arm"] == "D2", "unexpected source")
    require(audit["windows"] == 6 and doc["reference_notes"] == 60, "unexpected input")
    require(doc["parts_ref"] == dict(S1=15, A1=15, T1=15, B1=15), "reference counts")
    require(len(notes) == audit["notes"] == doc["midi_note_count"], "note count mismatch")
    require(Counter(n[0] for n in notes) == doc["parts_pred"], "part counts")
    lengths = []
    windows = [0] * 6
    for part, pitch, start, end in notes:
        require(type(pitch) is int and 0 <= pitch < 128 and 0 <= start < end <= 30, "bad note")
        require(part in "S1 S2 S3 A1 A2 T1 T2 T3 T4 T5 B1 B2".split(), "unknown part")
        # Use integer milliseconds so 5.11 - 5.06 counts as exactly 50 ms.
        onset = round(start * 1000)
        lengths.append(round(end * 1000) - onset)
        windows[onset // 5000] += 1
    first = min(n[2] for n in notes)
    return dict(cap=doc["per_window_cap"], reference=doc["reference_notes"],
                predicted=len(notes), onsets_per_window=windows, tokens=audit["tokens"],
                missing_eos=audit["missing_eos"], limit_hits=audit["limit_hits"],
                median_ms=statistics.median(lengths), at_most_50_ms=sum(n <= 50 for n in lengths),
                first_onset_s=first, first_chord=[n[:2] for n in notes if n[2] == first])


def verify():
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ")
        require(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    probe = read("d2/probe.json")
    cache = read("d2/cache.json")
    require(probe["muscriptor_pretrained"] and probe["muscriptor_sha256"] == cache["sha256"],
            "inconsistent initialization")
    require(cache["greedy_matches"] == cache["incremental_tokens"] == 8 and
            cache["logits_relative_l2"] < 1e-4 and cache["d1_d2_initial_logits_equal"],
            "cache check failed")
    require(cache["tensors"] == 122 and cache["zero_bridge"] and
            all(x["max_abs"] == 0 for x in cache["buffers"].values()), "frontend mismatch")
    require(probe["songs"] == probe["optimizer_steps"] == cache["optimizer_steps"] == 0 and
            probe["frozen_ok"] and probe["finite_gradients"], "probe status")
    require(all(math.isfinite(v) and v > 0 for v in
                [*probe["gradient_norms"].values(), probe["jepa_only_to_shared_lora"]]),
            "gradient check failed")
    analytic = read("d2/history/analytic.json")
    static = read("d2/history/static.json")
    require(analytic["sha256"] == static["sha256"] == cache["sha256"], "backbone changed")
    require(analytic["first_selected_eos"] and static["free_notes"] == 0 and
            not static["eos_seen"] and cache["eos_seen"], "unexpected failure sequence")
    standard, short = [analyze(read("d2/" + f)) for f in ("standard.json", "sequence.json")]
    return dict(source="archived CPU diagnostics", cache_matches=cache["greedy_matches"],
                first_token_eos_with_analytic_mel=analytic["first_selected_eos"],
                static_invalid_events=static["issues"]["invalid event"],
                grammar_first_window_notes=cache["free_notes"],
                standard=standard, truncated=short)


def decode(cap):
    import mido
    import torch
    from d2.inference import transcribe
    from d2.train import build
    from frontend import encoder
    from inference import write_midi
    from variants.conformer.probe import signal

    net = build(dict(arm="D2", seed=6416, rank=8)).eval()
    enc = encoder("cpu")
    wav, ref = signal()
    audit = {}
    est = transcribe(enc, net, wav[0].numpy(), torch.device("cpu"), audit=audit, limit=cap)
    midi = io.BytesIO()
    write_midi(est, midi)
    midi.seek(0)
    tracks = mido.MidiFile(file=midi).tracks
    count = sum(e.type == "note_on" and e.velocity > 0 for t in tracks for e in t)
    require(count == len(est) and audit["windows"] == 6, "MIDI or window count mismatch")
    return dict(input="30 s synthesized four-voice sinusoids, mixture only", songs=0, steps=0,
                arm="D2", seed=6416, parts_ref=Counter(n[0] for n in ref),
                parts_pred=Counter(n[0] for n in est), reference_notes=len(ref),
                midi_note_count=count, audit=audit, per_window_cap=cap, predictions=est,
                scope="untrained choral adaptation, not musical validation")


def cache_check():
    import torch
    from safetensors import safe_open
    from scipy.signal import resample_poly
    from d2 import backbone, events
    from d2.train import WEIGHTS, build
    from frontend import SR
    from variants.conformer.probe import signal

    with torch.inference_mode():
        net = build(dict(arm="D2", seed=6416, rank=8)).eval()
        buffers = {}
        with safe_open(str(WEIGHTS), framework="pt", device="cpu") as sf:
            count = len(sf.keys())
            require(count == 122, "unexpected tensor count")
            for key, local in [("spectrogram.window", net.lm.mel_window),
                               ("mel_scale.fb", net.lm.mel_bank)]:
                buf = sf.get_tensor("condition_provider.conditioners.self_wav.mel_spec_transform." + key)
                require(torch.equal(buf, local), "checkpoint buffer mismatch")
                buffers[key] = dict(shape=list(buf.shape), max_abs=0.0, relative_l2=0.0)
        audio, notes = signal()
        wav = torch.from_numpy(resample_poly(audio[0, :5*SR+240].numpy(), 2, 3)[:80000].copy())[None]
        valid = torch.arange(501)[None] < 500
        ids = torch.tensor([[events.BOS] + events.encode_clip(notes)[:9]])
        raw = net.lm.audio(wav, valid)
        prefix = net.prefix(wav, valid, torch.randn(1, 125, 1024))
        require(torch.equal(raw, prefix), "initial bridge must be zero")
        full, _ = net.lm(prefix, ids)
        first, cache = net.lm(prefix, ids[:, :2], cache=True)
        results = [first]
        for tok in ids[:, 2:].split(1, dim=1):
            one, cache = net.lm(None, tok, history=cache, cache=True)
            results.append(one)
        step = torch.cat(results, 1)
        error = (full - step).abs()
        relative = float(error.norm() / full.norm())

        def best(logits):
            return logits[:, 2:].index_select(2, net.allowed).argmax(-1)

        same = int((best(step) == best(full)).sum())
        require(same == ids.size(1)-2 and relative < 1e-4, "cache mismatch")
        top = int(net.allowed[full[0, 1, net.allowed].argmax()])
        raw_id = int(full[0, 1].argmax())
        gen = net.generate(wav, valid, torch.zeros(1, 125, 1024), limit=256)
        base = build(dict(arm="D1", seed=6416, rank=8)).eval()
        logits, _ = base.lm(prefix, ids)
        require(torch.equal(full, logits), "D1 and D2 initial logits differ on a shared prefix")
        decoder = events.Decoder()
        decoder.feed(gen)
        predicted = decoder.finish(duration=5.)
        return dict(d1_d2_initial_logits_equal=True, first_events=gen[:16], free_tokens=len(gen)-1,
                    eos_seen=events.EOS in gen, free_notes=len(predicted), issues=dict(decoder.issues),
                    first_selected_id=top, first_selected_eos=(top == events.EOS),
                    first_unrestricted_id=raw_id, first_unrestricted_eos=(raw_id == events.EOS),
                    sha256=backbone.SHA, tensors=count, buffers=buffers, zero_bridge=True,
                    shape=list(full.shape), greedy_matches=same, incremental_tokens=ids.size(1)-2,
                    logit_max_abs=float(error.max()), logit_mean_abs=float(error.mean()),
                    logits_relative_l2=relative, optimizer_steps=0,
                    scope="Synthetic FP32 local full pass vs cached decoding, no upstream inference")


def rerun(mode):
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(HERE.parent))
    import torch
    torch.set_num_threads(2)
    if mode == "parallel":
        from variants.conformer.probe import run
        return run()
    from d2.train import check_weights
    check_weights()
    if mode == "probe":
        from d2.probe import run
        return run()
    if mode == "cache":
        return cache_check()
    return decode({"standard": 2000, "sequence": 256}[mode])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=["cache", "probe", "standard", "sequence", "parallel"],
                        help="run a fresh CPU probe with local, verified model files")
    mode = parser.parse_args().run
    print(json.dumps(rerun(mode) if mode else verify(), allow_nan=False, indent=2))
