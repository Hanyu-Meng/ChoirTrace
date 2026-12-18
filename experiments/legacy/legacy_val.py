"""One frozen PagCT pass on the ChoirTrace synthetic validation fold only."""

from pathlib import Path
import hashlib, io, fcntl, json, math, os, sys, time, collections

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if not __debug__:
    raise RuntimeError("Run without -O to preserve validation checks")
if __name__ == "__main__" and Path.cwd() != ROOT:
    raise RuntimeError("Run from the repository root")
sys.path.insert(0, str(ROOT))
from experiments.legacy.runtime import reviewed_sources, model_arguments, pin, source_id, load_inference
import numpy as np
from scipy.signal import resample_poly
import torch
from evaluate import subset, LOCK
from protocol import protocol, read, RUNS, safe_name
from frontend import SR, checksum
from metrics import evaluate, _canonical, _matches, _counts

VOICE_NAMES = tuple("SATB")


def build_model_from_checkpoint(checkpoint, device):
    """Load the same four-part voice classifier for PagCT and Dettato."""
    src = reviewed_sources()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from infer_midi_voice_assignment import build_model_from_checkpoint as build
    from train_midi_voice_assignment import VOICE_NAMES as order

    assert tuple(order) == VOICE_NAMES
    return build(checkpoint, device)


CFG = HERE / "pagct.json"
D2 = RUNS / "d201/val_greedy/result.json"


def save(p, x):
    with p.open("x") as f:
        json.dump(x, f, allow_nan=False)


def init(device):
    from omegaconf import OmegaConf

    assert checksum(PAG) == PAGSHA and checksum(VA) == VASHA
    cfg = OmegaConf.merge(OmegaConf.load(SRC / "config.yaml"), read(CFG)["public_code_overrides"])
    cfg.exp.cuda = device.type == "cuda"
    cfg.exp.allow_unsafe_legacy_checkpoint_load = False
    cfg.exp.batch_size = 4 if cfg.exp.cuda else 1
    net = legacy.ChoralAMTTranscriber(cfg, str(PAG))
    assert (
        net.checkpoint_identity["sha256"] == PAGSHA
        and not net.checkpoint_load_report.missing_keys
        and not net.checkpoint_load_report.unexpected_keys
    )
    assert len(net.model.state_dict()) == 233
    net.model.eval()
    raw = VA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == VASHA
    va = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    va_net = build_model_from_checkpoint(va, device)
    args = va["args"]
    settings = dict(
        segment_notes=int(args["segment_notes"]),
        eval_stride=int(args["segment_stride"]),
        range_margin=float(args.get("range_margin", 2)),
        onset_hz=int(args["onset_quantization_hz"]),
    )
    assert (
        tuple(VOICE_NAMES) == tuple("SATB") and 0 < settings["eval_stride"] <= settings["segment_notes"]
    )
    assert SR == 24000 and cfg.feature.sample_rate == 16000
    assert all(bool(torch.isfinite(p).all()) for m in (net.model, va_net) for p in m.parameters())
    print("loaded", settings, device, "strict models OK")
    return net, va_net, settings, device


@torch.no_grad()
def assign(events, model, settings, device):
    if not events:
        return []
    from infer_midi_voice_assignment import infer_song
    from train_midi_voice_assignment import DEFAULT_RANGE_MINS, DEFAULT_RANGE_MAXS
    from evaluate_audio_midi_voice_assignment import predicted_note_events_to_input_events

    inputs = predicted_note_events_to_input_events("prediction", events, settings["onset_hz"])
    out = infer_song(
        model,
        inputs,
        device,
        settings["segment_notes"],
        settings["eval_stride"],
        DEFAULT_RANGE_MINS.copy(),
        DEFAULT_RANGE_MAXS.copy(),
        settings["range_margin"],
        False,
    )
    assert np.isfinite(out["logits"]).all() and len(out["pred_voice"]) == len(events)
    assert all(0 <= int(v) < 4 for v in out["pred_voice"])
    est = [
        (VOICE_NAMES[int(c)], int(e.midi_note), float(e.onset_time), float(e.offset_time))
        for e, c in zip(inputs, out["pred_voice"])
    ]
    assert sorted(z[1:] for z in est) == sorted(
        (float(e["midi_note"]), float(e["onset_time"]), float(e["offset_time"])) for e in events
    )
    return est


@torch.no_grad()
def predict(wav, net, model, settings, device):
    w = np.ascontiguousarray(resample_poly(wav, 2, 3), dtype=np.float32)
    out = net.transcribe(w)
    assert all(np.isfinite(v).all() for v in out["output_dict"].values())
    raw = out["est_note_events"]
    valid = [
        e
        for e in raw
        if 0 <= float(e["onset_time"]) < float(e["offset_time"])
        and math.isfinite(float(e["offset_time"]))
    ]
    est = assign(valid, model, settings, device)
    _canonical(est, False)
    return est, len(raw) - len(valid)


def smoke(state):
    t = np.arange(24 * 24000) / 24000
    wave = sum(0.05 * np.sin(2 * np.pi * f * t) for f in (110, 165, 220, 330)).astype("float32")
    est, bad = predict(wave, *state)
    notes = [dict(midi_note=p, onset_time=0.25, offset_time=0.8) for p in (48, 55, 60, 67)]
    fake = assign(notes, *state[1:])
    assert len(fake) == 4 and evaluate([(fake, fake)])["macro_f1"] == 1
    assert evaluate([([("S", 60, 1, 1.25)], [("A", 60, 1, 1.25)])])["macro_f1"] == 0
    print("SMOKE_OK", len(est), "synthetic notes", bad, "invalid durations", len(fake), "voice events")


def validate(state, out):
    info = protocol()
    assert checksum(D2) == D2SHA and not LOCK.exists()
    audit = read(D2)
    assert audit["data"] == info and audit["fold"] == "val"
    assert audit["arm"] == "D2" and audit["decoding"]["method"] == "greedy"
    expected = {r["id"]: r for r in audit["records"]}
    assert len(expected) == 98 and len({r["group"] for r in expected.values()}) == 97
    failures = {}
    seen = set()
    pairs = []
    counts = collections.Counter()
    nr = ne = nt = 0
    duration = 0.0
    seconds = 0.0
    start = time.perf_counter()
    with (out / "records.jsonl").open("x") as stream:
        for rid, group, wav, ref, read_s in subset("val", failures):
            assert rid in expected and rid not in seen and expected[rid]["group"] == group
            assert abs(expected[rid]["duration"] - len(wav) / SR) < 1e-6
            seen.add(rid)
            t = time.perf_counter()
            est, bad = predict(wav, *state)
            seconds += time.perf_counter() - t + read_s
            duration += len(wav) / SR
            sc = evaluate([(ref, est)])
            assert all(
                sc["per_family"][f]["onset"]["reference"]
                == expected[rid]["scores"]["per_family"][f]["onset"]["reference"]
                for f in "SATB"
            )
            # Preserve all distinct SATB references for the ChoirTrace voice-blind comparison.
            truth = _canonical(ref, True)
            merged = sorted({(p, on, off) for _, p, on, off in est})
            unique = {}
            for p, on, off in merged:
                k = (p, round(on * 100))
                a, b = unique.get(k, (on, off))
                unique[k] = (min(on, a), max(off, b))
            guesses = [(None, p, on, off) for (p, _), (on, off) in unique.items()]
            nt += len(_matches(truth, guesses, False, False))
            nr += len(truth)
            ne += len(guesses)
            counts.update(
                dict(
                    empty=int(not est),
                    invalid_duration=bad,
                    notes=len(est),
                    duplicate_onset=len(est) - len(guesses),
                    short=sum(z[3] - z[2] < 0.05 for z in est),
                    five=sum(abs(z[3] - z[2] - 5) < 1e-6 for z in est),
                    over30=sum(z[3] - z[2] > 30 for z in est),
                )
            )
            pairs.append((ref, est))
            stream.write(
                json.dumps(
                    dict(id=rid, group=group, seconds=len(wav) / SR, predictions=est, scores=sc),
                    allow_nan=False,
                )
                + "\n"
            )
            stream.flush()
            print(
                "val",
                len(seen),
                "of 98",
                round(duration, 2),
                "audio_s",
                round(time.perf_counter() - start, 2),
                "elapsed_s",
                counts["empty"],
                "empty",
                counts["invalid_duration"],
                "invalid",
            )
    assert seen == set(expected) and failures == audit["excluded"] and len(failures) == 3
    assert (
        nr == 44874
        and abs(audit["audio_seconds"] - duration) < 0.001
        and protocol() == info
        and not LOCK.exists()
    )
    scores = evaluate(pairs)
    merged_score = _counts(nr, ne, nt)
    assert (
        scores["recordings"] == 98
        and scores["families"] == list("SATB")
        and scores["micro"]["onset"]["reference"] == nr
    )
    assert (
        abs(scores["macro_f1"] - sum(scores["per_family"][f]["onset"]["f1"] for f in "SATB") / 4)
        < 1e-10
    )
    result = dict(
        fold="val",
        settings=state[2],
        device=str(state[3]),
        pagct=PAGSHA,
        postva=VASHA,
        protocol=info,
        reference=D2SHA,
        work_count=97,
        excluded=failures,
        diagnostics=dict(counts),
        merged=merged_score,
        assigned=scores,
        elapsed=time.perf_counter() - start,
        audio_seconds=duration,
        seconds=seconds,
        rtf=seconds / duration,
        records_sha=checksum(out / "records.jsonl"),
        source_sha=source_id(SRC, CFG, Path(__file__)),
    )
    save(out / "result.json", result)
    print("VALIDATION_OK", checksum(out / "result.json"), merged_score, scores["macro_f1"])


if __name__ == "__main__":
    os.umask(0o077)
    stage, mode, device = sys.argv[1:]
    D2SHA = pin("D2") if mode == "val" else None
    PAG, PAGSHA = model_arguments("PAGCT")
    VA, VASHA = model_arguments("VA")
    folder = RUNS / safe_name(stage)
    assert (
        stage.startswith("pagct-")
        and folder.is_dir()
        and folder.resolve() == folder
        and mode in ("smoke", "val")
    )
    assert not LOCK.exists() and not LOCK.is_symlink() and not any(folder.iterdir())
    assert folder.stat().st_uid == os.getuid() and folder.stat().st_mode & 0o077 == 0
    assert device == "cpu" or mode == "val"
    torch.set_num_threads(4 if mode == "val" else 2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(6416)
    from contextlib import contextmanager

    @contextmanager
    def cpu():
        with (ROOT / "gpu.lock").open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available()
            yield torch.device("cpu")

    from train import gpu

    assert device in ("cpu", "cuda")
    with cpu() if device == "cpu" else gpu() as dev:
        SRC = reviewed_sources()
        legacy = load_inference(SRC)
        state = init(dev)
        if mode == "smoke":
            smoke(state)
        else:
            validate(state, folder)
