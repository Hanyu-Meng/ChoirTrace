"""One frozen PawCT-base pass on the ChoirTrace synthetic validation fold only."""

from pathlib import Path
import itertools, fcntl, json, math, os, sys, time, collections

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
from metrics import evaluate, _canonical

CFG = HERE / "pawct-base.json"
KEYS = ("frame_output", "onset_output", "offset_output")
D2 = RUNS / "d201/val_greedy/result.json"


def save(p, x):
    with p.open("x") as f:
        json.dump(x, f, allow_nan=False)


def init(device):
    from omegaconf import OmegaConf

    assert checksum(PAW) == PAWSHA
    cfg = OmegaConf.merge(OmegaConf.load(SRC / "config.yaml"), read(CFG)["public_code_overrides"])
    cfg.exp.cuda = device.type == "cuda"
    cfg.exp.allow_unsafe_legacy_checkpoint_load = False
    cfg.exp.batch_size = 4 if cfg.exp.cuda else 1
    assert (
        cfg.model.arch == "pawct" and cfg.choral.enable and cfg.choral.target_assignment == "part_name"
    )
    assert (
        tuple(cfg.choral.voice_names) == tuple("SATB")
        and cfg.choral.apply_presence_gate
        and cfg.choral.use_presence_head
    )
    assert (
        not cfg.choral.use_per_voice_thresholds
        and cfg.choral.assignment_module == "heads"
        and cfg.choral.voice_interaction_module == "none"
    )
    assert cfg.post.post_processor_type == "regression"
    assert (cfg.post.frame_threshold, cfg.post.onset_threshold, cfg.post.offset_threshold) == (
        0.05,
        0.01,
        0.01,
    )
    net = legacy.ChoralAMTTranscriber(cfg, str(PAW))
    assert (
        net.checkpoint_identity["sha256"] == PAWSHA
        and not net.checkpoint_load_report.missing_keys
        and not net.checkpoint_load_report.unexpected_keys
    )
    assert len(net.model.state_dict()) == 115 and net.device.type == device.type
    net.model.eval()
    assert all(bool(torch.isfinite(t).all()) for t in net.model.parameters())
    assert SR == 24000 and cfg.feature.sample_rate == 16000 and cfg.feature.frames_per_second == 100
    settings = dict(
        voices="SATB",
        apply_presence_gate=True,
        post_processor="regression",
        thresholds=[0.05, 0.01, 0.01],
        batch_size=int(cfg.exp.batch_size),
    )
    print("loaded", settings, device, "strict model OK", torch.__version__, np.__version__)
    return net, settings, device


@torch.no_grad()
def streams(w, net):
    # Same padding, enframe, forward and stitching as transcribe(). Skip only the unused merged MIDI.
    n = len(w)
    size = net.segment_samples
    audio = np.pad(w[None, :], ((0, 0), (0, (-n) % size)), mode="constant")
    segments = net.enframe(audio, is_audio=True)
    out = legacy.forward(net.model, segments, batch_size=net.cfg.exp.batch_size)
    frames = int(round(n / 16000 * 100)) + 1
    v = {k: net.stitch_output(out["voice_" + k], frames) for k in KEYS}
    assert all(a.shape == (frames, 4, 88) and np.isfinite(a).all() for a in v.values())
    return v


def decode(v, net):
    # Presence gating happens inside the published forward pass. No label assignment or re-gating.
    est = []
    bad = 0
    for i, f in enumerate("SATB"):
        raw = net.post_processor.output_dict_to_midi_events({k: v[k][:, i, :].copy() for k in KEYS})[0]
        for e in raw:
            t, a, b = float(e["midi_note"]), float(e["onset_time"]), float(e["offset_time"])
            assert (
                math.isfinite(t)
                and math.isfinite(a)
                and math.isfinite(b)
                and t.is_integer()
                and 0 <= t <= 127
            )
            if 0 <= a < b:
                est.append((f, int(t), a, b))
            else:
                bad += 1
    _canonical(est, False)
    return est, bad


def signal(wav):
    return np.ascontiguousarray(resample_poly(wav, 2, 3), dtype=np.float32)


@torch.no_grad()
def predict(wav, net, settings, device):
    return decode(streams(signal(wav), net), net)


@torch.no_grad()
def smoke(state):
    net, _, device = state
    assert device.type == "cpu"
    protocol()
    train = subset("train", {})
    try:
        clips = [w[12 * SR : 32 * SR] for _, _, w, _, _ in itertools.islice(train, 2)]
    finally:
        train.close()
    assert len(clips) == 2 and all(len(w) == 20 * SR for w in clips)
    counts = []
    for idx, clip in enumerate(clips):
        w = signal(clip)
        start = time.perf_counter()
        v = streams(w, net)
        est, bad = decode(v, net)
        print(
            "train_s",
            round(time.perf_counter() - start, 3),
            "voices",
            dict(collections.Counter(x[0] for x in est)),
            "bad",
            bad,
        )
        if idx == 0:
            native = net.transcribe(w)["output_dict"]
            assert all(np.array_equal(v[k], native["voice_" + k]) for k in KEYS)
            assert decode({k: native["voice_" + k] for k in KEYS}, net) == (est, bad)
        counts.append(len(est))
    assert sum(counts) > 0
    print("SMOKE_OK native SATB tensors and notes verified", counts)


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
            counts.update(
                dict(
                    empty=int(not est),
                    invalid_duration=bad,
                    notes=len(est),
                    duplicate_onset=len(est) - len(_canonical(est, True)),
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
    assert abs(audit["audio_seconds"] - duration) < 0.001 and protocol() == info and not LOCK.exists()
    scores = evaluate(pairs)
    assert (
        scores["recordings"] == 98
        and scores["families"] == list("SATB")
        and scores["micro"]["onset"]["reference"] == 44874
    )
    assert (
        abs(scores["macro_f1"] - sum(scores["per_family"][f]["onset"]["f1"] for f in "SATB") / 4)
        < 1e-10
    )
    result = dict(
        fold="val",
        settings=state[1],
        device=str(state[2]),
        pawct=PAWSHA,
        protocol=info,
        reference=D2SHA,
        work_count=97,
        excluded=failures,
        diagnostics=dict(counts),
        assigned=scores,
        elapsed=time.perf_counter() - start,
        audio_seconds=duration,
        seconds=seconds,
        rtf=seconds / duration,
        records_sha=checksum(out / "records.jsonl"),
        source_sha=source_id(SRC, CFG, Path(__file__)),
    )
    save(out / "result.json", result)
    print(
        "VALIDATION_OK",
        checksum(out / "result.json"),
        scores["macro_f1"],
        scores["voice_agnostic_micro_f1"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    stage, mode, device = sys.argv[1:]
    D2SHA = pin("D2") if mode == "val" else None
    PAW, PAWSHA = model_arguments("PAWCT")
    folder = RUNS / safe_name(stage)
    assert (
        stage.startswith("pawct-")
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
