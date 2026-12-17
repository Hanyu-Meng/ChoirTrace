"""Export a reviewable ChoirTrace dashboard snapshot with Python 3.9+.

    python3 tools/export_runs.py --runs runs --output /tmp/choirtrace-runs.json

Use --output - to pipe JSON to a separate review step. Re-run after a training
or evaluation update. No network calls, uploads or checkpoint reads. The
published state is the last recorded state, not a process-liveness check.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


FOLDS = ("val", "you", "test")
MAX_POINTS = 120
PUBLIC_ID = re.compile(
    r"(?:(?:cf)?(?:base|aligned|mixture|shifted|smoke)"
    r"|[a-d][12](?:smoke|mixture|shifted|anonymous|unmasked)?)[0-9]{1,4}",
    re.ASCII | re.IGNORECASE,
)


def public_id(name, arm):
    # Run names can include people, hostnames or credentials. Preserve only the
    # short scientific naming convention, even for otherwise valid filenames.
    if PUBLIC_ID.fullmatch(name):
        return name
    return arm + "-" + hashlib.sha256(name.encode("ascii")).hexdigest()[:12]


def integer(value, minimum=0, maximum=100_000):
    if type(value) is int and minimum <= value <= maximum:
        return value
    return None


def number(value, maximum=1e12):
    # Reject booleans, numeric strings, infinities and NaN.
    if type(value) in (int, float) and 0 <= value <= maximum:
        return value
    return None


def parse(raw):
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def document(path):
    if path.is_symlink() or not path.is_file():
        return {}
    return parse(path.read_bytes())


def identify(cfg):
    mode = cfg.get("mode")
    decoder = cfg.get("decoder")
    part = "1" if mode == "base" else "2"
    if decoder in ("tcn", "conformer"):
        if mode in ("base", "aligned", "mixture", "shifted"):
            return ("A" if decoder == "tcn" else "B") + part
    if decoder == "muscriptor-small" and cfg.get("arm") in ("C" + part, "D" + part):
        if mode in ("base", "aligned", "mixture", "shifted", "anonymous", "unmasked"):
            return cfg["arm"]
    return None


def progress(path, status, total):
    """The flushed step log can be newer than the periodic status file."""
    current = integer(status.get("step"), maximum=total)
    losses = {}
    last = current
    if path.is_file() and not path.is_symlink():
        with path.open("rb") as stream:
            for line in stream:
                row = parse(line)
                step = integer(row.get("step"), 1, total)
                if step is None or row.get("steps", total) != total:
                    continue
                last = max(last or 0, step)
                loss = number(row.get("loss"))
                if loss is not None:
                    losses[step] = loss
    loss = number(status.get("loss"))
    if current is not None and loss is not None:
        losses[current] = loss
    keys = sorted(losses)
    if len(keys) > MAX_POINTS:
        keys = [keys[i * (len(keys) - 1) // (MAX_POINTS - 1)] for i in range(MAX_POINTS)]
    return last, losses.get(last), [{"step": k, "loss": losses[k]} for k in keys]


def results(directory, cfg, status):
    """Only finished summaries bound to the same run and checkpoint qualify."""
    digest = status.get("checkpoint")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        return
    presets = ("greedy",) if cfg["decoder"] == "muscriptor-small" else (
        "default", "sensitive", "strict"
    )
    for fold in FOLDS:
        for preset in presets:
            folder = directory / (fold + "_" + preset)
            if folder.is_symlink():
                continue
            row = document(folder / "result.json")
            if (row.get("run") != directory.name or row.get("fold") != fold
                    or row.get("checkpoint") != digest or row.get("data") != cfg.get("data")):
                continue
            if any(row[k] != cfg.get(k) for k in ("decoder", "arm", "mode", "seed", "steps")
                   if k in row):
                continue
            scores = row.get("scores")
            if not isinstance(scores, dict):
                continue
            count = integer(scores.get("recordings"), 1, 1000)
            if count is None or (fold == "you" and count != 40):
                continue
            if "records" in row and (not isinstance(row["records"], list)
                                     or len(row["records"]) != count):
                continue
            yield dict(fold=fold, preset=preset, recordings=count,
                       macroF1=number(scores.get("macro_f1"), 1),
                       offsetF1=number(scores.get("macro_offset_f1"), 1),
                       presenceF1=number(scores.get("presence_f1"), 1),
                       agnosticF1=number(scores.get("voice_agnostic_micro_f1"), 1),
                       rtf=number(row.get("rtf")), peakMiB=number(row.get("peak_mib")))


def summarize(directory):
    name = directory.name
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", name):
        return None
    cfg = document(directory / "config.json")
    status = document(directory / "status.json")
    arm = identify(cfg)
    state = status.get("state")
    steps = integer(cfg.get("steps"), 1)
    if (not arm or cfg.get("run") != name or state not in ("running", "done", "failed")
            or steps is None or status.get("steps", steps) != steps):
        return None
    if state == "done" and integer(status.get("step")) != steps:
        return None
    smoke = bool(cfg.get("limit") or cfg.get("smoke") or cfg.get("synthetic")
                 or (arm[0] in "CD" and steps < 100))
    step, loss, curve = progress(directory / "steps.jsonl", status, steps)
    scores = list(results(directory, cfg, status)) if state == "done" and not smoke else []
    return dict(id=public_id(name, arm), arm=arm, mode=cfg["mode"], state=state,
                step=step, steps=steps, seed=integer(cfg.get("seed"), 0, 2**53 - 1),
                smoke=smoke, loss=loss, curve=curve, results=scores)


def snapshot(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a real runs directory")
    rows = []
    for directory in root.iterdir():
        if directory.is_symlink() or not directory.is_dir():
            continue
        run = summarize(directory)
        if run is not None:
            rows.append(run)
    return sorted(rows, key=lambda row: (row["arm"], row["id"]))


def export(root, output):
    data = json.dumps(snapshot(root), indent=2, allow_nan=False) + "\n"
    if output == "-":
        sys.stdout.write(data)
        return
    path = Path(output)
    if path.is_symlink() or path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a separate output location")
    if path.is_file() and path.read_bytes() == data.encode():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Avoid half-written snapshots if another process reads the dashboard.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data.encode())
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", required=True, help="Review JSON file outside runs, or - for stdout")
    args = parser.parse_args()
    try:
        export(args.runs, args.output)
    except (OSError, ValueError):
        parser.exit(1, "Export failed. Check input and output locations and permissions.\n")


if __name__ == "__main__":
    main()
