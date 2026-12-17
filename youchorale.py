"""Read the 40 YouChorale validation recordings in PawCT's work-disjoint v1 split.

Run python -B youchorale.py ROOT for a read-only annotation and coverage audit.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import pickletools
import re
import struct
import subprocess

PROTOCOL = Path(__file__).resolve().parent / "protocols"
VALID_HASH = "32913ce955b3826c85372cffd31f1be8d94aaf0877d5a53a66d6034ca7e9bbfb"
AUDIO = {".m4a", ".mp3", ".wav", ".flac"}
ALIASES = {name: family for family, names in zip(
    "SATB", ("s sop soprano", "a alt alto", "t ten tenor", "b bass")
) for name in names.split()}


def valid_ids():
    data = (PROTOCOL / "valid.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != VALID_HASH:
        raise ValueError("YouChorale validation manifest checksum mismatch")
    return tuple(json.loads(data))


def _pairs(root):
    wanted = valid_ids()
    by_id = {rid: {} for rid in wanted}
    for folder, suffixes in (("audio", AUDIO), ("note", {".json", ".pkl"})):
        for p in (Path(root) / folder).iterdir():
            if p.stem in by_id and p.suffix.lower() in suffixes and p.is_file():
                if folder in by_id[p.stem]:
                    raise ValueError(f"Ambiguous {folder} for {p.stem}")
                by_id[p.stem][folder] = p
    missing = [f"{folder}/{rid}" for rid in wanted for folder in ("audio", "note")
               if folder not in by_id[rid]]
    if missing:
        raise FileNotFoundError("Incomplete YouChorale validation split: " + ", ".join(missing))
    return [(rid, files["audio"], files["note"]) for rid, files in by_id.items()]


def _duration(path):
    seconds = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "stream=duration", "-of", "default=nw=1:nk=1", str(path.resolve())
    ], text=True, timeout=30)
    return float(seconds)


# The local annotations use Python lists and dictionaries with NumPy scalars.
# Decode only those data opcodes. No Unpickler, imports or callables from input.
_DTYPE, _SCALAR = object(), object()
_ALLOWED = {("numpy", "dtype"): _DTYPE, ("numpy.core.multiarray", "scalar"): _SCALAR,
            ("numpy._core.multiarray", "scalar"): _SCALAR}


class _Numeric:
    def __init__(self, args):
        self.code = {"f8": "d", "f4": "f", "i8": "q", "i4": "i"}[args[0]]
        self.order = None


def _parse(raw):
    stack, marks, memo = [], [], []
    for op, arg, pos in pickletools.genops(raw):
        name = op.name
        if name in ("PROTO", "FRAME"):
            continue
        if name in ("BININT", "BININT1", "BININT2", "BINFLOAT", "LONG1",
                    "BINUNICODE", "SHORT_BINUNICODE", "SHORT_BINBYTES", "NONE"):
            stack.append(arg)
        elif name in ("NEWTRUE", "NEWFALSE"):
            stack.append(name == "NEWTRUE")
        elif name == "MEMOIZE":
            memo.append(stack[-1])
        elif name in ("BINGET", "LONG_BINGET"):
            if isinstance(memo[arg], (dict, list)):
                raise ValueError("Unexpected shared container in note data")
            stack.append(memo[arg])
        elif name == "MARK":
            marks.append(len(stack))
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name in ("TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "SETITEMS",
                      "SETITEM", "APPEND", "APPENDS"):
            arity = {"TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3, "SETITEM": 2, "APPEND": 1}
            start = len(stack) - arity[name] if name in arity else marks.pop()
            items = stack[start:]
            del stack[start:]
            if name.startswith("TUPLE"):
                stack.append(tuple(items))
            elif name.startswith("APPEND") and isinstance(stack[-1], list):
                stack[-1].extend(items)
            elif name.startswith("SETITEM") and isinstance(stack[-1], dict):
                for i in range(0, len(items), 2):
                    key = items[i]
                    if not isinstance(key, str) or key in stack[-1]:
                        raise ValueError("Invalid or duplicated label")
                    stack[-1][key] = items[i + 1]
            else:
                raise ValueError("Invalid note container")
        elif name == "STACK_GLOBAL":
            attr, module = stack.pop(), stack.pop()
            if (module, attr) not in _ALLOWED:
                raise ValueError("Unsupported pickle global")
            stack.append(_ALLOWED[module, attr])
        elif name == "REDUCE":
            args, tag = stack.pop(), stack.pop()
            if tag is _DTYPE and isinstance(args, tuple) and len(args) == 3:
                stack.append(_Numeric(args))
            elif tag is _SCALAR and isinstance(args, tuple) and len(args) == 2:
                dtype, data = args
                if not isinstance(dtype, _Numeric) or not dtype.order or not isinstance(data, bytes):
                    raise ValueError("Invalid numeric scalar")
                fmt = dtype.order + dtype.code
                if len(data) != struct.calcsize(fmt):
                    raise ValueError("Invalid scalar size")
                stack.append(struct.unpack(fmt, data)[0])
            else:
                raise ValueError("Unexpected pickle reduction")
        elif name == "BUILD":
            state = stack.pop()
            if (not isinstance(stack[-1], _Numeric) or not isinstance(state, tuple)
                    or len(state) != 8 or state[1] not in ("<", ">")):
                raise ValueError("Unsupported dtype state")
            stack[-1].order = state[1]
        elif name == "STOP" and pos == len(raw) - 1 and len(stack) == 1 and not marks:
            return stack[0]
        else:
            raise ValueError(f"Unsupported note opcode {name}")
    raise ValueError("Incomplete note annotation")


def _events(bars, seconds):
    """Project same-voice attacks on the fixed 100 Hz reference grid."""
    if not isinstance(bars, list) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a list of measures and positive audio duration")
    merged = {}
    total = dropped = clipped = 0
    for measure in bars:
        if not isinstance(measure, dict):
            raise ValueError("Invalid measure")
        for key, rows in measure.items():
            if not isinstance(key, str):
                raise ValueError("Invalid label")
            if key.strip().lower() == "measure":
                continue
            name = re.sub(r"[\s_.-]+", "", key).lower()
            family = ALIASES.get(name.rstrip("0123456789"))
            if not isinstance(rows, list) or (rows and not family):
                raise ValueError(f"Invalid SATB annotation for {key!r}")
            for row in rows:
                if not isinstance(row, (list, tuple)) or len(row) < 5:
                    raise ValueError(f"Malformed {key} note")
                if not all(type(row[i]) in (int, float, str) for i in (0, 3, 4)):
                    raise ValueError(f"Malformed {key} note fields")
                pitch, start, end = (float(row[i]) for i in (0, 3, 4))
                if not (pitch.is_integer() and 21 <= pitch <= 108
                        and math.isfinite(start) and start < end and math.isfinite(end)):
                    raise ValueError(f"Invalid {key} note pitch or interval")
                total += 1
                if total > 100_000:
                    raise ValueError("Excessive note count")
                if start < 0 or start >= seconds:
                    dropped += 1
                    continue
                if end > seconds:
                    clipped += 1
                    end = seconds
                index = (family, int(pitch), round(start * 100))
                first, last = merged.get(index, (start, end))
                merged[index] = min(first, start), max(last, end)
    if not merged:
        raise ValueError("No audible SATB notes")
    events = [(voice, pitch, s, e) for (voice, pitch, _), (s, e) in merged.items()]
    events.sort(key=lambda x: (x[2], x[0], -x[1], x[3]))
    return events, dict(raw=total, dropped=dropped, clipped=clipped, canonical=len(events))


def _load(root, duration_fn):
    for rid, audio, note in _pairs(root):
        try:
            with note.open("rb") as f:
                raw = f.read(8_000_001)
            if len(raw) > 8_000_000:
                raise ValueError("Annotation file too large")
            bars = json.loads(raw) if note.suffix.lower() == ".json" else _parse(raw)
            events, stats = _events(bars, float(duration_fn(audio)))
        except (ValueError, IndexError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid YouChorale input for {rid}: {exc}") from exc
        yield rid, audio, events, stats


def load_valid(root, duration_fn=_duration):
    """Yield (recording_id, audio_path, [(SATB family, MIDI, onset_s, offset_s), ...])."""
    for rid, audio, notes, _ in _load(root, duration_fn):
        yield rid, audio, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    counts = {rid: stats for rid, _, _, stats in _load(args.root, _duration)}
    totals = {k: sum(s[k] for s in counts.values()) for k in next(iter(counts.values()))}
    print(json.dumps(dict(valid_sha256=VALID_HASH, recordings=len(counts),
                          totals=totals, by_id=counts), indent=2))
    if totals["raw"] != 28_002:
        raise SystemExit("Raw validation note count differs from the PawCT audit")


if __name__ == "__main__":
    main()
