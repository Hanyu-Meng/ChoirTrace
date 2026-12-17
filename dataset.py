"""Read curated synthetic ZIP members without extracting or adjusting evaluation targets.

Only unambiguous part mappings are eligible. On train, failed stem QA masks the
corresponding voice in all objectives, including presence. A voice truly absent
from a fully mapped arrangement remains a valid negative.
"""
from collections import defaultdict
import csv
import io
import json
from pathlib import PurePosixPath
import re
import zipfile

import mido
import numpy as np

from alignment import assess
from frontend import LABELS, MIN_PITCH, PART, PITCHES, SR, read_audio


class Skipped(ValueError):
    """Song annotation or quality gate failed. Log separately from I/O errors."""


def _require(condition, reason):
    if not condition:
        raise Skipped(reason)


# Explicit names only. Avoid guessing historical voice names from pitch.
_FAMILIES = {
    key: family for family, names in (
        ("S", "s soprano sopran"), ("A", "a alto alt"),
        ("T", "t tenor tenore"), ("B", "b bass basso"),
    ) for key in names.split()
}
_ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5"}
_AUX = {"accomp", "accompaniment", "instrumental", "instrument", "piano", "keyboard"}


def _role(name):
    m = re.fullmatch(r"([a-z]+?)[ _-]*(\d+|iii|ii|iv|i|v)?", str(name).strip().casefold())
    if m is None or m[1] not in _FAMILIES:
        return None
    return _FAMILIES[m[1]], _ROMAN.get(m[2], m[2])


def _label(name):
    role = _role(name)
    _require(role is not None, "ambiguous_voice_name")
    label = role[0] + (role[1] or "1")
    _require(label in PART, "unsupported_voice_number")
    return label


def _match(parts, names, sid):
    """Return canonical label -> (relative stem name, relative MIDI name)."""
    _require(isinstance(parts, list) and all(isinstance(p, dict) for p in parts), "invalid_parts")
    prefix = sid + "_"
    audio = {n for n in names if n.lower().endswith(".mp3") and n != prefix+"master.mp3"}
    mids = {n for n in names if n.lower().endswith(".mid")}
    _require(len(audio) == len(mids) == len(parts), "part_count_mismatch")
    recorded = {}
    for n in sorted(audio):
        _require(n.startswith(prefix), "stem_id_mismatch")
        tag = n[len(prefix):-4]
        if tag.casefold() in _AUX:
            continue
        label = _label(tag)
        _require(label not in recorded, "duplicate_stem_label")
        recorded[label] = n
    result = {}
    used = set()
    for p in parts:
        midi = p.get("midi_file")
        _require(isinstance(midi, str) and midi in mids, "missing_or_duplicate_midi")
        mids.remove(midi)
        declared = p.get("audio_file") or ""
        _require(isinstance(declared, str) and (not declared or declared in audio), "unknown_audio_file")
        kind = str(p.get("part_kind") or "").strip().casefold()
        if kind in _AUX or str(p.get("voice_label", "")).casefold() in _AUX:
            _require(declared and declared[len(prefix):-4].casefold() in _AUX, "ambiguous_accompaniment")
            _require(declared not in used, "duplicate_accompaniment")
            used.add(declared)
            continue
        _require(kind in ("", "vocal", "voice"), "unknown_part_kind")
        # Legacy names such as 03_Tenor_2.mid or 02_Alto_P2.mid.
        hint = re.sub(r"^\d+_", "", PurePosixPath(midi).stem)
        hint = re.sub(r"_P\d+$", "", hint, flags=re.I)
        file_role = _role(hint) or _role(hint.split("_")[0])
        cues = [_role(p.get("detected_voice")), _role(p.get("voice_label")), file_role]
        if declared:
            cues.append(_role(declared[len(prefix):-4]))
        roles = [r for r in cues if r is not None]
        families = {r[0] for r in roles}
        indices = {r[1] for r in roles if r[1]}
        _require(len(families) == 1 and len(indices) <= 1, "conflicting_voice_roles")
        family = families.pop()
        if not indices:
            # No assignment by row order if a part is divided.
            _require(sum(v[0] == family for v in recorded) == 1, "ambiguous_divisi")
        label = family + (indices.pop() if indices else "1")
        _require(label in recorded and label not in result, "unpaired_voice")
        stem = recorded[label]
        _require(not declared or declared == stem, "audio_label_mismatch")
        _require(stem not in used, "duplicate_audio")
        used.add(stem)
        result[label] = (stem, midi)
    _require(result and used == audio and set(result) == set(recorded), "unmatched_parts")
    return result


def read_notes(raw):
    """Use the MIDI tempo map, including tempo changes in a conductor track."""
    notes, opened = [], {}
    try:
        midi = mido.MidiFile(file=io.BytesIO(raw))
        _require(midi.type in (0, 1) and midi.ticks_per_beat > 0, "unsupported_midi")
        seconds = 0.0
        events = []
        for event in midi:
            seconds += event.time
            if event.type not in ("note_on", "note_off"):
                continue
            events.append((seconds, bool(event.type == "note_on" and event.velocity), event))
        # ACE MIDI commonly emits on then off on the same tick for repeated pitches.
        # Release the previous note first. Real overlaps still fail closed.
        events.sort(key=lambda item: item[:2])
        for seconds, is_start, event in events:
            key = (event.channel, event.note)
            if is_start:
                _require(key not in opened, "overlapping_same_pitch")
                opened[key] = seconds
            else:
                _require(key in opened, "unmatched_note_off")
                start = opened.pop(key)
                _require(seconds > start, "zero_duration_note")
                _require(MIN_PITCH <= event.note < MIN_PITCH + PITCHES, "pitch_out_of_range")
                notes.append((event.note, start, seconds))
    except Skipped:
        raise
    except (EOFError, OSError, ValueError, OverflowError, IndexError, KeyError) as e:
        raise Skipped("invalid_midi") from e
    _require(notes and not opened, "empty_or_unfinished_midi")
    return sorted(notes, key=lambda n: (n[1], n[2], n[0]))


class ChoirArchive:
    """One handle per process. External validation is handled independently."""

    def __init__(self, zip_path, csv_path):
        self._rows = defaultdict(list)
        self._by_id = {}
        groups = {}
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                sid, split = row["song_id"], row["split"]
                if not sid.isdecimal() or sid in self._by_id:
                    raise ValueError("Invalid or duplicate song_id")
                if split not in ("train", "val", "test", "excluded"):
                    raise ValueError("Unexpected partition")
                if groups.setdefault(row["group_id"], split) != split:
                    raise ValueError("Work appears in multiple partitions")
                self._by_id[sid] = row
                self._rows[split].append(row)
        self._zip = zipfile.ZipFile(zip_path)
        self._members = defaultdict(set)
        for path in self._zip.namelist():
            bits = path.split("/")
            if len(bits) == 3 and bits[0] == "organized_mp3_200" and bits[1] in self._by_id:
                self._members[bits[1]].add(bits[2])

    def rows(self, split):
        if split not in ("train", "val", "test"):
            raise ValueError("Expected train, val or test")
        return [dict(row) for row in self._rows[split]]

    def close(self):
        self._zip.close()

    def read_member(self, path):
        """Read one exact ZIP member as bytes, never extract to the filesystem."""
        return self._zip.read(path)

    def stem(self, song, label):
        _require(song["qc"]["split"] == "train", "held_out_stem")
        _require(label in song["stems"], "invalid_stem_label")
        return read_audio(self._zip.read(song["stems"][label]))

    def song(self, row):
        sid, split = row["song_id"], row["split"]
        if split == "excluded" or self._by_id.get(sid) != row:
            raise ValueError("Row is excluded or differs from the split CSV")
        _require(row["review_part_map"] == "0", "review_part_map")
        prefix = f"organized_mp3_200/{sid}/"
        if row["master"] != prefix + sid + "_master.mp3" or row["manifest"] != prefix + "manifest.json":
            raise ValueError("Wrong master or manifest path")
        metadata = json.loads(self._zip.read(row["manifest"]))
        mapping = _match(metadata.get("parts"), self._members[sid], sid)
        _require(len(mapping) == int(row["parts"]), "manifest_csv_mismatch")
        audio = read_audio(self._zip.read(row["master"]))
        duration = len(audio) / SR
        valid = np.ones(len(LABELS), dtype=bool)
        notes, stems, checks, invalid = [], {}, {}, []
        for label, (wav_file, midi_file) in sorted(mapping.items()):
            events = read_notes(self._zip.read(prefix + midi_file))
            if split == "train":
                stem = read_audio(self._zip.read(prefix + wav_file))
                if abs(len(stem) - len(audio)) > .1 * SR:
                    qa = dict(ok=False, reason="stem_length_mismatch", shift_sec=0.)
                else:
                    qa = assess(stem, SR, events)
                del stem
                checks[label] = qa
                if qa["ok"]:
                    shift = qa["shift_sec"]
                    shifted = [(p, max(0., a+shift), min(duration, b+shift)) for p,a,b in events]
                    if any(b <= a for p,a,b in shifted):
                        qa = dict(qa, ok=False, reason="shift_out_of_bounds", shift_sec=0.)
                        checks[label] = qa
                if not qa["ok"]:
                    valid[PART[label]] = False
                    invalid.append(label)
                    continue
                events = shifted
                stems[label] = prefix + wav_file
            else:
                # No stem reads, shift fitting or alteration of evaluation times.
                _require(max(b for _, _, b in events) <= duration + .1, "reference_exceeds_audio")
            notes.extend((label, p, a, b) for p,a,b in events)
        _require(notes, "no_qualified_labels")
        qc = dict(song_id=sid, split=split, per_voice=checks, invalid_voices=invalid,
                  supervised_parts=len(mapping)-len(invalid))
        return dict(audio=audio, notes=sorted(notes, key=lambda n: (n[2], n[0], n[1])),
                    voice_valid=valid, stems=stems, qc=qc)

