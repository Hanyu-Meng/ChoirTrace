"""Read only the eligible training rows of the sealed CT-Score inventory.

Inputs are symbolic part MIDIs with their own tempo maps, not decoded audio.
The effective tempo spans tick zero through the last performed note-off.
This includes initial silence and skips trailing non-musical metadata.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import mido
from score_read import _label, read_score


def _part(raw, family):
    """Return (notes in seconds, last note-off seconds, last note-off quarters)."""
    midi = mido.MidiFile(file=BytesIO(raw))
    ppq = midi.ticks_per_beat
    if midi.type not in (0, 1) or ppq <= 0:
        raise ValueError("Unsupported MIDI clock or asynchronous tracks")
    tempo = 500_000
    tick = elapsed = 0
    events = []
    # Accumulate integer tick * microsecond products. Convert to seconds
    # only at a note event. All conductor-track tempo changes are included.
    for msg in mido.merge_tracks(midi.tracks):
        tick += msg.time
        elapsed += msg.time * tempo
        if msg.type == "set_tempo":
            if msg.tempo <= 0:
                raise ValueError("Invalid MIDI tempo")
            tempo = msg.tempo
        elif msg.type in ("note_on", "note_off"):
            attack = msg.type == "note_on" and msg.velocity > 0
            events.append((tick, attack, msg.channel, msg.note, elapsed))

    notes, active = [], {}
    # Process releases before same-tick reattacks, as in the v1 check.
    for tick, attack, channel, pitch, elapsed in sorted(events):
        key = channel, pitch
        seconds = elapsed / (ppq * 1_000_000)
        if attack:
            if key in active:
                raise ValueError("Overlapping MIDI pitch")
            active[key] = seconds
        else:
            start = active.pop(key, None)
            if start is None or start >= seconds:
                raise ValueError("Unmatched or nonpositive MIDI note")
            notes.append((family, pitch, start, seconds))
    if active or not notes:
        raise ValueError("Missing MIDI note or release")
    return notes, seconds, tick / ppq


def load_training(z, rows, prior):
    """Yield one v2 calibration item per v1-eligible work recording.

    Callers verify the sealed hashes, counts and IDs of the training fold.
    Validate the fold again before reading any member of the open ZIP.
    """
    if any(not sid.isdecimal() or row["song_id"] != sid or row["split"] != "train"
           for sid, row in rows.items()):
        raise ValueError("Training rows only")
    if len(prior) != len(rows) or {m["id"] for m in prior} != set(rows):
        raise ValueError("Training inventory changed")
    for meta in prior:
        if meta["status"] != "eligible":
            continue
        sid = meta["id"]
        row = rows[sid]
        root = "organized_mp3_200/" + sid + "/"
        if (row["manifest"] != root + "manifest.json" or row["review_part_map"] != "0"
                or not row["group_id"]):
            raise ValueError("Invalid training manifest or part mapping")
        manifest = json.loads(z.read(row["manifest"]))
        xml = z.read(root + "choral_music_score.xml")
        digest = sha256(xml).hexdigest()
        declared = manifest.get("source_xml_sha256")
        if digest != meta["sha"] or (declared and declared != digest):
            raise ValueError("Source XML digest changed")
        score = read_score(xml, manifest)
        if (score["meter"] != meta["meter"] or sorted(score["part_families"]) != sorted("SATB")
                or set(score["flags"]) - {"pickup", "short_final", "tuplet"}):
            raise ValueError("Training score structure changed")
        parts = {}
        for p in manifest["parts"]:
            name = p["midi_file"]
            voice = _label(p.get("detected_voice")) or _label(p.get("voice_label"))
            if (not voice or voice in parts or Path(name).name != name or "\\" in name
                    or not name.lower().endswith(".mid") or name in parts.values()):
                raise ValueError("Invalid part MIDI mapping")
            parts[voice] = name
        if set(parts) != set("SATB"):
            raise ValueError("Expected one MIDI per SATB family")
        notes = []
        endpoints = []
        for voice in "SATB":
            events, seconds, quarters = _part(z.read(root + parts[voice]), voice)
            notes.extend(events)
            endpoints.append((seconds, quarters))
        # Use a single elapsed span. Summing parts would count simultaneous
        # music repeatedly and overweight sections with longer-sounding parts.
        seconds, quarters = max(endpoints)
        notes.sort(key=lambda n: (n[2], n[0], n[1], n[3]))
        yield dict(id=sid, work=row["group_id"], meter=meta["meter"],
                   qpm=60 * quarters / seconds, notes=notes, bars=score["bars"])
