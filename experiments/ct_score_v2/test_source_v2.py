"""Synthetic in-memory training fixtures for the CT-Score v2 reader."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

import mido

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ct_score")]
from score_xml_v2 import to_xml
from train_source_v2 import _part, load_training


def encode(midi):
    out = BytesIO()
    midi.save(file=out)
    return out.getvalue()


def performance(pitch, ppq=480, end=8):
    m = mido.MidiFile(type=1, ticks_per_beat=ppq)
    conductor = m.add_track()
    # 4 quarters at 60 QPM, then 4 at 120 QPM -> 6 s, effective 80 QPM.
    conductor.append(mido.MetaMessage("set_tempo", time=0, tempo=1_000_000))
    conductor.append(mido.MetaMessage("set_tempo", time=4*ppq, tempo=500_000))
    conductor.append(mido.MetaMessage("end_of_track", time=20*ppq))
    t = m.add_track()
    t.append(mido.Message("note_on", note=pitch, velocity=80, time=ppq))
    t.append(mido.Message("note_on", note=pitch, velocity=0, time=(end-1)*ppq))
    return encode(m)


def fixture(*, legacy=False, bad_path=False, bad_hash=False, extra_split="train"):
    rows = {}
    for sid, split in (("7", "train"), ("9", extra_split)):
        rows[sid] = dict(song_id=sid, split=split, group_id="work-" + sid,
                         review_part_map="0", manifest=f"organized_mp3_200/{sid}/manifest.json")
    pitches = (72, 65, 57, 48)
    notes = [(f, p, 1, 7 if f != "A" else 3) for f, p in zip("SATB", pitches)]
    xml = to_xml(dict(meter="4/2", bars=[0, 8], bpm=216, notes=notes))
    digest = sha256(xml).hexdigest()
    prior = [dict(id="7", status="eligible", meter="4/2", sha=digest),
             dict(id="9", status="structure")]
    path = "organized_mp3_200/7/"
    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr(path + "choral_music_score.xml", xml)
        parts = []
        for i, (f, p) in enumerate(zip("SATB", pitches), 1):
            name = f + ".mid"
            z.writestr(path + name, performance(p, ppq=240*i, end=4 if f == "A" else 8))
            parts.append(dict(part_id="P" + str(i), voice_label=f, midi_file=name))
        if bad_path:
            parts[-1]["midi_file"] = "../B.mid"
        manifest = dict(parts=parts[::-1])
        if not legacy:
            manifest["source_xml_sha256"] = "wrong" if bad_hash else digest
        z.writestr(rows["7"]["manifest"], json.dumps(manifest))
        # Deliberately no members for the ineligible row.
    return ZipFile(archive), rows, prior


class TrainingSourceTests(unittest.TestCase):
    def test_tempo_integral_and_selection(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                z, rows, prior = fixture(legacy=legacy)
                with z:
                    item, = load_training(z, rows, prior)
                self.assertEqual(item["id"], "7")
                self.assertEqual(item["work"], "work-7")
                self.assertEqual(item["meter"], "4/2")
                self.assertEqual(item["bars"], [0, 8])
                self.assertAlmostEqual(item["qpm"], 80)
                self.assertEqual(item["notes"], [
                    ("A", 65, 1., 4.), ("B", 48, 1., 6.),
                    ("S", 72, 1., 6.), ("T", 57, 1., 6.)])

    def test_default_clock_and_same_tick_reattack(self):
        m = mido.MidiFile(type=0, ticks_per_beat=960)
        t = m.add_track()
        for kind, delta in (("note_on", 0), ("note_on", 960),
                            ("note_off", 0), ("note_off", 960)):
            t.append(mido.Message(kind, time=delta, note=72))
        notes, seconds, quarters = _part(encode(m), "S")
        self.assertEqual(notes, [("S", 72, 0., 0.5), ("S", 72, 0.5, 1.)])
        self.assertEqual((seconds, quarters), (1., 2.))

    def test_split_rejected_before_read(self):
        class NoReads:
            def read(self, name):
                raise AssertionError("Unexpected ZIP lookup")
        for split in ("excluded", "test", "val"):
            z, rows, prior = fixture(extra_split=split)
            with z, self.assertRaises(ValueError):
                list(load_training(NoReads(), rows, prior))

    def test_manifest_guards(self):
        for kwargs in (dict(bad_hash=True), dict(bad_path=True)):
            z, rows, prior = fixture(**kwargs)
            with z, self.assertRaises(ValueError):
                list(load_training(z, rows, prior))

    def test_inventory_guards(self):
        for kwargs in (dict(sha="wrong"), dict(meter="4/4"), dict(id="9")):
            z, rows, prior = fixture(legacy=True)
            prior[0].update(kwargs)
            with z, self.assertRaises(ValueError):
                list(load_training(z, rows, prior))

    def test_unmatched_midi(self):
        for kind in ("note_off", "note_on"):
            m = mido.MidiFile(type=0)
            m.add_track().append(mido.Message(kind, note=60, time=1))
            with self.assertRaises(ValueError):
                _part(encode(m), "T")


if __name__ == "__main__":
    unittest.main()
