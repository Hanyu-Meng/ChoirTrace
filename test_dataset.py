"""Synthetic end-to-end reader checks. All archive bytes stay in memory."""
import csv
import io
import json
import unittest
from unittest.mock import patch
import zipfile

import mido
import numpy as np
import soundfile as sf

from dataset import ChoirArchive, Skipped, _match, read_notes
from frontend import PART, SR


def midi_part():
    m = mido.MidiFile(type=1, ticks_per_beat=480)
    conductor = m.add_track()
    conductor.append(mido.MetaMessage("set_tempo", tempo=600000, time=0))
    conductor.append(mido.MetaMessage("set_tempo", tempo=400000, time=480))
    t = m.add_track()
    for pitch in (60, 64, 62, 65):
        t.append(mido.Message("note_on", note=pitch, velocity=90, time=0))
        t.append(mido.Message("note_on", note=pitch, velocity=0, time=480))
    data = io.BytesIO()
    m.save(file=data)
    return data.getvalue()


def audio():
    data = io.BytesIO()
    t = np.arange(SR * 3) / SR
    sf.write(data, .25*np.sin(440*2*np.pi*t), SR, format="WAV")
    return data.getvalue()


def archive():
    mem, csv_data = io.BytesIO(), io.StringIO()
    writer = csv.DictWriter(csv_data, fieldnames="song_id split group_id master manifest parts review_part_map".split())
    writer.writeheader()
    with zipfile.ZipFile(mem, "w") as z:
        for sid, split in enumerate(["train", "val", "test", "excluded", "train"], 1):
            base = f"organized_mp3_200/{sid}/"
            row = dict(song_id=sid, split=split, group_id=sid, parts=2,
                       master=base+f"{sid}_master.mp3", manifest=base+"manifest.json",
                       review_part_map=int(sid == 5))
            writer.writerow(row)
            parts = []
            z.writestr(row["master"], audio())
            for i in (1, 2):
                stem = f"{sid}_Tenor{i}.mp3"
                midi = f"0{i}_Tenor{i}.mid"
                parts.append(dict(voice_label="Tenor"+str(i), audio_file=stem, detected_voice="Tenor",
                                  midi_file=midi, part_kind="vocal"))
                z.writestr(base+midi, midi_part())
                # Held-out bytes should never be decoded.
                z.writestr(base+stem, audio() if split == "train" else b"invalid")
            z.writestr(row["manifest"], json.dumps(dict(parts=parts)))
    csv_data.seek(0)
    with patch("builtins.open", return_value=csv_data):
        return ChoirArchive(mem, "synthetic.csv")


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.ds = archive()
        self.addCleanup(self.ds.close)

    def test_midi_tempo_and_boundaries(self):
        events = read_notes(midi_part())
        self.assertEqual(len(events), 4)
        self.assertAlmostEqual(events[0][2], .6)
        self.assertAlmostEqual(events[-1][2], 1.8)

    def test_same_tick_retrigger(self):
        m = mido.MidiFile(type=0, ticks_per_beat=480)
        track = m.add_track()
        for velocity, delta in [(80, 0), (80, 480), (0, 0), (0, 480)]:
            track.append(mido.Message("note_on", note=70, velocity=velocity, time=delta))
        data = io.BytesIO()
        m.save(file=data)
        self.assertEqual(read_notes(data.getvalue()), [(70, 0., .5), (70, .5, 1.)])

    def test_train_mask_and_shift(self):
        with patch("dataset.assess", side_effect=[
            dict(ok=True, shift_sec=.14), dict(ok=False, shift_sec=0.)]):
            song = self.ds.song(self.ds.rows("train")[0])
        self.assertEqual(song["audio"].dtype, np.float32)
        self.assertEqual(song["voice_valid"].shape, (12,))
        self.assertEqual(song["voice_valid"].dtype, bool)
        self.assertFalse(song["voice_valid"][PART["T2"]])
        self.assertTrue(song["voice_valid"][PART["T1"]])
        self.assertTrue(song["voice_valid"][PART["B1"]])
        self.assertEqual(len(song["notes"]), 4)
        self.assertEqual(song["notes"][0], ("T1", 60, .14, .74))
        self.assertEqual(set(song["stems"]), {"T1"})
        self.assertEqual(len(self.ds.stem(song, "T1")), 3*SR)
        json.dumps([song[k] for k in ("notes", "stems", "qc")], allow_nan=False)
        self.assertEqual(self.ds.read_member(song["stems"]["T1"]), audio())

    def test_held_out_untouched(self):
        with patch("dataset.assess", side_effect=AssertionError("unexpected QA")):
            for split in ("val", "test"):
                song = self.ds.song(self.ds.rows(split)[0])
                self.assertEqual(len(song["notes"]), 8)
                self.assertEqual(song["notes"][0], ("T1", 60, 0., .6))
                self.assertEqual(song["stems"], {})
                self.assertTrue(song["voice_valid"].all())
                with self.assertRaises(Skipped):
                    self.ds.stem(song, "T1")

    def test_bad_labels(self):
        with self.assertRaises(ValueError):
            self.ds.rows("excluded")
        with self.assertRaises(Skipped):
            self.ds.song(self.ds.rows("train")[1])
        with patch("dataset.assess", return_value=dict(ok=False, shift_sec=0.)):
            with self.assertRaises(Skipped):
                self.ds.song(self.ds.rows("train")[0])
        row = self.ds.rows("val")[0]
        row["split"] = "train"
        with self.assertRaises(ValueError):
            self.ds.song(row)

    def test_legacy_names(self):
        parts = [{"detected_voice": "Soprano", "midi_file": "01_Soprano_P1.mid"},
                 {"detected_voice": "Bass", "midi_file": "02_Bass_B.mid"}]
        names = {"1_Soprano.mp3", "1_Bass.mp3", "01_Soprano_P1.mid", "02_Bass_B.mid"}
        self.assertEqual(set(_match(parts, names, "1")), {"S1", "B1"})
        parts[0]["detected_voice"] = "Tenor"
        with self.assertRaises(Skipped):
            _match(parts, names, "1")
        with self.assertRaises(Skipped):
            _match(parts, names | {"03_Piano.mid"}, "1")


if __name__ == "__main__":
    unittest.main()

