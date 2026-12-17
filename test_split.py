"""Run with python3 -B -m unittest -v test_split, no external data required."""
import csv
import io
import json
from pathlib import Path
import random
import struct
from tempfile import TemporaryDirectory
import unittest
import zipfile

import split


def synthetic_midi(number, shift=0, tick=48):
    seq = random.Random(number)
    notes = [seq.randint(53, 70) + shift for _ in range(80)]
    buf = bytearray(b"\x00\xff\x03\x01A")
    for i, pitch in enumerate(notes):
        buf.extend(bytes([0]))
        if i == 0:
            buf.extend(bytes([0x90]))
        buf.extend(bytes([pitch, 100, tick, pitch, 0]))
    buf.extend(b"\x00\xff\x2f\x00")
    return struct.pack(">4sIHHH4sI", b"MThd", 6, 0, 1, tick * 4, b"MTrk", len(buf)) + buf


def make_zip(dest):
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for i in range(1, 41):
            stem = f"organized_mp3_200/{i}/"
            title = {4: "Motét, 7", 5: "motet 7", 8: "When David heard"}.get(i, f"Work ID {i}")
            composer = "Musician, A." if i % 2 else "A Musician"
            sid = f"cpdl-{i}"
            if i == 9:
                sid = "cpdl-8"
            j = dict(title=title, composer=composer, source_id=sid)
            z.writestr(stem + "manifest.json", json.dumps(j))
            z.writestr(stem + "manifest.csv", "header\n")
            z.writestr(stem + "choral_music_score.xml",
                       f"<score-partwise><movement-title>{title}</movement-title><part-list/><part id='P1'>{i}</part></score-partwise>")
            z.writestr(stem + "choral_mixture.midi", synthetic_midi(i if i != 2 else 1, i % 3))
            if i > 8:
                z.writestr(stem + "song_info.json", json.dumps(j))
            for part in ["Soprano", "Alto", "Tenor", "Bass", "master"]:
                z.writestr(stem + f"{i}_{part}.mp3", str(i) + part)
            if i == 2:
                z.writestr(stem + f"{i}_Accomp.mp3", b"aux")


class SplitTests(unittest.TestCase):
    def test_midi_semantics(self):
        a, b = synthetic_midi(1), synthetic_midi(1, 5, 96)
        self.assertEqual(split.midi_signature(a), split.midi_signature(b))
        self.assertNotEqual(split.midi_signature(a), split.midi_signature(synthetic_midi(2)))
        with self.assertRaises(ValueError):
            split.midi_signature(a[:-1])

    def test_connected_components(self):
        rows = {str(i): {} for i in range(1, 10)}
        links = [("2", "1", "source"), ("4", "5", "score"), ("2", "5", "title")]
        self.assertEqual(split.make_groups(rows, links)["work_1"], ["1", "2", "4", "5"])

    def test_title_matching(self):
        self.assertEqual(split.title_key("Prière du soir"), split.title_key("PRIERE du soir"))
        self.assertTrue(split.external_match({"whenDavidheard".casefold()}, {"whendavid"}))
        self.assertFalse(split.external_match({"requiem"}, {"requieminDminor".casefold()}))

    def test_end_to_end(self):
        root = Path(__file__).resolve().parent / "manifests"
        root.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=str(root)) as tmp:
            d = Path(tmp)
            z = d / "synthetic.zip"
            make_zip(z)
            ext = d / "repertoire.csv"
            ext.write_text("title,composer,source_id\nWhen David,Weelkes,YT\n")
            out = d / "folds"
            info = split.finalize(z, out, split.SEED, 40, ext)
            self.assertEqual(info["excluded_songs"], 2)
            self.assertEqual(sum(info["folds"].values()), 38)
            self.assertEqual(info["folds"], {"train": 30, "val": 4, "test": 4})
            rows = {v["song_id"]: v for v in csv.DictReader(io.StringIO((out / "splits.csv").read_text()))}
            self.assertEqual(rows["1"]["group_id"], rows["2"]["group_id"])
            self.assertEqual(rows["4"]["group_id"], rows["5"]["group_id"])
            self.assertEqual(rows["8"]["split"], "excluded")
            self.assertEqual(rows["9"]["split"], "excluded")
            self.assertEqual(rows["2"]["parts"], "4")
            self.assertEqual(rows["2"]["accompaniment"], "1")
            self.assertEqual(info, split.finalize(z, out, split.SEED, 40, ext))
            with self.assertRaises(ValueError):
                split.finalize(z, out, "different", 40, ext)
            with self.assertRaises(ValueError):
                split.finalize(z, out, split.SEED, 41, ext)


if __name__ == "__main__":
    unittest.main()

