"""CPU-only tests with in-memory examples. Run python -B -m unittest test_youchorale."""

import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch

import youchorale as yc


class ProtocolTest(unittest.TestCase):
    def test_frozen_coverage(self):
        manifest = yc.valid_ids()
        self.assertEqual(len(set(manifest)), 40)
        raw = (yc.PROTOCOL / "external.csv").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),
                         "4b99ad4d3eb2a3de1e180316bff0ad3df0a37703f3ad38ed644b49f1b2fbb1bd")
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        self.assertEqual(len({r["source_id"] for r in rows}), 79)
        self.assertEqual(tuple(r["source_id"] for r in rows if r["split"] == "valid"), manifest)
        works = [{(r["composer"], r["title"]) for r in rows if r["split"] == s}
                 for s in ("valid", "test")]
        self.assertEqual([len(x) for x in works], [24, 25])
        self.assertFalse(works[0] & works[1])

    def test_valid_only(self):
        manifest = yc.valid_ids()
        audio = [Path("audio", rid + ".m4a") for rid in (*manifest, "unrelated")]
        notes = [Path("note", rid + ".json") for rid in (*manifest, "unrelated")]
        data = json.dumps([{"A1": [[61, 0, 1, .1, .5]]}]).encode()
        opened = []

        def open_mock(path, mode):
            opened.append(path)
            return io.BytesIO(data)

        def contents(path):
            return iter(audio if path.name == "audio" else notes)

        with patch.object(Path, "iterdir", contents), patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "open", open_mock), patch.object(yc, "valid_ids", return_value=manifest):
            rows = list(yc.load_valid(".", duration_fn=lambda _: 1.0))
            self.assertEqual(rows, [(rid, path, [("A", 61, .1, .5)])
                                    for rid, path in zip(manifest, audio)])
            self.assertEqual(opened, notes[:-1])
            audio.append(audio[0].with_suffix(".mp3"))
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                next(yc.load_valid("."))
            audio.pop()
            notes.pop(-2)
            with self.assertRaisesRegex(FileNotFoundError, "Incomplete"):
                next(yc.load_valid("."))
            self.assertEqual(len(opened), 40)

    def test_reference_projection(self):
        bars = [{"measure": 4, "S1": [[66, 1, 2, 0.1, 1.0]],
                 "soprano_2": [[66, 1, 2, .104, 1.3]],
                 "S2": [[66, 1, 1, .107, .5]], "A1": [[66, 1, 2, 0.1, 1.3]],
                 "T": [[60, 1, 2, -0.1, .3]], "B": [[47, 1, 2, 1.2, 2.0]]}]
        events, stats = yc._events(yc._parse(pickle.dumps(bars, protocol=4)), 1.2)
        self.assertEqual(events, [("A", 66, .1, 1.2), ("S", 66, .1, 1.2), ("S", 66, .107, .5)])
        self.assertEqual(stats, {"raw": 6, "clipped": 2, "dropped": 2, "canonical": 3})

    def test_bad_labels_and_times(self):
        for key, pitch, start, end in [("Soloist", 67, 0, 1), ("bassoon", 48, 0, 2),
                                       ("S1", 67.5, 0, 1), ("T2", 22, float("nan"), 1),
                                       ("A1", 60, 2, 2), ("B2", 20, 0, 1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                yc._events([{key: [[pitch, 1, 1, start, end]]}], 10)

    def test_numpy_times(self):
        import numpy as np
        bars = [{"measure": 4, "S1": [[67, 0, 1, np.float64(.1), np.float64(1.)]]}]
        for protocol in (4, 5):
            decoded = yc._parse(pickle.dumps(bars, protocol=protocol))
            self.assertEqual(decoded, bars)
            self.assertIs(type(decoded[0]["S1"][0][3]), float)

    def test_no_arbitrary_globals_or_trailing_data(self):
        with self.assertRaisesRegex(ValueError, "Unsupported pickle global"):
            yc._parse(pickle.dumps(len, protocol=4))
        with self.assertRaises(ValueError):
            yc._parse(pickle.dumps([], protocol=4) + b"unexpected")


if __name__ == "__main__":
    unittest.main()
