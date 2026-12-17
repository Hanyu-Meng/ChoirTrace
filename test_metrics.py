import importlib.util
import json
import unittest

import numpy as np

from metrics import _canonical, _matches, decode, evaluate


class NoteDecoderTests(unittest.TestCase):
    def setUp(self):
        self.labels = ["S1", "S2", "A"]
        self.out = {k: np.full((100, 3, 4), -8, dtype=np.float32)
                    for k in ("onset", "frame", "offset")}
        self.out["presence"] = np.array([5, -5, 5])

    def run_decode(self, **kw):
        return decode(self.out, self.labels, min_pitch=60, **kw)

    def test_hysteresis_and_gap(self):
        x = self.out["frame"][:, 0, 1]
        x[10:52] = -.5                  # low but sustaining
        x[15:26] = 2
        x[31:33] = -7                   # 20 ms dropout
        self.assertEqual(self.run_decode(), [("S1", 61, .15, .52)])
        self.assertEqual(self.run_decode(frame_fallback=False), [])
        self.out["onset"][10, 0, 1] = 5
        self.assertEqual(self.run_decode(), [("S1", 61, .1, .52)])

    def test_rearticulation_nms_and_offset(self):
        self.out["frame"][5:85, 0, 0] = 5
        self.out["onset"][[5, 8, 25, 27], 0, 0] = [7, 5, 5, 7]
        self.out["offset"][54, 0, 0] = 4
        self.assertEqual(self.run_decode(), [("S1", 60, .05, .27),
                                             ("S1", 60, .27, .54)])

    def test_presence_optional_and_short_notes(self):
        self.out["frame"][12:14, 0, 3] = 4
        self.out["frame"][40:100, 1:, 1] = 4
        self.assertEqual(self.run_decode(), [("A", 61, .4, 1.), ("S2", 61, .4, 1.)])
        self.assertEqual(self.run_decode(presence_threshold=.5), [("A", 61, .4, 1.)])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            self.run_decode(release_threshold=.8)
        self.out["frame"][1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.run_decode()


class MatchTests(unittest.TestCase):
    def test_augmenting_path(self):
        # A greedy link (first reference, first estimate) would lose a true match.
        r = [("T", 65, .00, .5), ("T", 65, .04, .70)]
        e = [("T", 65, .01, .58), ("T", 65, .03, .46)]
        result = evaluate([(r, e)])
        self.assertEqual(result["macro_offset_f1"], 1.0)
        self.assertEqual(result["micro"]["offset"]["tp"], 2)

    def test_one_to_one_per_recording_and_timing(self):
        r = [("S", 67, .00, .50), ("B", 42, .20, 1.00)]
        e = [("S1", 67, .05, .60), ("S2", 67, .03, .70), ("B", 42, .25, 1.17)]
        m = evaluate([(r, e)])
        self.assertEqual(m["recordings"], 1)
        self.assertEqual(m["micro"]["onset"]["tp"], 2)
        self.assertEqual(m["micro"]["onset"]["fp"], 1)
        self.assertEqual(m["micro"]["offset"]["tp"], 1)
        self.assertAlmostEqual(m["macro_f1"], (2 / 3 + 1) / 2)
        self.assertAlmostEqual(m["micro_f1"], .8)
        self.assertEqual(m["presence_f1"], 1)
        m = evaluate([(r, []), ([], r)])
        self.assertEqual(m["macro_f1"], 0.)
        self.assertEqual(m["presence_f1"], 0.)
        self.assertEqual(m["micro"]["onset"]["fn"], 2)

    def test_unison_crossing_and_part_assignment(self):
        r = [("S1", 62, 0, .5), ("A", 62, 0, .5), ("T", 66, 0, .5)]
        e = [("S1", 62, 0, .5), ("B", 62, 0, .5), ("T", 66, 0, .5)]
        m = evaluate([(r, e)])
        self.assertAlmostEqual(m["voice_agnostic_micro_f1"], 1.)
        self.assertAlmostEqual(m["macro_f1"], .5)
        self.assertEqual(m["diagnostics"]["unison"]["reference"], 2)
        self.assertEqual(m["diagnostics"]["unison"]["recall"], .5)
        self.assertEqual(m["diagnostics"]["crossed"]["reference"], 3)
        json.dumps(m, allow_nan=False)

    def test_family_unison_merge(self):
        r = [("S1", 66, .02, .4), ("S2", 66, .021, .7), ("A", 66, .021, .7)]
        e = [("S", 66, .02, .7), ("A", 66, .02, .7)]
        self.assertEqual(evaluate([(r, e)])["macro_offset_f1"], 1)
        self.assertEqual(evaluate([(e, r)])["macro_offset_f1"], 1)
        self.assertEqual(evaluate([(r, e)], merge_same_attack=False)["micro_f1"], .8)

    def test_empty_and_invalid(self):
        m = evaluate([([], [])])
        self.assertEqual(m["macro_f1"], 0)
        self.assertIsNone(m["diagnostics"]["unison"]["recall"])
        json.dumps(m, allow_nan=False)
        with self.assertRaises(ValueError):
            evaluate([([("Accomp", 45, 0, .3)], [])])
        with self.assertRaises(ValueError):
            evaluate([([("B", 45, 0, 0)], [])])

    @unittest.skipUnless(importlib.util.find_spec("mir_eval"), "optional reference oracle")
    def test_random_integer_midi_parity(self):
        import mir_eval.transcription as mir
        rng = np.random.default_rng(191)
        for _ in range(15):
            notes = []
            for _ in range(2):
                start = rng.integers(0, 100, size=80) / 100
                end = start + rng.integers(1, 65, size=80) / 100
                pitch = rng.integers(60, 65, size=80)
                event = _canonical([("A", k, a, b) for k, a, b in zip(pitch, start, end)])
                intervals = np.array([[a, b] for _, _, a, b in event])
                freq = 440 * 2 ** ((np.array([k for _, k, _, _ in event]) - 69) / 12)
                notes.append((event, intervals, freq))
            r, e = notes
            for offset in (False, True):
                matches = mir.match_notes(r[1], r[2], e[1], e[2],
                                          offset_ratio=0.2 if offset else None)
                self.assertEqual(len(_matches(r[0], e[0], offset)), len(matches))


if __name__ == "__main__":
    unittest.main()
