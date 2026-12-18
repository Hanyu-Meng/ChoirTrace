"""Synthetic, local, dependency-free tests for CT-Score v1."""

from fractions import Fraction
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_metrics import TICKS_PER_QUARTER, aggregate, compare


def score(*notes, bars=(0, 4), meter="4/4"):
    return dict(notes=list(notes), bars=list(bars), meter=meter)


N = ("S", 60, 0, 1)
A = ("A", 60, 0, 1)
EMPTY = score(bars=(), meter="")


class ScoreMetricTests(unittest.TestCase):
    def test_roundtrip(self):
        x = score(N, A, ("S", 63, 1.5, 4), ("T", 62, 3, 1), ("B", 44, 2, .5))
        results = compare(x, x)
        self.assertEqual(results["macro_strict_f1"], 1)
        self.assertEqual(results["meter_accuracy"], 1)
        self.assertEqual(results["bar_count_mae"], 0)
        self.assertEqual(results["pitch_error_rate"], 0)
        self.assertEqual(results["micro"]["strict"]["tp"], 5)
        self.assertEqual(results, aggregate(json.loads(json.dumps([results], allow_nan=False))))

    def test_no_voice_permutation(self):
        result = compare(score(N), score(A))
        self.assertEqual(result["macro_onset_f1"], 0)
        self.assertEqual(result["pitch_error_rate"], 2)
        self.assertEqual(result["families"], ["S", "A"])
        self.assertIsNone(result["per_family"]["A"]["pitch_error_rate"])
        self.assertEqual(result["per_family"]["A"]["strict"]["fp"], 1)
        self.assertEqual(compare(score(N, A), score(N))["macro_strict_f1"], .5)

    def test_duplicate_attacks(self):
        result = compare(score(N, N), score(N, ("S", 60, 0, .5), ("S", 60, 0, .25)))
        self.assertEqual(result["micro"]["strict"]["tp"], 1)
        self.assertEqual(result["micro"]["onset"]["tp"], 2)
        self.assertEqual(result["micro"]["strict"]["fn"], 1)
        self.assertEqual(result["micro"]["strict"]["fp"], 2)

    def test_grid(self):
        r = score(("S", 65, Fraction(1, 3), Fraction(1, 7)))
        p = score(("S", 65, 1/3+1e-7, 1/7))
        self.assertEqual(compare(r, p)["macro_strict_f1"], 1)
        p = score(("S", 65, 1/3+1/TICKS_PER_QUARTER, 1/7))
        self.assertEqual(compare(r, p)["macro_onset_f1"], 0)

    def test_bars_are_relative_and_pickup_retained(self):
        r = score(("S", 61, 1.5, .5), bars=(0, 1, 5))
        p = score(("S", 61, 4.5, .5), bars=(0, 4, 8))
        self.assertEqual(compare(r, p)["macro_strict_f1"], 1)
        p = score(("S", 61, 1.5, .5), bars=(0, 4, 8))
        self.assertEqual(compare(r, p)["macro_onset_f1"], 0)
        p = score(("S", 61, 5.5, .5), bars=(0, 1, 5))
        self.assertEqual(compare(r, p)["macro_onset_f1"], 0)

    def test_position_on_barline(self):
        r = score(("S", 61, 4-1e-7, .5))
        p = score(("S", 61, 3, .5), bars=(0, 3), meter="3/4")
        result = compare(r, p)
        self.assertEqual(result["macro_strict_f1"], 1)
        self.assertEqual(result["meter_accuracy"], 0)

    def test_pitch_sequence_ignores_offset_and_tempo(self):
        r = score(N, ("S", 61, 1, .5), ("S", 65, 1, 2))
        p = score(("S", 65, 3, 1), ("S", 61, 3, 1), ("S", 60, 1, 2))
        result = compare(r, p)
        self.assertEqual(result["pitch_error_rate"], 0)
        self.assertEqual(result["macro_strict_f1"], 0)
        self.assertEqual(compare(r, score(N))["pitch_error_rate"], 2/3)
        self.assertEqual(compare(score(N), score(("S", 61, 0, 1)))["pitch_error_rate"], 1)

    def test_empty_and_missing_meter(self):
        r = compare(score(N), EMPTY)
        self.assertEqual(r["pitch_error_rate"], 1)
        self.assertEqual(r["empty_predictions"], 1)
        self.assertEqual(r["meter_accuracy"], 0)
        self.assertEqual(r["macro_strict_f1"], 0)
        self.assertEqual(r["bar_count_mae"], 2)
        missing = compare(score(N, meter=""), score(N))
        self.assertIsNone(missing["meter_accuracy"])
        self.assertEqual(aggregate([r, missing])["meter_accuracy"], 0)
        self.assertIsNone(compare(EMPTY, EMPTY)["pitch_error_rate"])
        json.dumps(compare(EMPTY, EMPTY), allow_nan=False)

    def test_pooling(self):
        # The cross-recording swap yields zero, even though the pooled
        # pitch/onset multisets of the two recordings would be identical.
        a, b = compare(score(N), score(A)), compare(score(A), score(N))
        self.assertEqual(aggregate([a, b])["micro"]["strict"]["f1"], 0)
        good = compare(score(N, N, N, A), score(N, N, N, A))
        bad = compare(score(N, A), EMPTY)
        result = aggregate([good, bad])
        self.assertAlmostEqual(result["macro_strict_f1"], (6/7 + 2/3)/2)
        self.assertAlmostEqual(result["micro"]["strict"]["f1"], 8/10)
        self.assertEqual(result["pitch_error_rate"], 2/6)
        self.assertEqual(result["meter_accuracy"], .5)
        self.assertEqual(result["bar_count_mae"], 1)
        self.assertEqual(result["empty_predictions"], 1)
        self.assertEqual(aggregate([result, a]), aggregate([good, bad, a]))

    def test_invalid(self):
        for p in [score(N, bars=()), score(N, bars=(0, 0)), score(N, bars=(1, 2)),
                  score(("X", 60, 1, 1)), score(("T", 60.5, 1, 1)),
                  score(("T", 60, float("nan"), 1)), score(("T", 60, -1, 1)),
                  score(("T", 60, 1, 0)), score(("T", 60, 1, float("inf")))]:
            with self.subTest(p=p), self.assertRaises(ValueError):
                compare(score(N), p)
        with self.assertRaises(ValueError):
            aggregate([])
        with self.assertRaises(ValueError):
            aggregate([dict(compare(score(N), score(N)), protocol="wrong")])


if __name__ == "__main__":
    unittest.main()
