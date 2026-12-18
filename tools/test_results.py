"""Consistency checks for the reviewed public tables. No recordings or weights needed."""

from pathlib import Path
import json
import statistics
import unittest

DOCS = Path(__file__).resolve().parents[1] / "docs"


class TestReviewedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.voices = json.loads((DOCS / "voices.json").read_text())
        snapshot = json.loads((DOCS / "progress.json").read_text())
        cls.runs = {
            r["arm"]: r
            for r in snapshot["runs"]
            if r["seed"] == 6416 and not r["smoke"] and r["mode"] in ("base", "aligned")
        }

    def mean(self, row):
        values = [row[v] for v in "SATB"]
        self.assertTrue(all(0 <= v <= 1 for v in values))
        return statistics.mean(values)

    def test_selected_presets(self):
        for fold, count in (("val", 98), ("you", 40)):
            self.assertEqual(len(self.runs), 8)
            self.assertEqual(set(self.voices[fold]), set(self.runs))
            for arm, run in self.runs.items():
                preset = "strict" if arm[0] in "AB" else "greedy"
                result, = [s for s in run["results"] if s["fold"] == fold and s["preset"] == preset]
                self.assertEqual(result["recordings"], count)
                self.assertAlmostEqual(self.mean(self.voices[fold][arm]), result["macroF1"], delta=0.000051)

    def test_note_comparisons(self):
        det = self.voices["dettato"]
        old = self.voices["baseline"]
        self.assertEqual((det["works"], det["recordings"], old["recordings"]), (97, 98, 98))
        for row in (old["postVA"], old["pawct"], det["raw"], det["repair"]):
            self.assertAlmostEqual(row["macroF1"], self.mean(row))
            self.assertTrue(0 <= row["offsetF1"] <= row["macroF1"])

    def test_repair_and_paired_interval(self):
        det = self.voices["dettato"]
        self.assertGreater(det["repair"]["merged"], det["raw"]["merged"])
        self.assertLess(det["repair"]["macroF1"], det["raw"]["macroF1"])
        delta = det["raw"]["macroF1"] - self.mean(self.voices["val"]["D2"])
        self.assertAlmostEqual(delta, det["rawMinusD2"])
        self.assertTrue(det["ci95"][0] <= delta <= det["ci95"][1])

    def test_notation_subset(self):
        score = self.voices["score"]
        self.assertEqual((score["exports"], score["parsed"], score["works"]), (98, 98, 19))
        self.assertEqual(score["meterCorrect"], 8)
        for label in ("midi", "release", "position", "duration"):
            self.assertAlmostEqual(self.mean(score[label]), score[label]["macroF1"])
        for voice in "SATB":
            self.assertLessEqual(score["duration"][voice], score["position"][voice])
            self.assertLessEqual(score["release"][voice], score["midi"][voice])

    def test_pair_timing_scope(self):
        t = self.voices["timing"]
        self.assertEqual(t["steps"], 20)
        self.assertGreaterEqual(t["freeMiB"], 4096)
        self.assertAlmostEqual(100 * (1 - t["paired"] / t["serial"]), 46.4, places=1)


if __name__ == "__main__":
    unittest.main()
