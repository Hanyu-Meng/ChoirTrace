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

    def test_notation_pair(self):
        v1 = self.voices["score"]
        v2 = self.voices["scoreV2"]
        for field in ("works", "exports", "parsed"):
            self.assertEqual(v1[field], v2[field])
        for field, expected in (("works", 19), ("v1", 8), ("v2", 9)):
            self.assertEqual(sum(r[field] for r in v2["byMeter"].values()), expected)
        self.assertEqual(v2["byMeter"]["4/2"], dict(works=3, v1=0, v2=0))
        self.assertAlmostEqual(self.mean(v2["perVoice"]), v2["duration"])
        delta = v2["duration"] - v1["duration"]["macroF1"]
        self.assertTrue(v2["ci95"][0] <= delta <= v2["ci95"][1])
        self.assertLess(delta, 0)
        self.assertAlmostEqual(v2["barMAE"], 141 / 19)

    def test_meter_training_probe(self):
        s = self.voices["scoreV3Train"]
        cm = s["confusion"]
        self.assertEqual(s["meters"], ["2/4", "3/4", "4/4", "2/2", "3/2", "4/2"])
        self.assertEqual(sum(map(sum, cm)), s["works"])
        self.assertEqual(max(map(sum, cm)), s["majority"])
        self.assertEqual(sum(row[i] for i, row in enumerate(cm)), s["hits"])
        self.assertAlmostEqual(statistics.mean(row[i] / sum(row) for i, row in enumerate(cm)), s["balancedRecall"])

    def test_pair_timing_scope(self):
        t = self.voices["timing"]
        self.assertEqual(t["steps"], 20)
        self.assertGreaterEqual(t["freeMiB"], 4096)
        self.assertAlmostEqual(100 * (1 - t["paired"] / t["serial"]), 46.4, places=1)

    def test_score_recovery_paths(self):
        r = self.voices["recovery"]
        self.assertEqual(r["records"], r["whole"] + r["partial"])
        self.assertEqual(r["oldAccepted"], self.voices["scoreV2"]["train"])
        self.assertEqual(r["whole"], r["keptWhole"] + r["newWhole"])
        self.assertEqual(r["oldAccepted"] - r["keptWhole"], 4)
        self.assertEqual(r["records"] - r["oldAccepted"] - r["newWhole"], 99)
        self.assertLessEqual(r["shared"], r["partialAudio"])
        self.assertLessEqual(r["partialAudio"], r["partial"])
        self.assertEqual(r["wholeAudio"] + r["partialAudio"], 659)
        self.assertEqual(r["wholeAudio"] + r["shared"], 629)
        self.assertEqual(r["candidateWorks"], 624)

    def test_meter_candidates_and_repairs(self):
        r = self.voices["recovery"]
        self.assertEqual(set(r["meters"]), set(self.voices["scoreV3Train"]["meters"]))
        for all_parts, satb in r["meters"].values():
            self.assertTrue(0 <= satb <= all_parts)
        all_parts, satb = map(sum, zip(*r["meters"].values()))
        self.assertEqual((all_parts, satb), (448, 263))
        self.assertEqual(all_parts + r["changingMeter"] + r["otherMeter"], r["wholeAudio"])
        self.assertEqual(r["meters"]["4/2"], [26, 18])
        repairs = r["repair"]
        self.assertEqual(repairs["works"], 11)
        self.assertEqual(repairs["stemFiles"], 4 * repairs["works"])
        self.assertEqual(repairs["mixFiles"], repairs["works"])
        self.assertEqual(repairs["bars"] - repairs["completeBars"], 2)


if __name__ == "__main__":
    unittest.main()
