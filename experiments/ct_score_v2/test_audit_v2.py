"""Dependency-free synthetic fixtures. No access to recording inventories."""
import copy
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ct_score")]
from audit_v2 import audit
from score_metrics import aggregate, compare


def score(notes, meter="4/2", bars=(0, 8)):
    return dict(notes=notes, bars=list(bars), meter=meter)


S, A = ("S", 62, 0, 1), ("A", 55, 0, 1)
EMPTY = score([], "", ())
X = score([S, S, A])
Y = score([S], "4/4", (0, 4))
EXCLUDED = dict(id="private-exclusion", status="structure")


def row(rid, ref, pred):
    return dict(id=rid, sha="private-hash", status="eligible", events=len(ref["notes"]),
                meter=ref["meter"], scores=compare(ref, pred))


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.a = [row("private-a", X, score([S, A], "4/4", (0, 4, 8, 12))),
                  row("private-b", Y, EMPTY), EXCLUDED]
        self.b = [row("private-a", X, score([S, S, ("A", 55, 0, .5)])),
                  row("private-b", Y, Y), EXCLUDED]

    def test_meters_and_pooling(self):
        report = audit(self.a, self.b[::-1], draws=0)
        self.assertEqual(report["coverage"]["total"], 3)
        self.assertEqual(report["coverage"]["eligible"], 2)
        self.assertNotIn("private", json.dumps(report, allow_nan=False))
        self.assertIsNone(report["bootstrap"])
        self.assertEqual(report["by_meter"]["4/2"]["v1"]["meter_correct"], 0)
        self.assertEqual(report["by_meter"]["4/2"]["v2"]["meter_correct"], 1)
        self.assertEqual(report["by_meter"]["4/4"]["v1"]["empty_predictions"], 1)
        self.assertEqual(report["by_meter"]["4/4"]["v2"]["families"], ["S"])
        self.assertEqual(report["overall"]["delta"]["meter_accuracy"], 1)
        self.assertEqual(report["overall"]["delta"]["bar_count_mae"], -2)
        for rows, which in [(self.a, "v1"), (self.b, "v2")]:
            expected = aggregate([r["scores"] for r in rows[:2]])
            actual = report["overall"][which]
            for k in ("macro_onset_f1", "macro_strict_f1", "bar_count_mae", "meter_accuracy"):
                self.assertAlmostEqual(actual[k], expected[k])
            for v in "SATB":
                for kind in ("onset", "strict"):
                    self.assertEqual(actual["per_family"][v][kind]["f1"],
                                     expected["per_family"][v][kind]["f1"])
        self.assertEqual(report["overall"]["v2"]["macro_strict_f1"], .5)
        self.assertEqual(report["overall"]["v2"]["macro_onset_f1"], 1)

    def test_raw_fields_and_extra_projection_metadata(self):
        row2 = dict(self.b[0], pred_meter="4/2", ref_bars=2, pred_bars=2, other="private")
        report = audit(self.a[:1], [row2], draws=0)
        self.assertNotIn("private", json.dumps(report))
        for kw in [dict(pred_meter="2/2"), dict(pred_bars=1)]:
            with self.assertRaises(ValueError):
                audit(self.a[:1], [dict(row2, **kw)], draws=0)

    def test_mismatched_ids_qa_or_eligibility(self):
        for changed in [self.b[:2], self.b+[EXCLUDED], [dict(self.b[0], sha="changed")]+self.b[1:],
                        [dict(id="private-a", status="structure")]+self.b[1:],
                        [dict(self.b[0], status="structure")]+self.b[1:]]:
            with self.assertRaises(ValueError):
                audit(self.a, changed)
        with self.assertRaises(ValueError):
            audit([EXCLUDED], [EXCLUDED])
        with self.assertRaises(ValueError):
            audit(self.a, self.b, work_by_id={"private-a": "private-work"})

    def test_count_integrity(self):
        wrong = copy.deepcopy(self.b)
        wrong[0]["scores"]["per_family"]["S"]["strict"]["tp"] = 9
        with self.assertRaises(ValueError):
            audit(self.a, wrong)
        wrong[0] = row("private-a", score([A, A, S]), EMPTY)
        with self.assertRaises(ValueError):
            audit(self.a, wrong)

    def test_unknown_meter_and_paired_bootstrap(self):
        rows = [row(str(i), score([S], ""), EMPTY) for i in range(3)]
        result = audit(rows, rows[::-1], draws=100)
        self.assertIsNone(result["overall"]["v2"]["meter_accuracy"])
        self.assertIsNone(result["bootstrap"]["ci95"]["meter_accuracy"])
        self.assertEqual(result["bootstrap"]["ci95"]["macro_strict_f1"], [0, 0])
        self.assertEqual(result, audit(rows[::-1], rows, draws=100))
        paired = audit(self.a, self.b, work_by_id={"private-a": "a", "private-b": "a"}, draws=5)
        self.assertEqual(paired["coverage"]["works"], 1)
        self.assertIsNone(paired["bootstrap"]["ci95"]["macro_onset_f1"])
        self.assertEqual(audit(self.a, self.b)["bootstrap"]["ci95"]["bar_count_mae"], [-2, -2])


if __name__ == "__main__":
    unittest.main()
