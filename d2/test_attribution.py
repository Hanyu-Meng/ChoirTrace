"""Synthetic checks for the paired attribution diagnostic."""
import json
import unittest

from d2.attribution import evaluate, paired


def note(voice, pitch, onset=1.):
    return (voice, pitch, onset, onset + .7)


class AttributionTests(unittest.TestCase):
    def test_shared_support_and_at_direction(self):
        ref = [note("A", 60), note("T", 61), note("A", 62), note("S", 69), note("B", 42)]
        base = [note("T1", 60), note("A2", 61), note("A2", 62), note("S1", 69)]
        other = [note("A1", 60), note("T4", 61), note("S2", 62), note("B1", 42)]
        result = paired(ref, base, other)
        self.assertEqual((result["common"], result["coverage"]), (3, .6))
        self.assertEqual(result["base"]["unique"], 4)
        self.assertEqual(result["base"]["missed"], 1)
        self.assertEqual(result["per_family"]["B"]["coverage"], 0.)
        self.assertEqual(result["base"]["accuracy"], 1/3)
        self.assertEqual(result["base"]["macro_accuracy"], .25)
        self.assertEqual(result["variant"]["confusion"]["A"]["S"], 1)
        self.assertEqual(result["variant"]["per_family"]["T"]["accuracy"], 1.)
        self.assertIsNone(result["variant"]["per_family"]["B"]["accuracy"])
        self.assertEqual(result["base"]["at_confusions"],
                         dict(a_to_t=1, t_to_a=1, n=3, errors=2, rate=2/3))
        self.assertEqual(result["accuracy_delta"], 1/3)
        self.assertEqual(result, paired(reversed(ref), reversed(base), reversed(other)))

    def test_inclusive_threshold_and_pitch(self):
        ref = [note("A", 60), note("S", 61), note("T", 62), note("B", 42)]
        est = [note("A", 60, .95), note("T", 61, 1.05), note("T", 62, 1.05006), note("B", 43)]
        result = paired(ref, est, ref)
        self.assertEqual(result["common"], 2)
        self.assertEqual(result["base"]["accuracy"], .5)
        self.assertEqual(result["base"]["missed"], 2)

    def test_both_forms_of_ambiguity(self):
        ref = [note("S", 70), note("T", 70, 1.08), note("A", 67)]
        # A shared hit on 70 touches both references. A second hit at 1.11
        # would make a global assignment possible, but cannot meet our rule.
        est = [note("S", 70, 1.04), note("T", 70, 1.11), note("S", 67), note("A", 67)]
        result = paired(ref, est, ref)
        self.assertEqual(result["base"]["ambiguous_predictions"], 1)
        self.assertEqual(result["base"]["ambiguous"], 3)
        self.assertEqual(result["variant"]["unique"], 3)
        self.assertEqual(result["coverage"], 0.)
        self.assertIsNone(result["accuracy_delta"])

    def test_unison_f1_includes_misses_extra_voices_and_divisi(self):
        ref = [note("S1", 60), note("S2", 60, 1.004), note("A", 60),
               note("T", 49), note("B", 49)]
        # The duplicated T is only one set member. Pitch 49 is missed.
        est = [note("T1", 60, 1.04), note("T2", 60, 1.02), note("S", 60)]
        result = paired(ref, est, ref)
        a, b = result["base"]["unison"], result["variant"]["unison"]
        self.assertEqual((result["reference"], result["singletons"]), (4, 0))
        self.assertIsNone(result["coverage"])
        self.assertEqual(result["coverage_all"], 0.)
        self.assertEqual((a["groups"], a["empty_groups"], b["exact_groups"]), (2, 1, 2))
        self.assertEqual((a["tp"], a["fp"], a["fn"]), (1, 1, 3))
        self.assertEqual(a["f1"], 1/3)
        self.assertEqual(a["mean_group_f1"], .25)
        self.assertAlmostEqual(result["unison_f1_delta"], 2/3)
        self.assertEqual(paired(ref, [], [])["base"]["unison"]["f1"], 0.)

    def test_unison_near_another_attack(self):
        ref = [note("T", 55), note("B", 55), note("T", 55, 1.09)]
        est = [note("B", 55, 1.045)]
        result = paired(ref, est, ref)
        self.assertEqual(result["base"]["unison"]["ambiguous_groups"], 1)
        self.assertEqual(result["base"]["unison"]["fn"], 2)
        self.assertEqual(result["base"]["ambiguous"], 1)
        self.assertEqual(result["variant"]["unison"]["f1"], 1.)
        self.assertEqual(result["variant"]["unique"], 1)

    def test_no_recording_leakage_and_pooled_weighting(self):
        ref = [note("S", 70)]
        r2 = [note("B", 48), note("B", 45)]
        est = [note("T", 48), note("B", 45)]
        out = evaluate([(ref, [], ref), ([], ref, []), (r2, est, r2), (ref, ref, ref)])
        self.assertEqual((out["recordings"], out["singletons"], out["common"]), (4, 4, 3))
        self.assertEqual(out["base"]["accuracy"], 2/3)
        self.assertEqual(out["base"]["macro_accuracy"], .75)
        self.assertIsNone(out["base"]["unison"]["f1"])
        self.assertIsNone(out["unison_f1_delta"])
        json.dumps(out, allow_nan=False)

    def test_empty_and_invalid(self):
        empty = paired([], [], [])
        self.assertIsNone(empty["base"]["accuracy"])
        self.assertIsNone(empty["base"]["at_confusions"]["rate"])
        json.dumps(empty, allow_nan=False)
        with self.assertRaises(ValueError):
            evaluate([])
        with self.assertRaises(ValueError):
            paired([], [], [note("accomp", 60)])


if __name__ == "__main__":
    unittest.main()
