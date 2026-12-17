"""Run python -B -m unittest test_uncertainty. No corpus files are required."""
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from metrics import evaluate
from uncertainty import main, paired


def record(rid, group, ref, est):
    return dict(id=rid, group=group, scores=evaluate([(ref, est)]))


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.s = [("S", 66, 0., .2)]
        self.a = [("A", 64, t, t + .2) for t in range(5)]
        self.pairs = [
            ("1", "a", self.s, self.s, []),
            ("2", "a", self.a, [], self.a),
            ("3", "b", self.s * 2, [], self.s),
            ("4", "c", self.a, self.s, self.a + self.s),
        ]
        self.base = [record(i, g, r, x) for i, g, r, x, _ in self.pairs]
        self.variant = [record(i, g, r, y) for i, g, r, _, y in self.pairs]

    def test_agrees_with_repeated_full_evaluation(self):
        def score(indices, side):
            return evaluate([(self.pairs[i][2], self.pairs[i][side])
                             for i in indices])["macro_f1"]

        rng = np.random.default_rng(11)
        draws = []
        groups = [[0, 1], [2], [3]]
        for draw in rng.integers(3, size=(131, 3)):
            ids = [i for group in draw for i in groups[group]]
            draws.append(score(ids, 4) - score(ids, 3))
        result = paired(self.base, self.variant[::-1], seed=11, n=131)
        self.assertEqual((result["recordings"], result["groups"]), (4, 3))
        self.assertAlmostEqual(result["delta"], score(range(4), 4) - score(range(4), 3))
        np.testing.assert_allclose(result["ci95"], np.percentile(draws, [2.5, 97.5]))
        self.assertEqual(result, paired(self.base[::-1], self.variant, seed=11, n=131))

    def test_same_work_never_split(self):
        result = paired(self.base[:2], self.variant[:2])
        self.assertEqual(result["groups"], 1)
        self.assertEqual(result["ci95"], [result["delta"]] * 2)
        self.assertEqual(paired(self.base, self.base)["ci95"], [0., 0.])

    def test_mismatches_fail_closed(self):
        good = self.base[:1]
        for bad in ([], good * 2, [dict(good[0], group="z")], [dict(good[0], id="y")],
                    [record("1", "a", self.a, [])]):
            with self.assertRaises(ValueError):
                paired(good, bad)
        with self.assertRaises(ValueError):
            paired([], [])
        with self.assertRaises(ValueError):
            paired(good, good, n=0)

    def test_cli(self):
        contents = [json.dumps(dict(records=rows)) for rows in (self.base, self.variant)]
        output = io.StringIO()
        with patch.object(Path, "read_text", side_effect=contents), contextlib.redirect_stdout(output), \
                patch("sys.argv", ["uncertainty.py", "a.json", "b.json", "--seed", "9", "--n", "50"]):
            main()
        self.assertEqual(json.loads(output.getvalue()), paired(self.base, self.variant, 9, 50))


if __name__ == "__main__":
    unittest.main()
