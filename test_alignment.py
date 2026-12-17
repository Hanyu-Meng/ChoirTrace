"""Tests of sign convention and rejection gates using short generated waveforms."""
import json
import unittest
import numpy as np

from alignment import assess

SR = 24000


def render(shift=0, transpose=0):
    pitches = [60, 65, 61, 67, 70, 62, 60, 64, 59, 63, 67, 62, 65, 68, 59, 65]
    x = np.zeros(SR*12, dtype=np.float32)
    notes = []
    for i, p in enumerate(pitches):
        on = 1 + .57*i
        stop = on + .41
        notes.append((p, on, stop))
        a, b = round((on+shift)*SR), round((stop+shift)*SR)
        t = np.arange(b-a)/SR
        f = 440 * (2 ** ((p+transpose-69)/12))
        x[a:b] = .31*np.sin(2*np.pi*f*t) + .10*np.sin(4*np.pi*f*t)
    return x, notes


class AlignmentTests(unittest.TestCase):
    def test_offsets(self):
        for shift in (0, .36, -.24):
            with self.subTest(shift=shift):
                x, notes = render(shift)
                result = assess(x, SR, notes)
                json.dumps(result, allow_nan=False)
                self.assertTrue(result["ok"], result)
                self.assertAlmostEqual(result["shift_sec"], shift, delta=.045)
                self.assertLessEqual(result["windows"], 800)

    def test_silence_and_mismatch(self):
        x, notes = render(0, 12)
        for data in (np.zeros_like(x), x, np.random.default_rng(123).standard_normal(len(x))):
            result = assess(data, SR, notes)
            self.assertFalse(result["ok"], result)
            self.assertEqual(result["shift_sec"], 0.0)

    def test_uninformative(self):
        x, notes = render()
        for labels in ([], [(64, 0, 1)], [(64, on, off) for _, on, off in notes]):
            self.assertFalse(assess(x, SR, labels)["ok"])


if __name__ == "__main__":
    unittest.main()

