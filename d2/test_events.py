"""python -B -m unittest d2.test_events. Only synthetic note lists are used."""
import random
import unittest

from d2 import events as ev


def ordered(notes):
    return sorted(notes, key=lambda n: (n[2], n[0], n[1], n[3]))


class TestEvents(unittest.TestCase):
    def test_small_vocabulary(self):
        self.assertEqual((ev.BOS, ev.CARD, ev.EOS, ev.PAD, ev.VOICE_TOKEN),
                         (1393, 1393, 1, 0, 1187))
        self.assertEqual(ev.PART_TOKENS,
                         (1179, 1180, 1184, 1186, 1188, 1189, 1194, 1197,
                          1198, 1208, 1209, 1210))
        self.assertFalse({ev.BOS, ev.PAD, ev.UNK, ev.VOICE_TOKEN} & set(ev.ALLOWED))
        self.assertEqual(ev.encode_clip([]), [1134, 1])
        notes = [("S1", 60, .25, .75), ("S1", 64, .25, .75)]
        # Absolute shifts 25 and 75, consecutive pitches share one program/state.
        expected = [1134, 28, 1179, 1133, 1064, 1068, 78, 1132, 1064, 1068, 1]
        self.assertEqual(ev.encode_clip(notes), expected)
        self.assertEqual(ev.decode_song([expected + [0, 0]], strict=True), notes)

    def test_boundary_release_and_repeat(self):
        notes = [("S1", 72, 4.99, 5.), ("S1", 72, 5., 6.23), ("B1", 48, 5., 10.)]
        first = ev.encode_clip(notes)
        second = ev.encode_clip(notes, 5.)
        self.assertEqual(first, [1134, 502, 1179, 1133, 1076, 1])
        self.assertEqual(second[:3], [1179, 1076, 1134])
        self.assertEqual(ev.decode_song([first, second], strict=True), ordered(notes))

    def test_ties_all_voices_and_divisi(self):
        notes = [(part, 61, .5, 13.1) for part in ev.LABELS]
        notes += [("S1", 63, 2.0, 12.0)]
        state = ev.Decoder(strict=True)
        for start in (0, 5, 10):
            ids = ev.encode_clip(reversed(notes), start=start)
            self.assertEqual(state.prefix(), ids[:ids.index(ev.TIE) + 1])
            if start == 5:
                self.assertEqual(ids, state.prefix() + [ev.EOS])
                self.assertEqual(len(ids), 12 + 13 + 2)
            state.feed(ids)
        self.assertEqual(state.finish(), ordered(notes))
        self.assertFalse(state.issues)

    def test_eof_and_discontinued_ties(self):
        ids = ev.encode_clip([("A1", 55, 4.5, 8.2)])
        self.assertEqual(ev.decode_song([ids], duration=4.8), [("A1", 55, 4.5, 4.8)])
        self.assertEqual(ev.decode_song([ids, [ev.TIE, ev.EOS]]), [("A1", 55, 4.5, 5.)])
        self.assertEqual(ev.decode_song([ids], duration=4.0), [])

    def test_invalid_targets_and_max_len(self):
        for note in [("X", 60, 0, 1), ("A1", 128, 0, 1), ("A1", 60, 2, 1),
                     ("B1", 62, 0, float("inf")), ("T1", 60.5, 0, .5)]:
            with self.subTest(note=note), self.assertRaises(ValueError):
                ev.encode_clip([note])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            ev.encode_clip([("S1", 64, 0, 1), ("S1", 64, .5, 1.5)])
        with self.assertRaisesRegex(ValueError, "limit"):
            ev.encode_clip([(part, p, 0, 1) for part in ev.LABELS for p in range(128)])
        with self.assertRaises(ValueError):
            ev.encode_clip([], duration=5.01)

    def test_generation_errors(self):
        state = ev.Decoder()
        state.feed([ev.TIE, ev.PART_TOKENS[0], ev.ON, ev.PITCH + 70, ev.EOS])
        state.feed([ev.SHIFT + 1, ev.EOS])
        self.assertEqual(state.finish(), [("S1", 70, 0., 5.)])
        self.assertTrue(state.issues)
        with self.assertRaisesRegex(ValueError, "missing EOS"):
            ev.decode_song([[ev.TIE]], strict=True)

    def test_random_roundtrip(self):
        rng = random.Random(42)
        notes = []
        for label in ev.LABELS:
            tick = 0
            while tick < 3000:
                end = min(3000, tick + rng.randint(1, 155))
                notes.append((label, rng.randint(40, 82), tick / 100, end / 100))
                tick = end + rng.randrange(8)
        rng.shuffle(notes)
        clips = [ev.encode_clip(notes, start=i) for i in range(0, 30, 5)]
        self.assertTrue(all(set(ids) <= set(ev.ALLOWED) for ids in clips))
        self.assertEqual(ev.decode_song(clips, strict=True), ordered(notes))


if __name__ == "__main__":
    unittest.main()
