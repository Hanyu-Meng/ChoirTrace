"""Synthetic checks for the greedy event grammar. No weights or audio required."""
import unittest

from d2 import events as ev
from d2.grammar import GreedyGrammar


class GrammarTest(unittest.TestCase):
    def replay(self, notes, duration):
        decoder = ev.Decoder(strict=True)
        for i, start in enumerate(range(0, duration, ev.WINDOW)):
            size = min(ev.WINDOW, duration - start)
            gold = ev.encode_clip(notes, start, size)
            prefix = decoder.prefix()
            self.assertEqual(gold[:gold.index(ev.TIE) + 1], prefix)
            carry = tuple(prefix) if i % 2 else prefix
            grammar = GreedyGrammar(carry, frames=size * ev.FPS)
            for position, token in enumerate(gold[len(prefix):], start=len(prefix)):
                self.assertIn(token, grammar.allowed(),
                              f"window={start}s position={position} token={token} prefix={gold[:position]}")
                grammar.accept(token)
            decoder.feed(gold)
        self.assertCountEqual(decoder.finish(duration), notes)

    def test_initial_options(self):
        allowed = set(GreedyGrammar((ev.TIE,)).allowed())
        self.assertIn(ev.EOS, allowed)
        self.assertNotIn(ev.OFF, allowed)
        self.assertFalse(allowed.intersection(range(ev.PITCH, ev.OFF)))
        self.replay([], 5)

    def test_unisons_ties_and_repeated_attacks(self):
        self.replay([
            ("A1", 61, .25, 5.), ("A1", 61, 5., 6.5), ("A1", 61, 6.5, 10.),
            ("T1", 61, .25, 11.75), ("T2", 61, 4.99, 5.01),
            ("S2", 72, 0., 2.), ("S2", 76, 0., 2.),
            ("B1", 47, 10., 11.99)
        ], 12)

    def test_sustained_ties_only_and_full_divisi(self):
        self.replay([(part, 62, 1., 14.) for part in ev.LABELS], 15)

    def test_time_never_regresses(self):
        gold = ev.encode_clip([("B2", 51, .83, 1.42), ("T4", 59, 2.45, 4.99)])
        grammar = GreedyGrammar([ev.TIE])
        tick = 0
        for token in gold[1:]:
            allowed = set(grammar.allowed())
            self.assertFalse(allowed.intersection(range(ev.SHIFT, ev.SHIFT + tick)))
            self.assertIn(token, allowed)
            grammar.accept(token)
            if ev.SHIFT <= token < ev.PITCH:
                tick = token - ev.SHIFT

    def test_release_only_active_pitch_of_current_part(self):
        # T1 still holds 57. A1 holds 60 and 64 at the boundary, releasing
        # both at tick 0. A release cannot borrow the other part's 57.
        notes = [("A1", 60, 4., 5.), ("A1", 64, 4., 5.), ("T1", 57, 4., 6.)]
        decoder = ev.Decoder(strict=True)
        decoder.feed(ev.encode_clip(notes))
        grammar = GreedyGrammar(tuple(decoder.prefix()))
        gold = ev.encode_clip(notes, 5.)
        for token in gold[gold.index(ev.TIE)+1:gold.index(ev.OFF)+1]:
            self.assertIn(token, grammar.allowed())
            grammar.accept(token)
        for pitch in (60, 64):
            allowed = set(grammar.allowed())
            self.assertNotIn(ev.PITCH + 57, allowed)
            self.assertNotIn(ev.PITCH + 62, allowed)
            self.assertIn(ev.PITCH + pitch, allowed)
            grammar.accept(ev.PITCH + pitch)
            self.assertNotIn(ev.PITCH + pitch, grammar.allowed())


if __name__ == "__main__":
    unittest.main()
