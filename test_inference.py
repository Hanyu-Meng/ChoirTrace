"""No pretrained weights, GPU or dataset needed."""
from io import BytesIO
import unittest
from unittest.mock import patch

import mido
import numpy as np
import torch

import inference as inf


def _spectrum(wave):
    return wave[:, ::inf.HOP, None]


def _embed(enc, wave):
    return enc(wave)


class FakeEncoder(torch.nn.Module):
    def forward(self, wave):
        assert not self.training and not torch.is_grad_enabled()
        assert wave.shape == (1, 30 * inf.SR)
        return wave[:, ::960, None]


class FakeHead(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.lengths = []
        self.fail = fail

    def forward(self, hidden, fine, valid):
        assert not self.training and not torch.is_grad_enabled()
        assert fine.size(1) == inf._WINDOW
        self.lengths.append(int(valid.sum()))
        z = torch.full((1, fine.size(1), len(inf.LABELS), inf.PITCHES), -9.)
        pred = {k: z.clone() for k in inf._KEYS}
        x = fine[0, :, 0]
        # One key per part. Encoding 2, 1, 3 means attack, sustain, release.
        pred["frame"][0, x > 0, 0, 0] = 9
        pred["onset"][0, x == 2, 0, 0] = 9
        pred["offset"][0, x == 3, 0, 0] = 9
        pred["frame"][0, x == -1, 1, -1] = 9
        # Positive padding would become a spurious note without cropping.
        pred["frame"][0, ~valid[0], 0, 1] = 9
        pred["presence"] = torch.tensor([[7., 7. if (x == -1).any() else -7.]])
        if self.fail:
            pred["onset"][0, 0, 0, 0] = float("nan")
        return pred


class TranscriptionTests(unittest.TestCase):
    def setUp(self):
        for key, value in {"LABELS": ["S1", "A1"], "PITCHES": 4, "embed": _embed,
                           "spectrum": _spectrum}.items():
            replacement = patch.object(inf, key, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.enc = FakeEncoder().eval()
        self.net = FakeHead().train()

    def test_short_padding_and_partial_frame(self):
        wave = np.ones(20 * inf.HOP + 64, np.float32)
        wave[0] = 2
        self.assertEqual(inf.transcribe(self.enc, self.net, wave, "cpu"),
                         [("S1", 21, 0., len(wave) / inf.SR)])
        self.assertTrue(self.net.training)
        self.assertFalse(self.enc.training)
        self.assertEqual(self.net.lengths, [21])

    def test_same_note_across_windows_retrigger_and_late_voice(self):
        wave = np.zeros(60 * inf.SR, np.float32)
        wave[24 * inf.SR:40 * inf.SR] = 1
        wave[24 * inf.SR] = 2
        wave[28 * inf.SR] = 2
        wave[39 * inf.SR] = 3
        wave[57 * inf.SR:59 * inf.SR] = -1
        args = (self.enc, self.net, wave, torch.device("cpu"))
        expected = [("S1", 21, 24., 28.), ("S1", 21, 28., 39.), ("A1", 24, 57., 59.)]
        self.assertEqual(inf.transcribe(*args, presence_threshold=0.5), expected)
        self.assertEqual(self.net.lengths, [3000, 3000, 2000])
        with patch.object(inf, "_RAM_BYTES", 1), patch.object(inf, "_STRIP_BYTES", 72000):
            self.assertEqual(inf.transcribe(*args, presence_threshold=0.5), expected)

    def test_crossfade_rejects_edge_artifacts(self):
        wave = np.ones(55 * inf.SR, np.float32)
        base = inf._predict

        def corrupt(enc, net, wave, start, count, device):
            scores, presence = base(enc, net, wave, start, count, device)
            # The overlapping window has reliable predictions at both seams.
            if start == 0:
                scores[-80:, 0, 0, 1] = -9
            else:
                scores[:80, 0, 0, 1] = -9
            return scores, presence

        with patch.object(inf, "_predict", corrupt):
            self.assertEqual(inf.transcribe(self.enc, self.net, wave, "cpu"),
                             [("S1", 21, 0., 55.)])

    def test_reject_invalid_and_restore_model(self):
        for data in (np.zeros(0), np.zeros((1, 1)), np.array([np.nan])):
            with self.assertRaises(ValueError):
                inf.transcribe(self.enc, self.net, data, "cpu")
        bad = FakeHead(fail=True).train()
        with self.assertRaises(ValueError):
            inf.transcribe(self.enc, bad, np.zeros(300), "cpu")
        self.assertTrue(bad.training)
        self.assertFalse(self.enc.training)

    def test_start_policy(self):
        for n in (1, 3000, 3001, 3900, 5500, 5501, 6000, 15000, 1234567):
            starts = inf._starts(n)
            self.assertEqual(starts[0], 0)
            self.assertLessEqual(n - starts[-1], 3000)
            if len(starts) > 1:
                self.assertGreater(n - starts[-1], 1500)
            self.assertTrue(all(1500 <= b - a <= 2500 for a, b in zip(starts, starts[1:])))


class MidiTests(unittest.TestCase):
    @staticmethod
    def render(events):
        stream = BytesIO()
        inf.write_midi(events, stream)
        stream.seek(0)
        return mido.MidiFile(file=stream)

    def test_track_timing_and_rearticulation(self):
        midi = self.render([("S1", 60, 0., .25), ("B1", 48, .25, 1.0), ("S1", 60, .25, .5)])
        self.assertEqual([track.name for track in midi.tracks], ["S1", "B1"])
        self.assertAlmostEqual(midi.length, 1.0)
        notes = [msg for msg in midi.tracks[0] if msg.type in ("note_on", "note_off")]
        self.assertEqual([msg.type for msg in notes], ["note_on", "note_off"] * 2)
        self.assertEqual([msg.time for msg in notes], [0, 250, 0, 250])

    def test_channels_and_silence(self):
        midi = self.render([(v, 60, 0., .5) for v in inf.LABELS])
        channels = {msg.channel for track in midi.tracks for msg in track if msg.type == "note_on"}
        self.assertNotIn(9, channels)
        self.assertEqual(len(channels), len(inf.LABELS))
        self.assertEqual(self.render([]).length, 0)
        with self.assertRaises(ValueError):
            self.render([("A1", 44, .25, .25)])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
