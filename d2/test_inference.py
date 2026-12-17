"""Synthetic CPU inference tests. Run python -B -m unittest d2.test_inference."""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.signal import resample_poly
import torch

from frontend import SR
from metrics import evaluate
from d2 import inference as inf, events as ev


def stub(use_mix, outputs):
    model = Mock(use_mix=use_mix, training=False)
    model.generate.side_effect = outputs
    return model


class TestTranscribe(unittest.TestCase):
    @patch.object(inf, "embed")
    def test_mert_grid_resampling_and_ties(self, embed):
        audio = np.random.default_rng(3).normal(size=31 * SR + 1).astype(np.float32)
        expected16 = resample_poly(audio, 2, 3)
        features = torch.arange(1500, dtype=torch.float32) / 7
        embed.side_effect = [x[None, :, None].expand(1, 750, 1024) for x in features.chunk(2)]
        notes = [("T5", 62, 0.5, 5.), ("S1", 69, 4.75, 30.5),
                 ("A1", 69, 23.45, 30.5), ("B1", 40, 30., 31.)]
        clips = [ev.encode_clip(notes, start) for start in range(0, 31, 5)]
        model = stub(True, clips)
        audit = {}
        predicted = inf.transcribe(object(), model, audio, "cpu", audit=audit)
        self.assertEqual(predicted, notes)
        self.assertEqual(evaluate([(notes, predicted)])["macro_f1"], 1.)
        self.assertEqual(embed.call_count, 2)
        self.assertEqual((audit["windows"], audit["notes"], audit["issues"]), (7, 4, {}))
        self.assertEqual(audit["tokens"], sum(map(len, clips)))
        for i, call in enumerate(embed.call_args_list):
            segment = audio[30 * SR * i:30 * SR * (i + 1)]
            expected = np.pad(segment, (0, 30 * SR - len(segment)))
            np.testing.assert_array_equal(call.args[1].numpy(), expected[None])
        for i, call in enumerate(model.generate.call_args_list):
            wav, valid, mix = call.args
            self.assertEqual(call.kwargs["previous"], tuple(clips[i][:clips[i].index(ev.TIE)+1]))
            self.assertEqual(call.kwargs["limit"], ev.MAX_LEN)
            self.assertEqual((wav.shape, valid.shape, mix.shape), ((1, 80000), (1, 501), (1, 125, 1024)))
            self.assertEqual((wav.dtype, valid.dtype, mix.dtype), (torch.float32, torch.bool, torch.float32))
            self.assertEqual(int(valid.sum()), 500 if i < 6 else 101)
            self.assertFalse(bool(valid[0, -1]))
            part = expected16[i*80000:(i+1)*80000]
            np.testing.assert_array_equal(wav.numpy(), np.pad(part, (0, 80000-len(part)))[None])
            torch.testing.assert_close(mix[0, :, 0], features[i*125:(i+1)*125].half().float())

    @patch.object(inf, "embed", side_effect=AssertionError("C arms must not embed audio"))
    def test_no_mert_and_trim_and_reset(self, embed):
        first = [ev.TIE, ev.PART_TOKEN["B2"], ev.ON, ev.PITCH + 43, ev.EOS]
        model = stub(False, [first, [ev.TIE, ev.EOS]])
        signal = np.ones(SR // 2, dtype=np.float32)
        self.assertEqual(inf.transcribe(None, model, signal, "cpu"), [("B2", 43, 0., .5)])
        self.assertEqual(inf.transcribe(None, model, signal, "cpu"), [])
        for call in model.generate.call_args_list:
            self.assertIsNone(call.args[2])
            self.assertEqual(call.kwargs["previous"], (ev.TIE,))
        embed.assert_not_called()

    def test_limit_and_malformed_events_observable(self):
        model = stub(False, [[ev.TIE, ev.PITCH + 62, ev.ON], [ev.TIE, ev.EOS]])
        audit = {}
        with self.assertWarnsRegex(RuntimeWarning, "limit_hits=1"):
            result = inf.transcribe(None, model, np.zeros(6 * SR), "cpu", limit=3, audit=audit)
        self.assertEqual(result, [])
        self.assertEqual((audit["limit_hits"], audit["missing_eos"]), (1, 1))
        self.assertEqual(audit["anomalies"][0]["window"], 0)
        self.assertEqual(audit["issues"], {"invalid event": 1, "missing EOS": 1})
        json.dumps(audit, allow_nan=False)

    def test_failure_localized(self):
        for failure in (RuntimeError("decoder failure"), [ev.ON, ev.EOS]):
            audit = {}
            model = stub(False, [[ev.TIE, ev.EOS], failure])
            with self.assertRaisesRegex(RuntimeError, "window 1"):
                inf.transcribe(None, model, np.zeros(6 * SR), "cpu", audit=audit)
            self.assertEqual(audit["failed_window"], 1)

    def test_reject_bad_inputs(self):
        for audio in ([], [[0., 0.]], [float("nan")]):
            with self.assertRaises(ValueError):
                inf.transcribe(None, stub(False, []), audio, "cpu")
        model = stub(True, [])
        with self.assertRaisesRegex(ValueError, "MERT"):
            inf.transcribe(None, model, np.ones(SR), "cpu")
        with patch.object(inf, "embed", return_value=torch.zeros(1, 125, 1024)):
            with self.assertRaisesRegex(ValueError, "embedding"):
                inf.transcribe(object(), model, np.ones(SR), "cpu")
        model.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
