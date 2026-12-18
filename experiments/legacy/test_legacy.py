"""Synthetic interface checks. No legacy code, checkpoints or audio required."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.legacy import legacy_val as pag, pawct_val as paw, runtime
from experiments.dettato import det_eval


class TestBaselines(unittest.TestCase):
    def test_checkpoint_guard(self):
        with patch.dict("os.environ", {"CHOIRTRACE_D2_SHA256": "missing"}):
            with self.assertRaises(ValueError):
                runtime.pin("D2")

    def test_settings(self):
        for p, expected in [(pag, (0.07, 0.03, 0.003)), (paw, (0.05, 0.01, 0.01))]:
            cfg = json.loads(p.CFG.read_text())["public_code_overrides"]
            self.assertEqual(
                tuple(cfg["post"][s + "_threshold"] for s in ("frame", "onset", "offset")), expected
            )
            self.assertEqual(cfg["choral"]["enable"], p is paw)

    def test_shared_assignment(self):
        self.assertEqual(pag.assign([], None, {}, "cpu"), [])
        fake = NS(
            VOICE_NAMES=tuple("SATB"),
            DEFAULT_RANGE_MAXS=[],
            DEFAULT_RANGE_MINS=[],
            infer_song=lambda *args: dict(logits=np.eye(4), pred_voice=[0, 1, 2, 3]),
            build_model_from_checkpoint=lambda ck, dev: ck["test"],
            predicted_note_events_to_input_events=lambda name, rows, hz: [NS(**r) for r in rows],
        )
        st = dict(onset_hz=100, segment_notes=4, eval_stride=2, range_margin=2)
        events = [dict(onset_time=0.0, offset_time=0.5, midi_note=60) for _ in "SATB"]
        with patch.dict(
            sys.modules,
            {
                name: fake
                for name in (
                    "infer_midi_voice_assignment",
                    "train_midi_voice_assignment",
                    "evaluate_audio_midi_voice_assignment",
                )
            },
        ), patch.object(pag, "reviewed_sources", return_value=HERE.parents[1]):
            model = pag.build_model_from_checkpoint(dict(test="mock"), "cpu")
            self.assertEqual(model, "mock")
            notes = pag.assign(events, model, st, "cpu")
            self.assertEqual(notes, [(v, 60, 0.0, 0.5) for v in "SATB"])
            self.assertEqual(pag.evaluate([(notes, notes)])["macro_f1"], 1.0)
            self.assertEqual(det_eval.evaluate([(notes, notes)])["macro_f1"], 1.0)
            fake.infer_song = lambda *args: dict(logits=np.eye(4), pred_voice=[-1, 1, 2, 3])
            with self.assertRaises(AssertionError):
                pag.assign(events, model, st, "cpu")

    def test_native_voices(self):
        def events(stream):
            return (
                [
                    dict(midi_note=60 + stream["frame_output"][0, 0], onset_time=0.0, offset_time=1.0),
                    dict(midi_note=61, onset_time=-1.0, offset_time=0.0),
                ],
                None,
            )

        net = NS(post_processor=NS(output_dict_to_midi_events=events))
        tensors = {k: np.arange(4).reshape(1, 4, 1) for k in paw.KEYS}
        notes, bad = paw.decode(tensors, net)
        self.assertEqual(notes, [(v, 60 + i, 0.0, 1.0) for i, v in enumerate("SATB")])
        self.assertEqual(bad, 4)


if __name__ == "__main__":
    unittest.main()
