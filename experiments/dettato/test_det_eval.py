"""Synthetic checks. No private data, Dettato package, models or accelerator."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.dettato import det_eval as det


class Checks(unittest.TestCase):
    def test_raw_and_repaired_flow(self):
        model = object()

        def repair(transcriber, audio, batch):
            self.assertEqual((len(audio), audio.dtype, batch), (16000, np.float32, 2))
            raw = dict(pitch=np.array([60, 60]), onset=np.array([0.1, 0.1]),
                       offset=np.array([0.3, 0.4]), slot=np.array([1, 2]))
            fixed = {k: v[:1] for k, v in raw.items()}
            return fixed, raw, dict(transcribed=2, kept=1, dropped=1, inserted=0)

        def assign(events, net, settings, dev):
            self.assertIs(net, model)
            return [(voice, e["midi_note"], e["onset_time"], e["offset_time"])
                    for voice, e in zip("SA", events)]

        modules = {
            "dettato.evidence.features": SimpleNamespace(MAX_S_1PASS=250),
            "experiments.legacy": SimpleNamespace(legacy_val=SimpleNamespace(assign=assign)),
        }
        state = (None, repair, model, {}, det.torch.device("cpu"))
        with patch.dict(sys.modules, modules):
            pred, changes = det.predict(np.zeros(24000), state)
        self.assertEqual(changes["slot2"], 1)
        self.assertEqual([e[0] for e in pred["raw"]], ["S", "A"])
        self.assertEqual(pred["repair"], pred["raw"][:1])

    def test_unison(self):
        notes = [("S", 60, 1, 1.4), ("A", 60, 1, 1.4)]
        blind, diag, scores = det.score(notes, notes, 2)
        self.assertEqual(blind, [2, 1, 1, 1])
        self.assertEqual(diag["same_grid_va"], 0)
        self.assertEqual(scores["macro_f1"], 1)

    def test_voice_swap(self):
        blind, _, scores = det.score([("A", 60, 1, 1.2)], [("S", 60, 1, 1.2)], 2)
        self.assertEqual(blind, [1, 1, 1, 1])
        self.assertEqual(scores["macro_f1"], 0)

    def test_empty(self):
        blind, diag, _ = det.score([("S", 60, 1, 1.4)], [], 2)
        self.assertEqual(blind, [1, 0, 0, 0])
        self.assertEqual(diag["empty"], 1)

    def test_timing(self):
        ref = [("A", 60, 1, 1.2)]
        for onset, offset, counts in [
            (1.05, 1.24, [1, 1, 1, 1]),
            (1.05, 1.5, [1, 1, 1, 0]),
            (1.06, 1.24, [1, 1, 0, 0]),
        ]:
            self.assertEqual(det.score(ref, [("A", 60, onset, offset)], 2)[0], counts)

    def test_invalid_times(self):
        y = dict(
            pitch=np.array([60, 62, 64]),
            onset=np.array([-0.01, 0.0, 1.0]),
            offset=np.array([0.2, 0.8, 0.9]),
        )
        self.assertEqual(
            det.unpack_events(y), ([dict(midi_note=62, onset_time=0.0, offset_time=0.8)], 2)
        )
        y["offset"][1] = np.nan
        with self.assertRaises(AssertionError):
            det.unpack_events(y)

    def test_digest(self):
        raw = b"predictions"
        with patch.object(Path, "read_bytes", return_value=raw):
            self.assertEqual(det.pinned("test", hashlib.sha256(raw).hexdigest()), raw)
            with self.assertRaises(ValueError):
                det.pinned("test", "0" * 64)

    def test_reference_guards(self):
        events = [("T", 56, 0.0, 0.25)]
        row = dict(id="x", group="work", scores=det.evaluate([(events, events)]))
        audit = dict(fold="val", data={}, arm="D2", decoding=dict(method="greedy"), records=[row])
        args = SimpleNamespace(d2=None, d2_sha256=None, pagct=None, pagct_sha256=None)

        def check(first, second):
            with patch.object(det, "pinned", side_effect=[json.dumps(first), json.dumps(second)]):
                return det.references(args, {})

        self.assertEqual(check(audit, row), (audit, [row]))
        with self.assertRaises(ValueError):
            check(dict(audit, fold="test"), row)
        with self.assertRaises(ValueError):
            check(audit, dict(row, group="other"))


if __name__ == "__main__":
    unittest.main()
