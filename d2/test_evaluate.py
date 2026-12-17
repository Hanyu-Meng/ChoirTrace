"""CPU-only, in-memory validation tests. No datasets, weights or GPU locks."""
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from d2 import evaluate as ev
from uncertainty import paired


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.files = {}
        self.paths = {Path("/mock/runs/run1")}
        self.info = {"splits": "dummy"}
        self.val = Path("/mock/runs/run1/val_greedy/result.json")
        self.net = Mock(arm="C1", use_mix=False)
        self.cfg = dict(run="run1", arm="C1", decoder="muscriptor-small", mode="base",
                        steps=600, limit=0, seed=42, clip_sha="b"*64, data=self.info)
        self.restore = Mock(return_value=(self.net, self.cfg, "a"*64))
        self.expected = {"val": {"ok", "skipped"}, "you": {f"r{i}" for i in range(40)}}
        self.audio = np.zeros(ev.SR, dtype=np.float32)
        self.note = [("A1", 62, .2, .8)]

        def subset(fold, excluded):
            if fold == "val":
                excluded["skipped"] = "invalid_mapping"
                yield "ok", "w", self.audio, self.note, .012
            elif fold == "you":
                for i in range(40):
                    yield f"r{i}", f"work{i%24}", self.audio, self.note, .012
            else:
                self.fail("non-validation data requested")

        def generate(enc, net, wav, device, *, audit, limit):
            self.assertEqual(net, self.net)
            self.assertIs(wav, self.audio)
            self.assertEqual(device.type, "cpu")
            self.assertEqual(limit, 2000)
            self.assertEqual(net.use_mix, enc is not None)
            audit.update(windows=1, tokens=8, limit_hits=0, missing_eos=0, notes=1, issues={})
            return self.note

        self.enc = Mock()
        self.gpu = Mock(side_effect=lambda: contextlib.nullcontext(torch.device("cpu")))
        self.protocol = Mock(return_value=self.info)
        self.transcribe = Mock(side_effect=generate)
        for p in (
            patch.multiple(ev, RUNS=Path("/mock/runs"), LOCK=Path("/mock/decision.json"),
                           _restore=self.restore, subset=subset, _expected=self.expected.__getitem__,
                           read=self.files.__getitem__, write_json=self.files.__setitem__,
                           checksum=lambda path: "c"*64, gpu=self.gpu, protocol=self.protocol,
                           transcribe=self.transcribe, encoder=self.enc),
            patch.object(Path, "resolve", lambda p: p),
            patch.object(Path, "is_symlink", lambda p: False),
            patch.object(Path, "exists", lambda p: p in self.paths or p in self.files),
            patch.object(Path, "is_dir", lambda p: p in self.paths),
            patch.object(Path, "is_file", lambda p: p in self.files),
            patch.object(Path, "mkdir", lambda p, **kw: self.paths.add(p)),
            patch.object(Path, "glob", lambda p, mask: (x for x in self.paths
                                                       if x.parent == p and x.match(mask))),
        ):
            p.start()
            self.addCleanup(p.stop)
        capture = contextlib.redirect_stdout(io.StringIO())
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def test_sequential_validation_and_records(self):
        with patch("sys.argv", ["d2.evaluate", "val", "run1"]):
            ev.main()
        val = self.files[self.val]
        self.assertEqual(val["excluded"], {"skipped": "invalid_mapping"})
        self.assertEqual(val["scores"]["macro_f1"], 1.)
        self.assertEqual(val["generation"]["tokens"], 8)
        self.assertEqual(val["records"][0]["predictions"], self.note)
        self.assertGreaterEqual(val["rtf"], .012)
        external = ev.score("run1", "you")
        self.assertEqual(external["val_sha256"], "c"*64)
        self.assertEqual(len(external["records"]), 40)
        self.assertEqual(external["generation"]["windows"], 40)
        self.assertEqual(paired(external["records"], external["records"], n=20)["groups"], 24)
        json.dumps(external, allow_nan=False)
        self.enc.assert_not_called()
        with self.assertRaisesRegex(ValueError, "already exists"):
            ev.score("run1", "you")

    def test_d2_uses_mix_encoder(self):
        self.net.arm, self.net.use_mix = "D2", True
        self.cfg.update(arm="D2", mode="aligned")
        result = ev.score("run1", "val")
        self.enc.assert_called_once_with(torch.device("cpu"))
        self.assertEqual(result["arm"], "D2")
        self.net.eval.assert_called_once()

    def test_no_test_access_or_validation_after_lock(self):
        for fold in ("test", "freeze", "train"):
            with self.assertRaises(ValueError):
                ev.score("run1", fold)
        self.protocol.assert_not_called()
        self.paths.add(ev.LOCK)
        with self.assertRaisesRegex(ValueError, "closed"):
            ev.score("run1", "val")
        self.gpu.assert_not_called()
        self.restore.assert_not_called()

    def test_unsealed_data_rejected_before_gpu(self):
        self.protocol.side_effect = ValueError("bad seal")
        with self.assertRaisesRegex(ValueError, "bad seal"):
            ev.score("run1", "val")
        self.gpu.assert_not_called()
        self.assertFalse(self.files)

    def test_restore_failure_smoke_and_wrong_run(self):
        self.restore.side_effect = ValueError("checkpoint mismatch")
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            ev.score("run1", "val")
        self.restore.side_effect = None
        for changes in (dict(limit=1), dict(smoke=True), dict(run="other"), dict(data={}),
                        dict(arm="C2"), dict(decoder="conformer")):
            with patch.dict(self.cfg, changes), self.assertRaises(ValueError):
                ev.score("run1", "val")
        self.transcribe.assert_not_called()
        self.assertFalse(self.files)

    def test_you_requires_same_verified_validation(self):
        with self.assertRaisesRegex(ValueError, "internal validation first"):
            ev.score("run1", "you")
        ev.score("run1", "val")
        for changes in (dict(checkpoint="e"*64), dict(decoding={}), dict(clip_sha="d"*64),
                        dict(records=[]), dict(excluded={})):
            with patch.dict(self.files[self.val], changes), self.assertRaises(ValueError):
                ev.score("run1", "you")
        self.assertEqual(self.transcribe.call_count, 1)
        self.assertEqual(set(self.files), {self.val})

    def test_missing_data_and_generation_failure_leave_no_published_scores(self):
        self.expected["val"].add("missing")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            ev.score("run1", "val")
        self.transcribe.side_effect = RuntimeError("generation failed")
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            ev.score("run1", "val")
        self.assertFalse(self.files)
        self.assertNotIn(self.val.parent, self.paths)


if __name__ == "__main__":
    unittest.main()
