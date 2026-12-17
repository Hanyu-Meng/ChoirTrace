"""Run with python3 -B -m unittest discover -s tools -q; no training data required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import export_runs as exporter
else:
    import export_runs as exporter


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "runs"
        self.root.mkdir()
        self.output = self.root.parent / "review.json"

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf8")

    def make(self, name="base01", decoder="tcn", mode="base", **cfg):
        path = self.root / name
        settings = dict(run=name, decoder=decoder, mode=mode, steps=300, seed=6416,
                        limit=0, data={"hidden": "/private/archive"})
        settings.update(cfg)
        self.write(path / "config.json", settings)
        self.write(path / "status.json", dict(state="done", step=settings["steps"],
                   checkpoint="a" * 64, loss=0.35, reason="do not publish"))
        return path

    def score(self, path, fold="val", preset="default", count=2, **other):
        scores = dict(recordings=count, macro_f1=.5, macro_offset_f1=.4,
                      presence_f1=.6, voice_agnostic_micro_f1=.7)
        result = dict(run=path.name, fold=fold, peak_mib=100, rtf=.025,
                      checkpoint="a" * 64, data={"hidden": "/private/archive"},
                      scores=scores, records=[dict(id="private-id", predictions=["sample"])] * count)
        result.update(other)
        self.write(path / (fold + "_" + preset) / "result.json", result)

    def test_arm_mapping_and_modes(self):
        for letter, decoder in zip("ABCD", ("tcn", "conformer", "muscriptor-small", "muscriptor-small")):
            for suffix, mode in (("1", "base"), ("2", "aligned")):
                arm = letter + suffix
                self.make(arm + "01", decoder, mode, arm=arm)
        rows = exporter.snapshot(self.root)
        self.assertEqual([r["arm"] for r in rows], ["A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2"])
        self.make("cfshifted01", "conformer", "shifted")
        self.make("d2anonymous01", "muscriptor-small", "anonymous", arm="D2")
        controls = {r["id"]: r["arm"] for r in exporter.snapshot(self.root)}
        self.assertEqual(controls["cfshifted01"], "B2")
        self.assertEqual(controls["d2anonymous01"], "D2")

    def test_only_aggregate_results_leave_directory(self):
        path = self.make()
        for fold in ("val", "you", "test"):
            self.score(path, fold, count=40 if fold == "you" else 2)
        self.score(path, preset="sensitive", checkpoint="b" * 64)
        self.score(path, preset="strict", run="other")
        self.score(path, preset="greedy")
        self.score(path, preset="private-label")
        row, = exporter.snapshot(self.root)
        self.assertEqual(set(row), {"id", "arm", "state", "step", "steps", "mode", "seed",
                                    "smoke", "loss", "curve", "results"})
        self.assertEqual([s["fold"] for s in row["results"]], ["val", "you", "test"])
        self.assertEqual(row["results"][1], dict(fold="you", preset="default", recordings=40,
                         macroF1=.5, offsetF1=.4, presenceF1=.6, agnosticF1=.7, rtf=.025, peakMiB=100))
        for marker in ("private", "sample", "archive", "do not publish", "records", "a" * 64):
            self.assertNotIn(marker, json.dumps(row))

    def test_incremental_and_partial_tail(self):
        path = self.make()
        self.write(path / "status.json", dict(state="running", step=120, loss=.18))
        self.score(path)
        log = path / "steps.jsonl"
        with log.open("w") as stream:
            for i in range(1, 134):
                print(json.dumps(dict(step=i, steps=300, loss=i / 100, crops=["not-public"])), file=stream)
            stream.write('{"step":134,')
        exporter.export(self.root, self.output)
        row, = json.loads(self.output.read_text())
        self.assertEqual((row["step"], row["loss"]), (133, 1.33))
        self.assertEqual(len(row["curve"]), 120)
        self.assertEqual((row["curve"][0]["step"], row["curve"][-1]["step"]), (1, 133))
        self.assertFalse(row["results"])
        old = self.output.stat().st_ino
        exporter.export(self.root, self.output)
        self.assertEqual(self.output.stat().st_ino, old)
        with log.open("a") as stream:
            stream.write('"loss":1.34}\n')
        exporter.export(self.root, self.output)
        self.assertEqual(json.loads(self.output.read_text())[0]["step"], 134)
        self.assertNotIn("not-public", self.output.read_text())

    def test_failed_or_smoke_never_scores(self):
        failed = self.make("cfbase01", "conformer")
        self.write(failed / "status.json", {"state": "failed", "reason": "sensitive details"})
        self.score(failed)
        self.score(self.make("smoke01", limit=3))
        self.score(self.make("d2smoke01", "muscriptor-small", "aligned", arm="D2", steps=2),
                   preset="greedy")
        rows = {r["id"]: r for r in exporter.snapshot(self.root)}
        self.assertEqual(rows["cfbase01"]["state"], "failed")
        self.assertIsNone(rows["cfbase01"]["step"])
        self.assertIsNone(rows["cfbase01"]["loss"])
        self.assertTrue(rows["smoke01"]["smoke"] and rows["d2smoke01"]["smoke"])
        self.assertTrue(all(not r["results"] for r in rows.values()))
        self.assertNotIn("sensitive details", json.dumps(rows))

    def test_reject_invalid_values_and_incomplete_you(self):
        path = self.make("d201", "muscriptor-small", "aligned", arm="D2", seed=True)
        self.score(path, "you", "greedy", count=39)
        self.score(path, "test", "greedy", records=[])
        self.score(path, "val", "greedy", scores=dict(recordings=2, macro_f1=float("nan"),
                   macro_offset_f1="0.7", presence_f1=True, voice_agnostic_micro_f1=1.1),
                   rtf=float("inf"), peak_mib=-1)
        row, = exporter.snapshot(self.root)
        self.assertIsNone(row["seed"])
        score, = row["results"]
        for key in ("macroF1", "offsetF1", "presenceF1", "agnosticF1", "rtf", "peakMiB"):
            self.assertIsNone(score[key])
        json.dumps(row, allow_nan=False)

    def test_untrusted_labels_bad_files_and_links(self):
        name = "secret_" + "x" * 27
        valid = self.make(name)
        self.make("invalid.name")
        self.make("badmode", mode="secret_value")
        self.make("badarm", "muscriptor-small", "aligned", arm="C1")
        self.make("badshape", mode={"secret": 1})
        bad = self.make("bad")
        (bad / "config.json").write_bytes(b"{invalid")
        link = self.root / "alias"
        link.symlink_to(valid, target_is_directory=True)
        fake = self.root.parent / "outside.json"
        self.write(fake, {"step": 300, "loss": 999})
        (valid / "steps.jsonl").symlink_to(fake)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exporter.export(self.root, "-")
        self.assertNotIn("secret", stream.getvalue())
        row, = json.loads(stream.getvalue())
        self.assertRegex(row["id"], r"^A1-[0-9a-f]{12}$")
        self.assertEqual(row["loss"], .35)
        self.output.symlink_to(fake)
        for output in (self.output, valid / "status.json"):
            with self.assertRaises(ValueError):
                exporter.export(self.root, output)


if __name__ == "__main__":
    unittest.main()
