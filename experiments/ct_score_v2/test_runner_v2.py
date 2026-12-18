"""Exercise the public stage boundaries without real data or a worker."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import ct_v2 as ct
from meter_v2 import METERS, width
import score_decode
from test_source_v2 import fixture


def complete(folder, report):
    ct.dump(folder / "result.json", report)
    ct.dump(folder / "stage.exit", 0)
    return ct.sha(folder / "result.json")


class StageTests(unittest.TestCase):
    def setUp(self):
        self.runs = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.multiple(
            ct, RUNS=self.runs, SRC=self.runs / "predictions.json",
            OLD=self.runs / "baseline", TR=self.runs / "inventory"))
        self.pins = {"split": "synthetic", "code": ct.code_digest(ct.HERE),
                     "v1_code": ct.code_digest(ct.V1)}
        self.args = SimpleNamespace()
        smoke = ct.stage("smoke")
        smoke.mkdir()
        self.args.previous_sha256 = complete(smoke, dict(mode="smoke", **self.pins))

    def test_stage_guards(self):
        ct.previous("smoke", self.pins, self.args)
        with self.assertRaises(ValueError):
            ct.previous("smoke", dict(self.pins, split="changed"), self.args)
        with self.assertRaises(ValueError):
            ct.stage("test")
        self.args.previous_sha256 = "0" * 64
        with self.assertRaises(ValueError):
            ct.previous("smoke", self.pins, self.args)
        with self.assertRaises(FileExistsError):
            ct.dump(ct.stage("smoke") / "result.json", {})

    def test_manifest_is_exhaustive(self):
        folder = self.runs / "code"
        folder.mkdir()
        script = folder / "test.py"
        script.write_text("# synthetic")
        manifest = folder / "SHA256SUMS"
        manifest.write_text(ct.sha(script) + "  test.py\n")
        ct.code_digest(folder)
        (folder / "extra.py").touch()
        with self.assertRaises(ValueError):
            ct.code_digest(folder)
        script.write_text("# changed")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            ct.code_digest(folder)

    def test_calibration_and_paired_scoring(self):
        """Fit a tiny forest fixture, round-trip both versions and reject drift."""
        with redirect_stdout(StringIO()):
            self._pipeline()

    def _pipeline(self):
        notes = [(v, p, i / 2, (i+1) / 2) for i in range(8)
                 for v, p in zip("SATB", (72, 65, 57, 48))]
        examples = [dict(notes=notes, meter=m, bars=[0, width(m)], qpm=120, work=str(i))
                    for i, m in enumerate(METERS)]
        cfg, trees = ct.train(examples)
        self.assertEqual((cfg["trees"], cfg["folds"], cfg["rows"]), (128, 4, 24))
        train = ct.stage("train")
        train.mkdir()
        table = train / "tables.npz"
        ct.np.savez_compressed(table, **trees)
        self.args.previous_sha256 = complete(
            train, dict(cfg, mode="train", tables_sha=ct.sha(table), **self.pins))
        index = {str(i): dict(song_id=str(i), group_id=str(min(i, 96)), split="val",
                              source="synthetic", review_part_map=str(int(i >= 19)),
                              manifest=f"organized_mp3_200/{i}/manifest.json")
                 for i in range(101)}
        records = [dict(id=str(i), group=index[str(i)]["group_id"], predictions=notes)
                   for i in range(98)]
        ct.dump(ct.SRC, dict(run="d201", fold="val", arm="D2", mode="aligned",
                             decoder="muscriptor-small", seed=6416, steps=2000, data={},
                             decoding=dict(method="greedy"), records=records,
                             excluded=["98", "99", "100"]))
        self.args.d2_sha256 = ct.sha(ct.SRC)
        export = ct.stage("export")
        export.mkdir()
        # No validation ZIP exists until the blind export is complete.
        summary = ct.export(export, index, {}, self.pins, self.args)
        self.assertEqual(summary["parsed"], 98)
        self.args.previous_sha256 = complete(export, dict(summary, mode="export", **self.pins))

        z, _, _ = fixture()
        archive = self.runs / "synthetic.zip"
        with z, ZipFile(archive, "w") as out:
            for record in records:
                for name in z.namelist():
                    out.writestr(name.replace("/7/", "/" + record["id"] + "/"), z.read(name))
        xml = ct.OLD / "xml"
        xml.mkdir(parents=True)
        old = score_decode.to_xml(score_decode.decode(notes))
        pred = ct.read_score(old, {})
        comparisons, files = [], {}
        roster = ct.OLD / "records.jsonl"
        with ZipFile(archive) as z, roster.open("x") as stream:
            for record in records:
                sid = record["id"]
                p = xml / (sid + ".musicxml")
                p.write_bytes(old)
                files[sid] = ct.sha(p)
                row, ref = ct.inspect(z, index[sid])
                if ref is not None:
                    row["scores"] = ct.compare(ref, pred)
                    comparisons.append(row["scores"])
                stream.write(json.dumps(row) + "\n")
        self.assertEqual(len(comparisons), 19)
        ct.dump(ct.OLD / "exports.json", dict(sha=files, errors={}))
        self.args.v1_exports_sha256 = ct.sha(ct.OLD / "exports.json")
        self.args.v1_val_sha256 = complete(ct.OLD, dict(
            version="ct-score-v1", mode="val", manifest=self.pins["v1_code"],
            split=self.pins["split"], d2=self.args.d2_sha256, records_sha=ct.sha(roster),
            score=ct.aggregate(comparisons)))
        score = ct.stage("score")
        score.mkdir()
        paired = ct.score(score, index, archive, self.pins, self.args)
        self.assertEqual(paired["coverage"]["works"], 19)
        self.assertEqual(paired["bootstrap"]["draws"], 2000)
        self.args.v1_exports_sha256 = "0" * 64
        with self.assertRaisesRegex(ValueError, "exports"):
            ct.score(score, index, archive, self.pins, self.args)
