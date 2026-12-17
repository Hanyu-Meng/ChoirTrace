"""In-memory training data checks. No archives, cache files or model weights."""
from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.signal import resample_poly
import torch

from frontend import PART, SR
from d2 import data, events


def item(sid="7", duration=11.25):
    prefix = f"organized_mp3_200/{sid}/{sid}_"
    return dict(id=sid, master=prefix + "master.mp3", samples=round(SR * duration),
                valid=[True] * 12, stems={v: prefix + v + ".mp3" for v in ("S1", "T1")},
                notes=[("S1", 72, 0., 5.), ("T1", 60, 5., 11.2)],
                qc=dict(song_id=sid, split="train", invalid_voices=[],
                        per_voice={v: dict(ok=True) for v in ("S1", "T1")}))


class TestData(unittest.TestCase):
    def setUp(self):
        self.item = item()
        self.db = Mock()
        self.db.rows.return_value = [dict(song_id="7", review_part_map="0", master=self.item["master"])]
        self.db.read_member.side_effect = lambda name: name
        self.audio = np.random.default_rng(2).standard_normal(self.item["samples"]).astype(np.float32)
        def audio(path):
            return self.audio if path == self.item["master"] else np.ones_like(self.audio)
        self.files = {}
        self.root = Path("mock")
        times = torch.arange(750, dtype=torch.float32).view(1, 750, 1)
        def embed(_, wav):
            self.assertEqual(tuple(wav.shape), (1, 30 * SR))
            return (times + (1000 if wav[0, 0] == 1 else 0)).expand(1, 750, 1024)
        for mocked in (
            patch.object(data, "read_audio", side_effect=audio),
            patch.object(data, "embed", side_effect=embed),
            patch.object(data, "_save", side_effect=self.files.__setitem__),
            patch.object(Path, "is_file", new=lambda path: path in self.files),
            patch.object(data.np, "load", side_effect=lambda p, **kwargs: self.files[p]),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    def fetch(self, start, size, voice):
        return data.fetch(self.db, self.root, self.item, ("7", start, size, voice), None, "cpu")

    def test_eligible_windows_and_audit(self):
        masked = item("9")
        masked["valid"][0] = False
        sparse = item("8", 15.5)
        sparse["notes"] = [("S1", 72, 0., 1.), ("T1", 60, 10., 12.), ("T1", 60, 11., 12.)]
        items = {"9": masked, "7": self.item, "8": sparse}
        jobs = [(sid, 0, it["samples"], "S1") for sid, it in items.items()]
        audit = {}
        selected = data.clips(items, jobs, audit=audit)
        self.assertEqual(selected, [("7", 0, 5*SR, "S1"), ("7", 5*SR, 5*SR, "T1"),
                                    ("7", 10*SR, 30000, "T1"), ("8", 0, 5*SR, "S1")])
        self.assertEqual(audit["excluded"], {"9": "masked_voice"})
        self.assertEqual(audit["skipped_windows"], {"short_tail": 1, "silent": 1, "unencodable": 1})
        self.assertEqual(sorted(selected), sorted(data.clips(items, jobs[::-1])))

    def test_fetch_same_parent_different_stems(self):
        self.fetch(0, 5*SR, "S1")
        wav, mix, stem, mask, v, ids = self.fetch(5*SR, 5*SR, "T1")
        self.assertEqual((wav.shape, mix.shape, stem.shape), ((1, 80000), (1, 125, 1024), (1, 125, 1024)))
        self.assertTrue(all(x.dtype == torch.float32 for x in (wav, mix, stem)))
        expected = resample_poly(self.audio, 2, 3)[80000:160000]
        np.testing.assert_allclose(wav[0].numpy(), expected, atol=1e-6)
        self.assertEqual((mix[0, 0, 0].item(), stem[0, -1, 0].item()), (125, 1249))
        self.assertEqual((mask.shape, mask.dtype, int(mask.sum())), ((1, 501), torch.bool, 500))
        self.assertFalse(bool(mask[0, -1]))
        self.assertEqual(v.tolist(), [PART["T1"]])
        self.assertEqual((v.dtype, ids.dtype), (torch.long, torch.long))
        self.assertEqual(ids.tolist(), [events.encode_clip(self.item["notes"], 5., 5.)])
        self.assertEqual(int(ids[0, -1]), events.EOS)
        self.assertNotIn(events.BOS, ids)
        self.assertEqual(set(self.files), {self.root / "d2-v1" / "7" / f"0_{name}.npy"
                                           for name in ("mix", "S1", "T1")})
        self.assertEqual(data.embed.call_count, 3)

    def test_tail_and_tie(self):
        wav, mix, _, mask, _, ids = self.fetch(10*SR, 30000, "T1")
        self.assertEqual(int(mix[0, 0, 0]), 250)
        self.assertEqual(int(mask.sum()), 125)
        self.assertEqual(int(wav[0, 20000:].count_nonzero()), 0)
        self.assertEqual(ids[0, :3].tolist(), [events.PART_TOKEN["T1"], events.PITCH + 60, events.TIE])
        self.fetch(10*SR, 30000, "T1")
        self.assertEqual(data.embed.call_count, 2)

    def test_second_parent_uses_existing_cache(self):
        self.item = item(duration=40)
        self.item["notes"].append(("T1", 59, 36., 39.))
        self.audio = np.ones(self.item["samples"], dtype=np.float32)
        root = self.root / "features" / "7"
        values = np.broadcast_to(np.arange(750, dtype=np.float16)[:, None], (750, 1024))
        self.files[root / "720000.npz"] = nullcontext(dict(hidden=values))
        self.files[root / "720000_T1.npy"] = values + 1
        _, mix, stem, *_ = self.fetch(35*SR, 5*SR, "T1")
        self.assertEqual((int(mix[0, 0, 0]), int(stem[0, 0, 0])), (125, 126))
        self.db.read_member.assert_called_once_with(self.item["master"])
        data.embed.assert_not_called()
        data._save.assert_not_called()

    def test_reject_before_read(self):
        for corrupt in ("held_out", "masked", "cross_song", "wrong_part", "not_in_train"):
            self.item = item()
            if corrupt == "held_out":
                self.item["qc"]["split"] = "val"
            elif corrupt == "masked":
                self.item["valid"][0] = False
            elif corrupt == "cross_song":
                self.item["stems"]["T1"] = item("8")["stems"]["T1"]
            elif corrupt == "wrong_part":
                self.item["stems"]["T1"] = self.item["stems"]["S1"]
            else:
                self.db.rows.return_value = []
            with self.subTest(corrupt=corrupt), self.assertRaises(ValueError):
                self.fetch(5*SR, 5*SR, "T1")
        self.db.read_member.assert_not_called()
        data._save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
