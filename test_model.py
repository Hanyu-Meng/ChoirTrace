"""CPU-only shape and loss checks. Run python -B -m unittest test_model."""
import unittest
import torch
from torch.nn import functional as F

from model import ChoirNet, EVENTS, note_loss


class ChoirNetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(25)
        self.h = torch.randn(2, 17, 13)
        self.s = torch.randn(2, 128, 24)
        self.valid = torch.ones(2, 128, dtype=torch.bool)
        self.valid[1, -23:] = False
        self.stem = torch.randn(2, 38, 13)
        self.part = torch.tensor([1, 3])
        self.mask = torch.zeros_like(self.valid)
        self.mask[:, 41:76] = True
        self.labels = {k: torch.zeros(2, 128, 4, 12) for k in EVENTS}
        for k, interval in zip(EVENTS, [slice(40, 41), slice(40, 81), slice(80, 81)]):
            self.labels[k][:, interval, [1, 3], 6] = 1

    def make(self, jepa=True):
        return ChoirNet(13, 24, 4, 12, dim=32, jepa=jepa, dropout=0.0)

    def test_independent_notes_and_padding(self):
        net = self.make(False)
        out = net(self.h, self.s, self.valid)
        self.assertEqual(out["presence"].shape, (2, 4))
        for event in EVENTS:
            self.assertEqual(out[event].shape, (2, 128, 4, 12))
            self.assertEqual(out[event][~self.valid].sigmoid().count_nonzero(), 0)
        self.assertEqual(out["jepa"].item(), 0.0)
        self.assertFalse(hasattr(net, "teacher"))
        out["onset"].retain_grad()
        loss, stats = note_loss(out, self.labels, self.valid)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(not x.requires_grad for x in stats.values()))
        loss.backward()
        g = out["onset"].grad
        self.assertTrue((g[:, 40, [1, 3], 6] < 0).all())  # Both sing the same note.
        self.assertTrue((g[:, 40, 2, 6] > 0).all())       # Absent, but annotated.
        self.assertEqual(g[~self.valid].count_nonzero().item(), 0)
        self.assertGreater(net.acoustic[1].weight.grad.abs().sum().item(), 0)
        net.update_ema()  # no-op in baseline

    def test_unknown_voices(self):
        out = self.make()(self.h, self.s, self.valid)
        self.labels["voice_valid"] = torch.tensor([[1, 0, 1, 1]] * 2)
        loss1, _ = note_loss(out, self.labels, self.valid)
        for k in EVENTS:
            self.labels[k][:, :, 1] = 1
            self.labels[k][~self.valid] = 1
        loss2, _ = note_loss(out, self.labels, self.valid)
        torch.testing.assert_close(loss1, loss2)

    def test_no_lookthrough_in_masked_loss(self):
        net = self.make().eval()
        altered = self.s.clone()
        blocked = F.max_pool1d(self.mask[:, None].float(), 37, 1, 18).squeeze(1).bool()
        altered[blocked | ~self.valid] += 100
        out = net(self.h, self.s, self.valid, self.stem, self.part, self.mask)
        alt = net(self.h * -1, altered, self.valid, self.stem, self.part, self.mask)
        torch.testing.assert_close(out["jepa"], alt["jepa"], rtol=0, atol=0)
        x = self.s.clone().requires_grad_()
        y = self.stem.clone().requires_grad_()
        h = self.h.clone().requires_grad_()
        loss = net(h, x, self.valid, y, self.part, self.mask)["jepa"]
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertEqual(x.grad[blocked | ~self.valid].count_nonzero().item(), 0)
        self.assertGreater(x.grad.abs().sum().item(), 0)
        self.assertIsNone(y.grad)
        self.assertIsNone(h.grad)
        self.assertTrue(all(p.grad is None for p in net.teacher.parameters()))
        self.assertGreater(net.voice.weight.grad.abs().sum().item(), 0)
        self.assertGreater(net.predictor[0].weight.grad.abs().sum().item(), 0)

    def test_ema_and_end_to_end(self):
        net = self.make().train()
        opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=1e-3)
        out = net(self.h, self.s, self.valid, self.stem, self.part)
        loss, _ = note_loss(out, self.labels, self.valid, jepa_weight=0.1)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all()
                            for p in net.parameters() if p.grad is not None))
        initial = net.teacher[1].weight.clone()
        opt.step()
        torch.testing.assert_close(net.teacher[1].weight, initial)
        net.update_ema(0.5)
        online = net.acoustic[1].weight.detach()
        torch.testing.assert_close(net.teacher[1].weight, (initial + online) / 2)
        self.assertFalse(torch.equal(initial, net.teacher[1].weight))
        net.eval()
        shared = net(self.h, self.s, self.valid, self.stem, self.part)
        infer = net(self.h, self.s, self.valid)
        for k in (*EVENTS, "presence"):
            torch.testing.assert_close(shared[k], infer[k])
        self.assertEqual(infer["jepa"].item(), 0.0)

    def test_missing_teacher_examples_and_empty_frames(self):
        net = self.make()
        negative = torch.full_like(self.part, -1)
        out = net(self.h, self.s, self.valid, self.stem, negative, self.mask)
        self.assertEqual(out["jepa"].item(), 0.0)
        none = torch.zeros_like(self.valid)
        out = net(self.h, self.s, none, self.stem, self.part)
        loss, _ = note_loss(out, self.labels, none, jepa_weight=0.1)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()
                            if p.grad is not None))

    def test_divisi_and_low_rate_features(self):
        net = ChoirNet(20, 288, 13, 88, dim=96, jepa=True)
        out = net(torch.randn(1, 3, 20), torch.randn(1, 101, 288))
        self.assertEqual(out["presence"].shape, (1, 13))
        self.assertEqual(out["offset"].shape, (1, 101, 13, 88))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
