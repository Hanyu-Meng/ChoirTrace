"""Synthetic checks for S40. No cached features, scores or checkpoints."""

import math
import unittest

import torch
from torch import nn

from v4_objectives import ALIGNED, TASKS, joint_loss


class ObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(6416)

    def test_reduction_and_zero_weight(self):
        pred = {"meter": torch.zeros(1, 6), "beat": torch.zeros(1, 7),
                "downbeat": torch.zeros(1, 7), "residual": torch.tensor([[0.2]])}
        y = {"meter": torch.tensor([0]), "beat": torch.ones(1, 7),
             "downbeat": torch.zeros(1, 7), "residual": torch.zeros(1, 1)}
        valid = {k: torch.ones_like(v, dtype=torch.bool) for k, v in y.items()}
        aligned = {k: valid[k] for k in y if k in ALIGNED}
        out = joint_loss(pred, y, valid, aligned, weights={"meter": 2, "downbeat": 0})
        self.assertAlmostEqual(out.total.item(),
                               (2 * math.log(6) + math.log(2) + 0.05 * (0.2 - 0.025)) / 4,
                               places=6)
        self.assertNotIn("downbeat", out.losses)
        self.assertEqual(out.counts["beat"], 7)
        self.assertEqual(out.counts["score"], 0)

    def test_mask_before_loss_and_gradient(self):
        pred = {"score": torch.randn(1, 4, 8), "beat": torch.randn(1, 4),
                "residual": torch.randn(1, 4)}
        y = {"score": torch.tensor([[4, -100, 888, 999]])}
        for name, p in pred.items():
            p[:, 1:] = float("nan")
            p.requires_grad_()
            if name != "score":
                y[name] = torch.tensor([[1., float("nan"), float("nan"), float("nan")]])
        valid = {k: torch.tensor([[True, False, True, False]]) for k in y}
        aligned = {k: torch.tensor([[True, True, False, False]]) for k in y}
        out = joint_loss(pred, y, valid, aligned)
        self.assertTrue(torch.isfinite(out.total))
        out.total.backward()
        for k, p in pred.items():
            self.assertEqual(out.counts[k], 1)
            self.assertGreater(p.grad[:, 0].norm().item(), 0)
            self.assertEqual(p.grad[:, 1:].count_nonzero().item(), 0)

    def test_absent_timing_evidence(self):
        pred = {"score": torch.randn(1, 5, 9, requires_grad=True),
                "midi": torch.randn(1, 2, 8, requires_grad=True)}
        y = {"score": torch.zeros(1, 5, dtype=torch.long)}
        valid = {"score": torch.ones(1, 5, dtype=torch.bool)}
        aligned = {"score": torch.zeros_like(valid["score"])}
        empty = joint_loss(pred, y, valid, aligned)
        self.assertIsNone(empty.total)
        self.assertFalse(empty.losses)
        y["midi"] = torch.tensor([[5, 1]])
        valid["midi"] = torch.ones(1, 2, dtype=torch.bool)
        out = joint_loss(pred, y, valid, aligned)
        self.assertEqual(set(out.losses), {"midi"})
        torch.testing.assert_close(out.total, out.losses["midi"])
        out.total.backward()
        self.assertIsNone(pred["score"].grad)
        self.assertGreater(pred["midi"].grad.norm().item(), 0)

    def test_reject_ambiguous_supervision(self):
        p = {"beat": torch.zeros(2, 4)}
        y = {"beat": torch.ones(2, 4)}
        m = {"beat": torch.ones(2, 4, dtype=torch.bool)}
        for a in (None, {"beat": torch.ones(2, 1, dtype=torch.bool)}, y):
            with self.assertRaises(ValueError):
                joint_loss(p, y, m, a)
        with self.assertRaises(ValueError):
            joint_loss(p, y, m, m, weights={"beat": -0.1})
        for value in (1.1, float("nan")):
            with self.assertRaises(ValueError):
                joint_loss(p, {"beat": torch.full((2, 4), value)}, m, m)
        with self.assertRaises(ValueError):
            joint_loss({"meter": torch.zeros(1, 6)}, {"meter": torch.tensor([6])},
                       {"meter": torch.tensor([True])})

    def test_all_heads_two_steps(self):
        dims = {"midi": 9, "meter": 6, "beat": 1, "downbeat": 1, "score": 12, "residual": 1}
        encoder = nn.Linear(5, 8)
        heads = nn.ModuleDict({k: nn.Linear(8, d) for k, d in dims.items()})
        model = nn.ModuleList([encoder, heads])
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        x = torch.randn(2, 8, 5)
        y = {"midi": torch.randint(9, (2, 6)), "meter": torch.tensor([1, 5]),
             "beat": torch.rand(2, 8), "downbeat": torch.rand(2, 8),
             "score": torch.randint(12, (2, 7)), "residual": torch.randn(2, 4) * 0.05}
        valid = {k: torch.ones_like(v, dtype=torch.bool) for k, v in y.items()}
        aligned = {k: valid[k].clone() for k in ALIGNED}
        for mask in aligned.values():
            mask[0] = False
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            before = encoder.weight.detach().clone()
            h = encoder(x)
            pred = {}
            for k in TASKS:
                features = h.mean(1) if k == "meter" else h[:, :y[k].size(1)]
                pred[k] = heads[k](features).squeeze(-1)
            out = joint_loss(pred, y, valid, aligned)
            self.assertEqual(set(out.losses), set(TASKS))
            self.assertTrue(torch.isfinite(out.total))
            out.total.backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(param.grad.norm().item(), 0, name)
            opt.step()
            self.assertFalse(torch.equal(before, encoder.weight))


if __name__ == "__main__":
    unittest.main()
