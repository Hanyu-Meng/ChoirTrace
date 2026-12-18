"""Synthetic CPU tests. Run python -B -m unittest test_s31_model from here."""

import unittest

import torch
from torch.nn import functional as F

from s31_model import METERS, MeterTCN


class MeterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(6416)
        self.model = MeterTCN()

    @torch.no_grad()
    def test_padding_and_batch_invariance(self):
        self.assertEqual(METERS, ("2/4", "3/4", "4/4", "2/2", "3/2", "4/2"))
        self.assertLess(sum(p.numel() for p in self.model.parameters()), 150_000)
        self.model.eval()
        for block in self.model.blocks:
            block.norm.bias.uniform_(-0.5, 0.5)  # simulate learned offsets
        lengths = torch.tensor([1, 19, 121])
        x = torch.randn(3, 136, 1024).half()
        expected = torch.cat([
            self.model(x[i:i + 1, :n], [n]) for i, n in enumerate(lengths.tolist())
        ])
        for fill in (1e4, float("nan")):
            padded = x.clone()
            for i, n in enumerate(lengths.tolist()):
                padded[i, n:] = fill
            actual = self.model(padded, lengths)
            self.assertEqual(tuple(actual.shape), (3, 6))
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)

    def test_two_training_steps_and_gradients(self):
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        lengths = torch.tensor([1, 4, 9, 13, 20, 26])
        padding = torch.arange(26)[None, :] >= lengths[:, None]
        x = torch.randn(6, 26, 1024)
        x[padding] = float("nan")
        x.requires_grad_()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            x.grad = None
            before = self.model.project.weight.detach().clone()
            loss = F.cross_entropy(self.model(x, lengths), torch.arange(6))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, param in self.model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(param.grad.norm().item(), 0, name)
            self.assertEqual(x.grad[padding].count_nonzero().item(), 0)
            self.assertGreater(x.grad[~padding].norm().item(), 0)
            opt.step()
            self.assertFalse(torch.equal(before, self.model.project.weight))

    def test_bad_lengths_and_input(self):
        x = torch.randn(2, 10, 1024)
        for lens in ([0, 10], [-1, 1], [1, 11], [2], [1.5, 3], [[1], [3]]):
            with self.subTest(lengths=lens), self.assertRaises(ValueError):
                self.model(x, lens)
        with self.assertRaises(ValueError):
            self.model(x[:, :, :-1], [1, 5])


if __name__ == "__main__":
    unittest.main()
