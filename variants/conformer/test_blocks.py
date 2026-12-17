"""Run from the project root with python -B -m unittest variants.conformer.test_blocks."""

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .blocks import ConformerBlock


class ConformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)

    def test_default_cost_and_long_clip(self):
        layer = ConformerBlock().eval()
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 560640)
        x = torch.randn(1, 3000, 192)
        valid = torch.ones(x.shape[:2], dtype=torch.bool)
        with torch.no_grad(), patch.object(F, "scaled_dot_product_attention",
                                           wraps=F.scaled_dot_product_attention) as attention:
            y = layer(x, valid)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())
        q, k, v = attention.call_args.args[:3]
        for tensor in (q, k, v):
            self.assertEqual(tensor.shape, (24, 4, 128, 48))
        self.assertEqual(attention.call_args.kwargs["attn_mask"].shape, (24, 1, 1, 128))

    def test_invalid_windows_and_backward(self):
        layer = ConformerBlock(dim=12, heads=4, window=8, shift=4, kernel=5)
        valid = torch.zeros(3, 29, dtype=torch.bool)
        valid[0, :11] = True
        valid[1, [0, 2, 26, 28]] = True
        x = torch.randn(3, 29, 12).masked_fill(~valid[..., None], float("nan"))
        x.requires_grad_()
        y = layer(x, valid)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(y[~valid].count_nonzero(), 0)
        (y * torch.randn_like(y)).sum().backward()
        self.assertEqual(x.grad[~valid].count_nonzero(), 0)
        self.assertGreater(x.grad[valid].abs().sum(), 0)
        for param in layer.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    @torch.no_grad()
    def test_padding_has_no_effect(self):
        layer = ConformerBlock(dim=16, window=8, shift=4, kernel=7).eval()
        x = torch.randn(2, 29, 16)
        valid = torch.arange(29)[None, :] < torch.tensor([[1], [13]])
        y = layer(x.masked_fill(~valid[..., None], 1e6), valid)
        for i, n in enumerate((1, 13)):
            cropped = layer(x[i:i + 1, :n], valid[i:i + 1, :n])
            torch.testing.assert_close(y[i, :n], cropped[0], atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_shift_exchanges_context_both_ways_without_wrap(self):
        # Kernel one isolates the attention graph from cross-window convolution.
        normal = ConformerBlock(dim=16, kernel=1, window=8).eval()
        shifted = ConformerBlock(dim=16, kernel=1, window=8, shift=4).eval()
        shifted.load_state_dict(normal.state_dict())
        x = torch.randn(1, 16, 16)
        valid = torch.ones(1, 16, dtype=torch.bool)
        for src, dst in ((7, 8), (8, 7)):
            changed = x.clone()
            changed[:, src] *= -1
            torch.testing.assert_close(normal(x, valid)[:, dst], normal(changed, valid)[:, dst])
            self.assertFalse(torch.allclose(shifted(x, valid)[:, dst], shifted(changed, valid)[:, dst]))
        changed = x.clone()
        changed[:, -1] *= -1
        torch.testing.assert_close(shifted(x, valid)[:, :4], shifted(changed, valid)[:, :4])

    @torch.no_grad()
    def test_rotary_positions_are_relative(self):
        layer = ConformerBlock(dim=12, heads=4, window=8)
        q = layer._rotate(torch.randn(1, 4, 1, 3).expand(-1, -1, 8, -1))
        k = layer._rotate(torch.randn(1, 4, 1, 3).expand(-1, -1, 8, -1))
        dots = q @ k.transpose(-1, -2)
        torch.testing.assert_close(dots[..., 0, 2], dots[..., 4, 6])
        self.assertFalse(torch.allclose(dots[..., 0, 2], dots[..., 0, 3]))

    def test_invalid_parameters(self):
        for kw in (dict(kernel=2), dict(dim=17), dict(heads=0), dict(window=0),
                   dict(shift=128), dict(shift=-1), dict(ff_mult=0)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                ConformerBlock(**kw)


if __name__ == "__main__":
    unittest.main()
