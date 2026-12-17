"""CPU checks for D2. Run python -B -m unittest d2.test_bridge."""

import unittest

import torch
from torch.nn import functional as F

from .bridge import MertAdapter, StemPredictor, mask_wave


class BridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)

    def test_residual_identity_interpolation_and_gradient(self):
        model = MertAdapter(dim=12, mert_dim=32)
        mel = torch.randn(2, 501, 12, requires_grad=True)
        mert = torch.randn(2, 125, 32)
        y = model(mel, mert)
        self.assertTrue(torch.equal(mel, y))
        y.square().mean().backward()
        self.assertGreater(model.proj.weight.grad.abs().sum(), 0)
        self.assertGreater(mel.grad.abs().sum(), 0)
        with torch.no_grad():
            model.proj.weight.normal_()
            residual = model.proj(model.norm(mert))
            upsampled = F.interpolate(residual.transpose(1, 2), size=501,
                                      mode="linear", align_corners=False)
            torch.testing.assert_close(model(mel, mert), mel + upsampled.transpose(1, 2))

    def test_mask_grid_seed_and_guard(self):
        wav = torch.ones(2, 80000)
        valid = torch.ones(2, 501, dtype=torch.bool)
        state = torch.random.get_rng_state()
        masked, visible, targets = mask_wave(wav, valid)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        short = mask_wave(wav, valid[:, :500])
        for arr, reference in zip(short, (masked, visible, targets)):
            self.assertTrue(torch.equal(arr, reference[:, :arr.size(1)]))
        self.assertFalse(torch.equal(mask_wave(wav, valid, seed=18)[2], targets))
        self.assertTrue(torch.equal(targets.sum(1), torch.tensor([90, 90])))
        self.assertTrue(torch.equal((~visible).sum(1), torch.tensor([198, 198])))
        for i in range(2):
            starts = torch.where(targets[i] & ~targets[i].roll(1))[0]
            self.assertEqual(starts.numel(), 3)
            for j in starts.tolist():
                self.assertTrue(targets[i, j:j + 30].all())
                self.assertFalse(visible[i, j - 18:j + 48].any())
        self.assertTrue(torch.equal(masked.bool(), visible[:, :500].repeat_interleave(160, 1)))

    def test_centered_stft_cannot_see_target_waveform(self):
        wav = torch.randn(1, 80000)
        valid = torch.ones(1, 501, dtype=torch.bool)
        masked, visible, targets = mask_wave(wav, valid)
        # Corrupt every sample touched by a centered 2048-point target frame.
        sample = torch.arange(80000)
        contaminated = torch.zeros_like(wav, dtype=torch.bool)
        for i in targets[0].nonzero().flatten().tolist():
            contaminated |= (sample >= i * 160 - 1024) & (sample < i * 160 + 1024)
        altered = wav.masked_fill(contaminated, 1e4)
        self.assertTrue(torch.equal(masked, mask_wave(altered, valid)[0]))
        window = torch.hann_window(2048)
        def spec(x):
            return torch.stft(x, 2048, hop_length=160, window=window,
                              center=True, return_complex=True).transpose(1, 2)
        a, b = spec(wav), spec(altered)
        self.assertTrue(torch.equal(a[visible], b[visible]))
        self.assertFalse(torch.equal(a[targets], b[targets]))

    def test_short_padded_and_empty_audio(self):
        valid = torch.arange(500)[None, :] < torch.tensor([[109], [42], [0]])
        wav = torch.ones(3, 80000).masked_fill(~valid.repeat_interleave(160, 1), float("nan"))
        masked, visible, targets = mask_wave(wav, valid)
        self.assertTrue(torch.isfinite(masked).all())
        self.assertFalse(masked[~valid.repeat_interleave(160, 1)].any())
        self.assertFalse(((visible | targets) & ~valid).any())
        self.assertEqual(targets.sum(1).tolist(), [30, 0, 0])
        self.assertTrue(torch.equal(visible[1:], valid[1:]))

    def test_student_gradients_teacher_stop_and_no_hidden_leak(self):
        net = StemPredictor(dim=12, mert_dim=32)
        hidden = torch.randn(3, 31, 12, requires_grad=True)
        teacher = torch.randn(3, 8, 32, requires_grad=True)
        visible = torch.ones(3, 31, dtype=torch.bool)
        visible[:, 9:22] = False
        targets = torch.zeros_like(visible)
        targets[:, 12:18] = True
        targets[1, 15:] = False
        voices = torch.tensor([3, 12, -1])
        loss = net(hidden, visible, targets, voices, teacher)
        self.assertEqual(loss.shape, ())
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(0 < loss.item() < 2)
        corrupted = hidden.detach().masked_fill(~visible[..., None], float("nan"))
        corrupted[2] = 1e6
        torch.testing.assert_close(net(corrupted, visible, targets, voices, teacher), loss)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertFalse(hidden.grad[~visible].any())
        self.assertFalse(hidden.grad[2].any())
        self.assertGreater(hidden.grad[:2].abs().sum(), 0)
        self.assertGreater(net.voice.weight.grad[12].abs().sum(), 0)
        for param in net.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_voice_time_and_query_independence(self):
        net = StemPredictor(dim=32, mert_dim=12)
        hidden = torch.randn(1, 25, 32)
        teacher = torch.randn(1, 1, 12)
        visible = torch.ones(1, 25, dtype=torch.bool)
        visible[:, 5:17] = False
        def evaluate(voice, times):
            targets = torch.zeros_like(visible)
            targets[:, times] = True
            return net(hidden, visible, targets, torch.tensor([voice]), teacher)
        a, b = evaluate(1, [6]), evaluate(1, [15])
        self.assertFalse(torch.allclose(a, b))
        self.assertFalse(torch.allclose(a, evaluate(2, [6])))
        torch.testing.assert_close(evaluate(1, [6, 15]), (a + b) / 2)

    def test_no_targets_no_context_or_missing_stem(self):
        net = StemPredictor(dim=12, mert_dim=32)
        hidden = torch.randn(3, 9, 12, requires_grad=True)
        visible = torch.ones(3, 9, dtype=torch.bool)
        visible[0] = False
        targets = torch.zeros_like(visible)
        targets[[0, 1], 4] = True
        stems = torch.full((3, 4, 32), float("nan"))
        loss = net(hidden, visible, targets, torch.tensor([0, -1, 1]), stems)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertFalse(hidden.grad.any())
        for param in net.parameters():
            self.assertFalse(param.grad.any())


if __name__ == "__main__":
    unittest.main()
