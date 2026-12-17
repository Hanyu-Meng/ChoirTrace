"""Closed-form checks for the 16 kHz frontend using synthesized signals."""
import math
import unittest

import torch

from d2.mel import mel


def _triangle_sum(magnitude):
    # Independently evaluate the triangular filters in float64. HTK spacing
    # makes frequencies geometric after shifting their origin by 700 Hz.
    k = torch.arange(514, dtype=torch.float64)
    edges = 700 * ((8700 / 700) ** (k / 513) - 1)
    freq = torch.arange(1025, dtype=torch.float64) * (16000 / 2048)
    result = []
    for left, peak, right in zip(edges, edges[1:], edges[2:]):
        weight = torch.where(freq <= peak, (freq - left) / (peak - left),
                             (right - freq) / (right - peak))
        result.append((magnitude * weight.clamp_min(0)).sum())
    return torch.stack(result).float()


class TestMel(unittest.TestCase):
    def test_silence(self):
        wav = torch.zeros(2, 80000, dtype=torch.float16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = mel(wav)
        self.assertEqual(out.shape, (2, 501, 512))
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(out, torch.full_like(out, math.log(1e-6)))

    def test_impulse_amplitude_hop_and_window(self):
        wav = torch.zeros(2, 80000)
        wav[:, 40000] = torch.tensor([1., .25])
        out = mel(wav).exp() - 1e-6
        response = _triangle_sum(torch.ones(1025, dtype=torch.float64))
        self.assertEqual(int((out[0, 250] < 1e-8).sum()), 2)
        for delay in (-7, -6, -1, 0, 3, 6, 7):
            hann = math.cos(math.pi * delay * 160 / 2048) ** 2 if abs(delay) <= 6 else 0.
            expected = torch.stack([response, response / 4]) * hann
            torch.testing.assert_close(out[:, 250 + delay], expected, rtol=0, atol=3e-4)

    def test_reflection_and_last_frame(self):
        # The centered first frame sees mirrored impulses one sample to
        # either side. Their Fourier sum has a cosine magnitude envelope.
        wav = torch.zeros(1, 80000)
        wav[0, 1] = wav[0, -1] = 1
        out = mel(wav)[0].exp() - 1e-6
        k = torch.arange(1025, dtype=torch.float64)
        envelope = (2 * torch.cos(k * (2 * math.pi / 2048))).abs()
        expected = _triangle_sum(envelope * math.cos(math.pi / 2048) ** 2)
        torch.testing.assert_close(out[0], expected, rtol=0, atol=6e-4)
        self.assertGreater(float(out[-1].sum()), 1.)

    def test_bad_input(self):
        for shape in [(80000,), (1, 1, 80000), (1, 79999), (0, 80000)]:
            with self.assertRaises(ValueError):
                mel(torch.zeros(shape))
        with self.assertRaises(TypeError):
            mel(torch.zeros(1, 80000, dtype=torch.int16))


if __name__ == "__main__":
    unittest.main()
