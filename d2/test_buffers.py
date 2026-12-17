"""Regression tests for the exact per-checkpoint spectral frontend."""
import unittest
import torch
from d2.backbone import PrefixLM
from d2.mel import _constants, mel


class Buffers(unittest.TestCase):
    def test_instance_isolation_and_usage(self):
        net=PrefixLM((32,4,2)).eval()
        wav=torch.randn(1,80000)
        valid=torch.arange(501)[None]<500
        window,bank=_constants(wav.device)
        before=net.audio(wav,valid)
        net.mel_window.mul_(.5)
        net.mel_bank.mul_(.25)
        after=net.audio(wav,valid)
        ref=net.mel_proj(mel(wav,constants=(window*.5,bank*.25)))
        torch.testing.assert_close(after[:,:500],ref[:,:500])
        self.assertEqual(after[:,500].abs().sum().item(),0.)
        self.assertGreater((before-after).norm().item(),0.)
        self.assertFalse(net.mel_window.requires_grad or net.mel_bank.requires_grad)

    def test_invalid_shape(self):
        window,bank=_constants(torch.device('cpu'))
        with self.assertRaisesRegex(ValueError,'analysis window'):
            mel(torch.zeros(1,80000),constants=(window,bank[:,:-1]))

