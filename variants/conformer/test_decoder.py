"""Architecture, paired initialization and independent synthetic regression tests."""
import io
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

import torch
import train
import crops
import protocol
from test_dataset import archive
from test_pipeline import FakeEncoder


class DecoderTests(unittest.TestCase):
    def build(self, mode, decoder):
        torch.manual_seed(6416)
        return train.make_net(mode, decoder)

    def test_matched_initialization(self):
        tcn = self.build('base', 'tcn')
        net = self.build('base', 'conformer')
        aux = self.build('aligned', 'conformer')
        for name, p in net.named_parameters():
            self.assertTrue(torch.equal(p, aux.get_parameter(name)), name)
            if not name.startswith('temporal.'):
                self.assertTrue(torch.equal(p, tcn.get_parameter(name)), name)
        count = lambda model: sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertLess(abs(count(net) / count(tcn) - 1), .06)
        self.assertIn('variants/conformer/blocks.py', train.sources())
        self.assertIn('variants/conformer/decoder.py', train.sources())
        with self.assertRaises(ValueError): train.make_net('base','unknown')

    def test_padding_and_jepa_isolation(self):
        net = self.build('aligned','conformer').eval()
        h = torch.randn(1, 64, 1024)
        x = torch.randn(1, 256, 288)
        valid = torch.arange(256)[None, :] < 232
        mask = torch.zeros_like(valid)
        mask[:, 91:121] = True
        args = dict(valid=valid, stem=torch.randn_like(h), stem_voice=torch.tensor([3]), jepa_mask=mask)
        with torch.no_grad():
            y = net(h, x, **args)
            masked = x.clone()
            masked[:, 73:139] = 1000.
            hidden = net(h * -3, masked, **args)
            self.assertTrue(torch.equal(y['jepa'], hidden['jepa']))
            padded = x.clone()
            padded[:, 232:] = -1000.
            ypad = net(h, padded, **args)
            for k in ('onset','frame','offset','presence','jepa'):
                torch.testing.assert_close(ypad[k], y[k])
            for k in ('onset','frame','offset'):
                self.assertEqual(y[k].shape, (1,256,12,88))
                self.assertTrue(torch.isfinite(y[k]).all())
                self.assertTrue((y[k][:,232:] < -100).all())

    def test_real_optimizer_synthetic_data(self):
        db = archive()
        self.addCleanup(db.close)
        with tempfile.TemporaryDirectory() as d, patch('dataset.assess', return_value=dict(ok=True,shift_sec=0.)), patch('crops.cache_root',return_value=Path(d)):
            root, items, jobs = crops.get_index(db, {}, limit=1)
            for mode in ('base','aligned'):
                out = root / mode
                out.mkdir()
                cfg=dict(seed=6416,mode=mode,decoder='conformer',lr=.0005,steps=1,accum=1,weight=.05)
                with redirect_stdout(io.StringIO()):
                    train.optimize(cfg,db,root,items,jobs,out,torch.device('cpu'),FakeEncoder())
                state=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
                status=protocol.read(out/'status.json')
                self.assertEqual(status['state'],'done')
                self.assertEqual(status['jepa'] > 0, mode=='aligned')
                self.assertGreater(status['norm'],0.)
                restored=self.build(mode,'conformer')
                old=restored.temporal[0].blocks[0].qkv.weight.detach().clone()
                restored.load_state_dict(state['model'],strict=True)
                updated=restored.temporal[0].blocks[0].qkv.weight
                self.assertFalse(torch.equal(updated,old))
                self.assertTrue(torch.isfinite(updated).all())
                with self.assertRaises(RuntimeError):
                    self.build(mode,'tcn').load_state_dict(state['model'],strict=True)


if __name__=='__main__':
    unittest.main()
