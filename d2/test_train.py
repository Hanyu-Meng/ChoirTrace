"""Offline checks of supervision gates, optimizer and checkpoint integrity."""
import contextlib, io, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import torch
from . import train as tr
from .test_model import dummy, make


def args(arm='D2',*extra):
    return tr.parser().parse_args(['--arm',arm,'--run','unit','--steps','2','--accum','1',*extra])


class Tests(unittest.TestCase):
    def test_no_access_before_receipt(self):
        with patch.object(tr,'protocol',side_effect=ValueError('sealed')), patch.object(tr,'gpu') as gpu, \
             patch.object(tr,'check_weights') as weights,patch.object(tr,'ChoirArchive') as db:
            with self.assertRaisesRegex(ValueError,'sealed'): tr.train(args())
            gpu.assert_not_called()
            weights.assert_not_called()
            db.assert_not_called()

    def test_no_fallback(self):
        with patch.object(tr,'WEIGHTS',Path(__file__)):
            with self.assertRaises(ValueError): tr.check_weights()

    def test_config(self):
        with self.assertRaises(ValueError): tr.settings(args('C1','--control','mixture'))
        with self.assertRaises(ValueError): tr.settings(args('D2','--steps','1000','--limit','2'))
        cfg=tr.settings(args())
        self.assertTrue(cfg['smoke'])
        self.assertIn('d2/backbone.py',cfg['code'])
        self.assertEqual(cfg['mode'],'aligned')
        self.assertEqual(tr.settings(args('D1'))['mode'],'base')
        self.assertEqual(tr.settings(args('C2','--control','anonymous'))['mode'],'anonymous')
        self.assertFalse(tr.settings(args('D2','--steps','2000'))['smoke'])

    def test_untrusted_delta(self):
        net=make('D2')
        state=tr.delta(net)
        self.assertNotIn('lm.emb.weight',state)
        state['lm.part_outputs'].fill_(float('nan'))
        with self.assertRaisesRegex(ValueError,'bad delta'): tr.apply_delta(net,state)
        state.pop('lm.part_outputs')
        with self.assertRaisesRegex(ValueError,'keys differ'): tr.apply_delta(net,state)

    def test_roundtrip(self):
        # A temporary, tiny mock checkpoint with no official weights. Never eligible for evaluation.
        with tempfile.TemporaryDirectory(dir=tr.ROOT) as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder=Path(tmp)
            cfg=tr.settings(args())
            batch=dummy()
            net=make('D2')
            jobs=iter([(('0',0,120000,'A1'),batch)]*2)
            status=tr.optimize(net,cfg,folder,jobs,torch.device('cpu'))
            self.assertEqual(status['step'],2)
            self.assertTrue(status['jepa']>0)
            self.assertEqual(tr.checksum(folder/'latest.pt'),status['checkpoint'])
            state=torch.load(folder/'latest.pt',weights_only=True,map_location='cpu')
            clone=make('D2')
            tr.apply_delta(clone,state['delta'])
            self.assertTrue(clone.adapter.proj.weight.norm()>0)
            torch.testing.assert_close(net(*batch)[0],clone(*batch)[0],rtol=0,atol=0)

    def test_ineligible_restore(self):
        cfg=tr.settings(args())
        cfg.update(data={'archive':'x'})
        with patch.object(tr,'private',return_value=True),patch.object(tr,'protocol',return_value=cfg['data']), \
             patch.object(tr,'read',side_effect=[cfg,dict(state='done',step=2)]),patch.object(tr,'build') as build:
            with self.assertRaisesRegex(ValueError,'incomplete or smoke'): tr.restore('unit','cpu')
            build.assert_not_called()

