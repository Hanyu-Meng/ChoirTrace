"""Mocked decisions only. No archive, GPU or real selection file."""
import contextlib, io, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from protocol import ROOT, read
from . import final as f


class Decision(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(td.cleanup)
        self.folder=Path(td.name)
        self.info={'archive':'example'}
        self.choice=dict(preset='greedy',checkpoint='sha',val='v',external='e')
        for p in (patch.object(f,'LOCK',self.folder/'decision.json'),
                  patch.object(f,'RUNS',self.folder),
                  patch.object(f,'protocol',return_value=self.info),
                  patch.object(f,'gpu'),patch.object(f.baseline,'subset')):
            p.start()
            self.addCleanup(p.stop)
        cm=contextlib.redirect_stdout(io.StringIO())
        cm.__enter__()
        self.addCleanup(cm.__exit__,None,None,None)

    def test_blocked_before_freeze(self):
        with self.assertRaisesRegex(ValueError,'freeze required'): f.score('d2')
        f.gpu.assert_not_called()
        f.baseline.subset.assert_not_called()

    def test_global_lock(self):
        with patch.object(f,'decision',side_effect=[dict(self.choice,preset='default'),self.choice]):
            f.freeze(['ab','d2'])
        self.assertEqual(set(read(f.LOCK)['decisions']),{'ab','d2'})
        with self.assertRaisesRegex(ValueError,'closed'): f.freeze(['d2'])
        for name in ('ab','unknown'):
            with self.assertRaisesRegex(ValueError,'not a frozen'): f.score(name)
        with patch.object(f,'decision',return_value=dict(self.choice,val='changed')):
            with self.assertRaisesRegex(ValueError,'no longer'): f.score('d2')
        f.gpu.assert_not_called()
        f.baseline.subset.assert_not_called()

    def test_single_use(self):
        with patch.object(f,'decision',return_value=self.choice):
            f.freeze(['d2'])
            (self.folder/'d2'/'test_greedy').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'one test'): f.score('d2')
        f.gpu.assert_not_called()
        f.baseline.subset.assert_not_called()

    def test_missing_candidate_never_commits(self):
        with patch.object(f,'decision',side_effect=[self.choice,ValueError('missing validation')]):
            with self.assertRaises(ValueError): f.freeze(['c2','d2'])
        self.assertFalse(f.LOCK.exists())
        with self.assertRaises(ValueError): f.freeze(['c2','c2'])

    def test_matching_results(self):
        val=dict(run='d2',data=self.info,checkpoint='sha',fold='val',records=[{}],
                 excluded={},scores={'macro_f1':.45})
        ext=dict(val,fold='you',val_sha256='v')
        with patch.object(f,'private',return_value=True),patch.object(f,'read',return_value={'decoder':'muscriptor-small'}), \
             patch.object(f.validation,'_coverage'),patch.object(f.compare,'validated',
                side_effect=[(val,{},'v'),(ext,{},'e'),(val,{},'v'),(dict(ext,val_sha256='stale'),{},'e')]):
            self.assertEqual(f.decision('d2',self.info),self.choice)
            with self.assertRaisesRegex(ValueError,'unmatched'): f.decision('d2',self.info)

