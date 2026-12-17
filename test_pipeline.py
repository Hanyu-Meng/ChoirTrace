"""CPU-only end-to-end checks using synthetic tracks and fake encoder states."""
import csv, io, json, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from test_dataset import archive
from frontend import SR, PART, LABELS, checksum, write_json
import protocol
import crops
import train
import evaluate

class FakeEncoder:
    def __call__(self,x,output_hidden_states=True):
        z=torch.sin(torch.arange(1024)/32.)[None,None,:].expand(x.shape[0],x.shape[1]//960,-1)
        return SimpleNamespace(hidden_states=[z]*24)

class Pipeline(unittest.TestCase):
    def test_boundaries(self):
        mask=np.ones(len(PART),dtype=bool)
        mask[PART['B1']]=False
        out,v=crops.render([('S1',60,.7,1.2),('S1',61,1.5,2.5),('B1',48,1.1,1.4)],SR,SR,mask,frames=150)
        self.assertEqual(int(v.sum()),100)
        self.assertEqual(int(out['onset'][0,:,0,39].sum()),0)
        self.assertEqual(int(out['offset'][0,:,0,40].sum()),0)
        self.assertEqual(int(out['frame'].sum()),70)
        self.assertEqual(int(out['onset'].sum()),5)
        self.assertEqual(int(out['offset'].sum()),5)

    def test_split_guard(self):
        rows=[dict(song_id=str(i),group_id=str(i),split=['train','val','test'][i%3]) for i in range(1000)]
        protocol.audit(rows)
        rows[2]['group_id']=rows[0]['group_id']
        with self.assertRaises(ValueError): protocol.audit(rows)
        with self.assertRaises(ValueError): protocol.safe_name('../file')
        with self.assertRaises(ValueError): protocol.audit([])

    def test_group_metadata(self):
        with protocol.EXTERNAL.open() as fh:
            rows=[r for r in csv.DictReader(fh) if r['split']=='valid']
        self.assertEqual(len({(r['composer'],r['title']) for r in rows}),24)
        self.assertEqual(checksum(protocol.EXTERNAL),protocol.EXTERNAL_HASH)

    def test_selection_and_lock(self):
        with tempfile.TemporaryDirectory() as d, patch.object(evaluate,'LOCK',Path(d)/'decision.json'):
            root=Path(d)
            with self.assertRaises(ValueError): evaluate.selected(root,'a')
            for key,value in [('default',.25),('strict',.2)]:
                folder=root/('val_'+key);folder.mkdir()
                write_json(folder/'result.json',dict(thresholds=evaluate.PRESETS[key],checkpoint='a',fold='val',
                                                      scores={'macro_f1':value}))
            self.assertEqual(evaluate.selected(root,'a'),'default')
            with self.assertRaises(FileNotFoundError): evaluate.check_decision(root,'run','a',{},'default')
            folder=root/'you_default';folder.mkdir()
            write_json(folder/'result.json',dict(checkpoint='a',scores={'recordings':40}))
            with patch.object(evaluate,'protocol',return_value={}), patch.object(evaluate,'run_state',return_value=(root,'a')),redirect_stdout(io.StringIO()):
                evaluate.freeze(['run'])
                with self.assertRaises(ValueError): evaluate.freeze(['run'])
            evaluate.check_decision(root,'run','a',{},'default')
            with self.assertRaises(ValueError): evaluate.check_decision(root,'run','b',{},'default')

    def test_optimizer_with_fake_states(self):
        db=archive();self.addCleanup(db.close)
        old=torch.get_num_threads();self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d,patch('dataset.assess',return_value=dict(ok=True,shift_sec=0.)),patch('crops.cache_root',return_value=Path(d)):
            root,items,jobs=crops.get_index(db,{},limit=1)
            self.assertEqual(len(jobs),1)
            self.assertEqual(jobs[0][0],'1')
            for mode in ['base','aligned','mixture','shifted']:
                cfg=dict(seed=2,mode=mode,lr=.001,steps=1,accum=1,weight=.05)
                out=root/mode;out.mkdir()
                with redirect_stdout(io.StringIO()):
                    train.optimize(cfg,db,root,items,jobs,out,torch.device('cpu'),FakeEncoder())
                state=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
                self.assertEqual(state['step'],1)
                report=protocol.read(out/'status.json')
                self.assertEqual(report['state'],'done')
                self.assertEqual(report['jepa']>0,mode!='base')
                self.assertGreater(report['norm'],0)
                self.assertEqual(report['checkpoint'],checksum(out/'latest.pt'))
                train.make_net(mode).load_state_dict(state['model'])

if __name__=='__main__': unittest.main()
