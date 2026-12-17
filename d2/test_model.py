"""Small, offline regression tests. No model download or real audio."""
import unittest
import torch
from .model import ChoralTranscriber
from . import events


def dummy():
    wav=torch.randn(1,80000)*.1
    mix=torch.randn(1,125,1024)
    stem=torch.randn_like(mix)
    valid=(torch.arange(501)[None]<500)
    ids=events.encode_clip([('A1',60,0,2),('T1',60,1,3)])
    return wav,mix,stem,valid,torch.tensor([3]),torch.tensor([ids])


def make(arm):
    torch.manual_seed(6416)
    return ChoralTranscriber(arm,shape=(32,4,2),synthetic=True)


class Spec(unittest.TestCase):
    def test_pinned(self):
        with self.assertRaises(ValueError): ChoralTranscriber('D2')
        with self.assertRaises(ValueError): make('D3')
        with self.assertRaises(ValueError): make('C1').lm.load_official(__file__)

    def test_incremental(self):
        net=make('D2').eval()
        wav,mix,_,valid,_,ids=dummy()
        ids=torch.cat([torch.tensor([[events.BOS]]),ids],1)
        with torch.no_grad():
            audio=net.prefix(wav,valid,mix)
            whole,_=net.lm(audio,ids)
            front,cache=net.lm(audio,ids[:,:3],cache=True)
            out=[front]
            for tok in ids[:,3:].split(1,dim=1):
                one,cache=net.lm(None,tok,history=cache,cache=True)
                out.append(one)
            torch.testing.assert_close(whole,torch.cat(out,1),atol=3e-6,rtol=2e-5)
        pred=net.generate(wav,valid,mix,limit=6)
        self.assertEqual(pred[0],events.TIE)
        self.assertTrue(set(pred)<=set(events.ALLOWED))
        self.assertLessEqual(len(pred),6)

    def test_invalid_gold(self):
        pack=dummy()
        pack[-1][0,1]=events.VOICE_TOKEN
        with self.assertRaisesRegex(ValueError,'outside choral vocabulary'):
            make('C1')(*pack)

    def test_paired(self):
        pack=dummy()
        terms={k:make(k)(*pack)[1] for k in ['C1','C2','D1','D2']}
        for k,val in terms.items():
            self.assertEqual(float(val['event']),float(terms['C1']['event']))
            self.assertEqual(float(val['jepa'])>0,k.endswith('2'))
        self.assertEqual(float(terms['C2']['jepa']),float(terms['D2']['jepa']))

    def test_auxiliary_isolation(self):
        net=make('D2')
        wav,mix,stem,valid,voice,ids=dummy()
        net.adapter.proj.weight.data.normal_(std=.02)
        stem.requires_grad_()
        mix.requires_grad_()
        loss,first=net(wav,mix,stem,valid,voice,ids)
        _,second=net(wav,mix*0,stem,valid,voice,ids[:,:5])
        self.assertEqual(float(first['jepa']),float(second['jepa']))
        self.assertNotEqual(float(first['event']),float(second['event']))
        _,third=net(wav,mix,stem*0,valid,voice,ids)
        self.assertEqual(float(first['event']),float(third['event']))
        self.assertNotEqual(float(first['jepa']),float(third['jepa']))
        loss.backward()
        self.assertIsNone(stem.grad)
        self.assertIsNone(mix.grad)

    def test_jepa_reaches_shared_decoder(self):
        net=make('D2')
        wav,_,teacher,valid,voice,_=dummy()
        net.auxiliary(wav,valid,voice,teacher,33,'aligned').backward()
        self.assertGreater(net.lm.layers[0].up.weight.grad.norm().item(),0)
        self.assertIsNone(net.lm.part_outputs.grad)
        self.assertIsNone(net.adapter.proj.weight.grad)

    def test_update(self):
        net=make('D2')
        pack=dummy()
        before=net.lm.layers[0].qkv.weight.detach().clone()
        opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.0001)
        net(*pack)[0].backward()
        for p in (net.lm.part_inputs,net.lm.part_outputs,net.lm.layers[0].up.weight,
                  net.predictor.voice.weight,net.adapter.proj.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm().item()>0)
        opt.step()
        self.assertTrue(torch.equal(before,net.lm.layers[0].qkv.weight))
        self.assertGreater(net.adapter.proj.weight.norm().item(),0)
        with self.assertRaises(ValueError): net.generate(pack[0],pack[3],None)

