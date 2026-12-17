"""C/D ablations. The auxiliary student never sees clean contextualized audio."""
import torch
from torch import nn
from torch.nn import functional as F

from . import events
from .grammar import GreedyGrammar
from .backbone import PrefixLM, SMALL
from .bridge import MertAdapter, StemPredictor, mask_wave

ARMS=('C1','C2','D1','D2')


class ChoralTranscriber(nn.Module):
    def __init__(self,arm,weights=None,*,rank=8,shape=SMALL,synthetic=False):
        super().__init__()
        if arm not in ARMS: raise ValueError('invalid experiment')
        if weights is None and not synthetic: raise ValueError('official MuScriptor-small required')
        self.arm=arm
        allowed=torch.tensor([i for i in events.ALLOWED if i!=events.TIE])
        lookup=torch.full((events.CARD,),-1,dtype=torch.long)
        lookup[allowed]=torch.arange(len(allowed))
        self.register_buffer('allowed',allowed,persistent=False)
        self.register_buffer('lookup',lookup,persistent=False)
        self.lm=PrefixLM(shape,rank)
        if weights is not None: self.lm.load_official(weights)
        self.use_je=arm.endswith('2')
        self.use_mix=arm.startswith('D')
        # The four arms have identical starting token rows and LoRA factors.
        # A separate RNG stream keeps C2 and D2 auxiliary weights identical.
        seed=torch.initial_seed()
        if self.use_mix: self.adapter=MertAdapter(dim=self.lm.dim)
        if self.use_je:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed ^ 0x4a455041)
                self.predictor=StemPredictor(dim=self.lm.dim)

    def prefix(self,wav,valid,mix=None):
        y=self.lm.audio(wav,valid)
        if self.use_mix:
            if mix is None: raise ValueError('missing MERT context')
            # 501st center is at the right edge. Interpolate onto 500 hops, then zero-pad.
            body=self.adapter(y[:,:500],mix.detach())
            y=torch.cat((body,y[:,500:]),dim=1)
        return y.masked_fill(~valid[...,None],0.)

    def auxiliary(self,wav,valid,voice,teacher,seed,control):
        if control not in ('aligned','anonymous','shifted','unmasked','mixture'):
            raise ValueError('unrecognized auxiliary objective')
        altered,visible,targets=mask_wave(wav,valid,seed)
        if not targets.any(): raise ValueError('no valid target span')
        if control=='unmasked':
            altered=wav
            visible=valid & ~targets
        if control=='anonymous': voice=torch.full_like(voice,len(events.LABELS))
        if control=='shifted':
            teacher=teacher.detach().clone()
            for b,mask in enumerate(valid):
                n=max(1,round(float(mask.sum())*teacher.shape[1]/500))
                teacher[b,:n]=teacher[b,:n].roll(n//2,0)
        # Separate input, no residual adapter, no tokens, no prior ties.
        audio=self.lm.audio(altered,valid)
        h,_=self.lm.context(audio)
        return self.predictor(h[:,:500],visible[:,:500],targets[:,:500],voice,teacher.detach())

    def forward(self,wav,mix,stem,valid,voice,tokens,*,seed=6416,weight=.05,control='aligned'):
        if valid.shape!=(len(wav),501) or valid[:,-1].any(): raise ValueError('bad validity mask')
        if weight<0 or (not self.use_je and control!='aligned'): raise ValueError('bad objective')
        if tokens.ndim!=2 or tokens.size(1)<2 or not (tokens==events.TIE).any(1).all():
            raise ValueError('expected event targets with tie prologue')
        x=self.prefix(wav,valid,mix)
        inputs=F.pad(tokens[:,:-1],(1,0),value=events.BOS)
        logits,_=self.lm(x,inputs)
        mask=(tokens==events.TIE).cumsum(1).bool() & tokens.ne(events.TIE) & tokens.ne(events.PAD)
        if not mask.any(): raise ValueError('no events')
        gold=self.lookup[tokens[mask]]
        if (gold<0).any(): raise ValueError('token outside choral vocabulary')
        ce=F.cross_entropy(logits[mask].index_select(-1,self.allowed).float(),gold)
        jepa=ce.new_zeros(())
        if self.use_je:
            teacher=mix if control=='mixture' else stem
            jepa=self.auxiliary(wav,valid,voice,teacher,seed,control)
        total=ce+weight*jepa
        if not torch.isfinite(total): raise FloatingPointError('non-finite D2 objective')
        return total,{'event':ce.detach(),'jepa':jepa.detach(),'loss':total.detach()}

    @torch.no_grad()
    def generate(self,wav,valid,mix,previous=(),limit=events.MAX_LEN):
        """Single-clip greedy decode. Only feed ties produced by Decoder.prefix()."""
        prefix=list(previous) or [events.TIE]
        if len(wav)!=1 or prefix[-1]!=events.TIE or not len(prefix)<limit<=events.MAX_LEN:
            raise ValueError('invalid window or predicted carry')
        audio=self.prefix(wav,valid,mix)
        ids=torch.tensor([[events.BOS]+prefix],device=wav.device)
        scores,kv=self.lm(audio,ids,cache=True)
        grammar=GreedyGrammar(prefix,frames=int(valid[0,:500].sum()))
        for _ in range(limit-len(prefix)):
            allowed=torch.tensor(grammar.allowed(),device=wav.device)
            best=allowed[scores[0,-1].index_select(0,allowed).argmax()]
            token=int(best)
            grammar.accept(token)
            prefix.append(token)
            if token==events.EOS: break
            scores,kv=self.lm(None,best.view(1,1),history=kv,cache=True)
        return prefix

