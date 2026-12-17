"""First-party PyTorch implementation of the MuScriptor-small forward interface.

Reference architecture and weight names from the official public inference source
https://github.com/muscriptor/muscriptor/tree/2d8f3289cd65b743fb2aee9ce78131214a744ca4/muscriptor
Only the pinned safetensors file is accepted for research runs. No network,
pickle, external package code or implicit downloads. Random starts are for tests.
"""
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from frontend import checksum
from .events import BOS, CARD, PART_TOKENS, VOICE_TOKEN
from .mel import mel, _constants

SHA='bbd482c786b895cf7d8f44185073d951adae2ebb8a66f82ca84cd1f84569549c'
REV='8c127f603b807520fa465c838e9bfee8a91ada4e'
SMALL=(768,12,14)


class Layer(nn.Module):
    def __init__(self,d,h,rank):
        super().__init__()
        self.h=h
        self.n1=nn.LayerNorm(d)
        self.n2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,d*3,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.ff=nn.Sequential(nn.Linear(d,4*d,bias=False),nn.GELU(),nn.Linear(4*d,d,bias=False))
        self.requires_grad_(False)
        self.down=nn.Linear(d,rank,bias=False)
        self.up=nn.Linear(rank,2*d,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x,history=None,cache=False):
        b,t,d=x.shape
        y=self.n1(x)
        q,k,v=self.qkv(y).chunk(3,dim=-1)
        # Q and V share a low-rank input basis, scale alpha/rank = 1.
        dq,dv=self.up(self.down(y)).chunk(2,dim=-1)
        q,k,v=[z.reshape(b,t,self.h,d//self.h).transpose(1,2) for z in (q+dq,k,v+dv)]
        if history is not None:
            if t!=1: raise ValueError('incremental decode expects one new token')
            k=torch.cat((history[0],k),dim=2)
            v=torch.cat((history[1],v),dim=2)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=history is None)
        x=x+self.out(y.transpose(1,2).reshape(b,t,d))
        return x+self.ff(self.n2(x)), ((k,v) if cache else None)


class PrefixLM(nn.Module):
    def __init__(self,shape=SMALL,rank=8):
        super().__init__()
        d,h,n=shape
        if d%h or d%2 or d<4 or n<1: raise ValueError('unsupported LM shape')
        self.shape=shape
        self.dim=d
        self.pretrained=False
        # Never mutate the analytic constants shared by offline test instances.
        window,bank=_constants(torch.device('cpu'))
        self.register_buffer('mel_window',window.clone(),persistent=False)
        self.register_buffer('mel_bank',bank.clone(),persistent=False)
        self.mel_proj=nn.Linear(512,d)
        self.dataset=nn.Embedding(5,d)
        self.instrument=nn.Embedding(1001,d)
        self.emb=nn.Embedding(CARD+1,d)
        self.norm=nn.LayerNorm(d)
        self.output=nn.Linear(d,CARD,bias=False)
        self.requires_grad_(False)
        self.layers=nn.ModuleList(Layer(d,h,rank) for _ in range(n))
        self.register_buffer('part_ids',torch.tensor(PART_TOKENS),persistent=False)
        self.part_inputs=nn.Parameter(torch.empty(len(PART_TOKENS),d))
        self.part_outputs=nn.Parameter(torch.empty(len(PART_TOKENS),d))
        self.init_parts()

    @torch.no_grad()
    def init_parts(self):
        for dst,src in ((self.part_inputs,self.emb),(self.part_outputs,self.output)):
            v=src.weight[VOICE_TOKEN]
            dst.copy_(v+torch.randn_like(dst)*v.std()*.01)

    @torch.no_grad()
    def load_official(self,path):
        if self.shape!=SMALL: raise ValueError('official weights require small shape')
        path=Path(path)
        if not path.is_file() or path.stat().st_size!=411888600 or checksum(path)!=SHA:
            raise ValueError('MuScriptor-small missing or unverified')
        from safetensors.torch import load_file
        state=load_file(str(path),device='cpu')
        def read_one(key,param):
            tensor=state.pop(key)
            if tensor.shape!=param.shape or not torch.isfinite(tensor).all():
                raise ValueError('invalid tensor '+key)
            param.copy_(tensor)
        pre='condition_provider.conditioners.'
        for name,dst in [('self_wav.output_proj',self.mel_proj),('instrument_group.embed',self.instrument),
                         ('dataset_name.embed',self.dataset)]:
            for sub,p in dst.named_parameters(): read_one(pre+name+'.'+sub,p)
        read_one('emb.0.weight' if 'emb.0.weight' in state else 'emb.weight',self.emb.weight)
        read_one('linears.0.weight' if 'linears.0.weight' in state else 'linear.weight',self.output.weight)
        read_one('out_norm.weight',self.norm.weight)
        read_one('out_norm.bias',self.norm.bias)
        for i,layer in enumerate(self.layers):
            pfx='transformer.layers.'+str(i)+'.'
            for key,p in [('self_attn.in_proj_weight',layer.qkv.weight),('self_attn.out_proj.weight',layer.out.weight),
                          ('norm1.weight',layer.n1.weight),('norm1.bias',layer.n1.bias),
                          ('norm2.weight',layer.n2.weight),('norm2.bias',layer.n2.bias),
                          ('linear1.weight',layer.ff[0].weight),('linear2.weight',layer.ff[2].weight)]:
                read_one(pfx+key,p)
        # The pinned checkpoint stores rounded analysis buffers. Regenerating
        # them can change low-energy log Mel bins and the first decoded token.
        analysis=pre+'self_wav.mel_spec_transform.'
        read_one(analysis+'spectrogram.window',self.mel_window)
        read_one(analysis+'mel_scale.fb',self.mel_bank)
        if state: raise ValueError('unrecognized checkpoint tensors '+str(list(state)[:4]))
        self.init_parts()
        self.pretrained=True
        return self

    def audio(self,wav,valid):
        with torch.autocast(device_type=wav.device.type,enabled=False):
            projected=self.mel_proj(mel(wav,constants=(self.mel_window,self.mel_bank)))
        return projected.masked_fill(~valid[...,None],0.)

    def embed_ids(self,ids):
        # Do not allocate a differentiable copy of the entire embedding table.
        lookup=ids[:,:,None]==self.part_ids
        new=F.embedding(lookup.long().argmax(-1),self.part_inputs)
        return torch.where(lookup.any(-1,keepdim=True),new,self.emb(ids))

    def logits(self,x):
        scores=self.output(x)
        new=F.linear(x,self.part_outputs)
        return scores.index_copy(-1,self.part_ids,new)

    def context(self,x,history=None,cache=False):
        offset=history[0][0].shape[2] if history else 0
        t=torch.arange(offset,offset+x.size(1),device=x.device,dtype=torch.float32)
        freq=10000.**(torch.arange(self.dim//2,device=x.device,dtype=torch.float32)/(self.dim//2-1))
        phase=t[:,None]/freq[None,:]
        x=x+torch.cat((torch.cos(phase),torch.sin(phase)),dim=-1).to(x.dtype)
        result=[]
        for i,layer in enumerate(self.layers):
            x,stored=layer(x,history[i] if history else None,cache)
            if cache: result.append(stored)
        return self.norm(x),result

    def forward(self,audio,ids,history=None,cache=False):
        tokens=self.embed_ids(ids)
        if history is None:
            if audio is None:raise ValueError('missing audio prefix')
            # No oracle class list. The upstream class tokenizer and forward
            # each add 1, so a missing condition (-1) addresses row 1.
            null=torch.stack([self.dataset.weight[1],self.instrument.weight[1]])
            tokens=torch.cat([audio,null[None].expand(len(tokens),-1,-1),tokens],dim=1)
        hidden,saved=self.context(tokens,history,cache)
        return self.logits(hidden[:,-ids.shape[1]:]),saved

