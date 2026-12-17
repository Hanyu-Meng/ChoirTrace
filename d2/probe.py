"""CPU-only D2 integration with local pinned MERT and synthesized SATB tones."""
import argparse, json, os, time
import torch
from scipy.signal import resample_poly
from frontend import SR, REV, PART, encoder, embed
from protocol import ROOT, must
from variants.conformer.probe import signal
from . import events, backbone
from .model import ChoralTranscriber


def run(synthetic_weights=False):
    must(os.environ.get('CUDA_VISIBLE_DEVICES')=='','explicit CPU-only environment required')
    torch.set_num_threads(2)
    torch.manual_seed(6416)
    t0=time.monotonic()
    audio,notes=signal()
    enc=encoder('cpu')
    hidden=embed(enc,audio).half().float()
    must(hidden.shape==(2,750,1024) and not hidden.requires_grad,'unexpected MERT features')
    del enc
    mix,stem=hidden[:1,:125],hidden[1:,:125]
    wav=torch.from_numpy(resample_poly(audio[0,:5*SR+SR//100].numpy(),2,3)[:80000].copy())[None]
    valid=torch.arange(501)[None]<500
    ids=torch.tensor([events.encode_clip(notes)])
    voice=torch.tensor([PART['A1']])
    weight=None if synthetic_weights else ROOT/'muscriptor/model.safetensors'
    net=ChoralTranscriber('D2',weight,synthetic=synthetic_weights).eval()
    must(net.lm.pretrained!=synthetic_weights,'wrong backbone source')
    with torch.no_grad():
        base=net.lm.audio(wav,valid)
        prefix=net.prefix(wav,valid,mix)
        must(torch.equal(base,prefix),'nonzero initial residual')
        # Bound the loop! This checks generation only, not musical validity.
        generated=net.generate(wav,valid,mix,limit=8)
        must(generated[0]==events.TIE and len(generated)>1,'empty generation')
    net.train()
    loss,terms=net(wav,mix,stem,valid,voice,ids)
    must(terms['event']>0 and terms['jepa']>0,'inactive objective')
    shared=net.lm.layers[0].up.weight
    aux=net.auxiliary(wav,valid,voice,stem,6416,'aligned')
    grad,=torch.autograd.grad(aux,shared)
    must(grad.norm()>0 and torch.isfinite(grad).all(),'no JEPA gradient into shared LoRA')
    loss.backward()
    selected=dict(qv_lora=shared,voice_input=net.lm.part_inputs,voice_output=net.lm.part_outputs,
                  mix_bridge=net.adapter.proj.weight,stem_query=net.predictor.voice.weight)
    norms={k:float(p.grad.norm()) for k,p in selected.items()}
    must(min(norms.values())>0,'inactive branch')
    for name,p in net.named_parameters():
        if p.requires_grad:
            must(p.grad is not None and torch.isfinite(p.grad).all(),'nonfinite gradient '+name)
        else: must(p.grad is None,'unfrozen base '+name)
    return dict(arm='D2',device='cpu',input='30s SATB sinusoids / first 5s only',
                songs=0,optimizer_steps=0,mert_revision=REV,mert_shape=list(hidden.shape),
                muscriptor_pretrained=net.lm.pretrained,muscriptor_sha256=backbone.SHA if net.lm.pretrained else None,
                initialization='official' if net.lm.pretrained else 'random architecture test only',
                shape=net.lm.shape,total_parameters=sum(p.numel() for p in net.parameters()),
                trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                teacher_forced_tokens=ids.numel(),greedy_cache_tokens=len(generated)-1,
                gradient_norms=norms,jepa_only_to_shared_lora=float(grad.norm()),
                synthetic_losses={k:float(v) for k,v in terms.items()},frozen_ok=True,
                finite_gradients=True,elapsed_seconds=round(time.monotonic()-t0,2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--official',action='store_true')
    group.add_argument('--synthetic-weights',action='store_true')
    print(json.dumps(run(parser.parse_args().synthetic_weights),allow_nan=False,indent=2))

