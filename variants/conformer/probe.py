"""CPU integration probe using only synthesized signals and local pinned weights.

Run from the project root with python -B -m variants.conformer.probe.
This exercises the model and gradients without training any parameters.
"""
import json, os, statistics, time
from pathlib import Path
import torch
from frontend import SR, REV, PART, LABELS, N_BINS, PITCHES, embed, encoder, spectrum
from train import make_net, batch
from protocol import ROOT, must


def signal():
    t = torch.arange(SR*30,dtype=torch.float32)/SR
    waves=[]
    notes=[]
    parts={'S1':(67,69,71,72),'A1':(60,62,64,60),'T1':(57,62,65,57),'B1':(48,47,45,43)}
    for part,pitches in parts.items():
        x=torch.zeros_like(t)
        for bar in range(15):
            pitch=pitches[bar%4]
            start=bar*2
            span=slice(start*SR,(start+2)*SR)
            local=t[span]-start
            phase=2*torch.pi*(440*2**((pitch-69)/12))*local
            x[span]=.10*torch.sin(torch.pi*local/2).square()*(torch.sin(phase)+.2*torch.sin(2*phase))
            notes.append((part,pitch,start,start+2.))
        waves.append(x)
    return torch.stack([sum(waves),waves[1]]), notes


def run():
    torch.set_num_threads(2)
    must(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    audio,notes=signal()
    model=encoder('cpu')
    hidden=embed(model,audio)
    fine=spectrum(audio[:1])
    must(list(hidden.shape)==[2,750,1024] and list(fine.shape)==[1,3000,N_BINS],'unexpected frontend shape')
    del model
    rows=[]
    item=dict(notes=notes,valid=[True]*len(PART))
    job=('synth',0,30*SR,'A1')
    for objective in ('base','aligned'):
        for arch in ('tcn','conformer'):
            torch.manual_seed(6416)
            net=make_net(objective,arch).eval()
            param=sum(p.numel() for p in net.parameters() if p.requires_grad)
            with torch.no_grad():
                timings=[]
                for i in range(6):
                    t0=time.perf_counter()
                    pred=net(hidden[:1],fine)
                    timings.append(time.perf_counter()-t0)
                    must(all(torch.isfinite(v).all().item() for v in pred.values()),'bad output')
                    must(pred['onset'].shape==(1,3000,len(PART),PITCHES),'bad onset tensor')
                    del pred
            net.train()
            target=hidden[1:] if objective=='aligned' else None
            torch.manual_seed(6416)
            loss,terms=batch(net,objective,hidden[:1],fine,target,job,item,torch.device('cpu'),.05)
            loss.backward()
            must(all(p.grad is not None and torch.isfinite(p.grad).all().item()
                     for p in net.parameters() if p.requires_grad),'bad gradient')
            must((float(terms['jepa'])>0)==(objective=='aligned'),'wrong JEPA path')
            must(any(p.grad.abs().sum().item()>0 for p in net.temporal.parameters()),'zero temporal gradient')
            if arch=='conformer':
                must(all(b.qkv.weight.grad.abs().sum().item()>0 for b in net.temporal[0].blocks),
                     'inactive attention')
            rows.append(dict(decoder=arch,mode=objective,trainable=param,
                             forward_ms_median=round(1000*statistics.median(timings[1:]),2),
                             finite_gradients=True,output=[1,3000,len(PART),PITCHES]))
            del loss,terms,net
    return dict(input='30s synthetic sinusoids only', encoder=REV,
                timing='CPU 2 threads, forward only after frozen features, no MIDI decode, median of 5',
                optimizer_steps=0,rows=rows)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,indent=2))
