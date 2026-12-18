"""Training-only decode diagnostics for a completed 2- or 100-update E1 pilot."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1


def stats(notes):
    voices=Counter()
    events=defaultdict(list)
    keys=Counter()
    durations=[]
    for v,p,a,b in notes:
        assert b>a>=0
        voices[v]+=1
        events[v].extend([(a,1),(b,-1)])
        keys[v,p,round(100*a)]+=1
        durations.append(b-a)
    poly={}
    for v,t in events.items():
        k=mx=0
        for _,inc in sorted(t):
            k+=inc
            mx=max(mx,k)
        poly[v]=mx
    return dict(notes=len(notes),voices=voices,peak_simultaneous=poly,
                short_lt_50ms=sum(x<.05-1e-7 for x in durations),
                median_ms=round(1000*median(durations),2) if durations else None,
                repeated_onsets=sum(n-1 for n in keys.values()),
                dominant=round(max(voices.values())/len(notes),4) if voices else None)


def diagnose(stage, arm):
    if not __debug__:
        raise ValueError('assertions are required')
    args = e1.args_for(arm, stage)
    run = args.run
    seal, cache = e1.stamp()
    e1.check_exit('job-' + run)
    e1.record(arm, stage, seal)
    e1.guard.live_preflight()
    free, pids = e1.guard.snapshot()
    e1.guard.background(pids, [])
    e1.check(free >= 16384, 'less than 16 GiB free at startup')

    import torch
    from d2 import train as tr
    from frontend import read_audio, SR
    from variants.conformer.probe import signal
    from d2.inference import transcribe

    path = tr.RUNS / run
    assert tr.private(path)
    cfg = tr.read(path / 'config.json')
    assert cfg['mert'] == tr.REV and cfg['muscriptor'] == tr.backbone.SHA
    tr.check_weights()
    pt = path / 'latest.pt'
    records = e1.rows(run)
    if stage == 'pilot':
        sid,_,_,voice=records[0]['crops'][0]
        item=tr.read(cache/'qa'/(sid+'.json'))
        assert tr.data._check(item,sid)
        with closing(tr.ChoirArchive(tr.ZIP,tr.CSV)) as db:
            master,_=tr.data._members(db,item,sid,voice)
            wave=read_audio(db.read_member(master))[:30*SR]
        length=len(wave)/SR
        reference=[(v,p,a,min(b,length)) for v,p,a,b in item['notes'] if a<length]
        assert reference
        s,y=signal()
        with tr.gpu() as device:
            raw=torch.load(pt,map_location='cpu',weights_only=True)
            assert raw['config']==cfg and raw['step']==cfg['steps']
            net=tr.build(cfg)
            tr.apply_delta(net,raw['delta'])
            net=net.to(device).eval()
            enc=tr.encoder(device) if net.use_mix else None
            for tag,x,ref in [('train_start',wave,reference),('synthetic',s[0].numpy(),y)]:
                start=time.monotonic()
                audit={}
                est=transcribe(enc,net,x,device,audit=audit,limit=2000)
                print(json.dumps(dict(run=run,scope=tag,seconds=time.monotonic()-start,reference=stats(ref),
                                      predicted=stats(est),audit=audit),allow_nan=False),flush=True)
            print('peak MiB',torch.cuda.max_memory_allocated(device)/2**20)
    else:
        from d2 import events
        from d2.grammar import GreedyGrammar
        from d2.inference import _context
        from scipy.signal import resample_poly
        import numpy as np
        from d2.mel import SAMPLES
        samples=[]
        with closing(tr.ChoirArchive(tr.ZIP,tr.CSV)) as db:
            f=cache
            seen=set()
            for step in records:
                for sid,start,_,voice in step['crops']:
                    if sid in seen: continue
                    seen.add(sid)
                    item=tr.read(f/'qa'/(sid+'.json'))
                    assert tr.data._check(item,sid)
                    master,_=tr.data._members(db,item,sid,voice)
                    wave=read_audio(db.read_member(master))[:30*SR]
                    notes=[(v,p,a,min(b,len(wave)/SR)) for v,p,a,b in item['notes'] if a<len(wave)/SR]
                    samples.append((sid,wave,notes))
            print('observed songs',len(seen),'total contexts',len(records)*2)
            print('no incoming ties',sum(events.encode_clip(tr.read(f/'qa'/(i+'.json'))['notes'],t/SR,n/SR)[0]==events.TIE for l in records for i,t,n,v in l['crops']))
        with tr.gpu() as device, torch.inference_mode():
            raw=torch.load(pt,map_location='cpu',weights_only=True)
            assert raw['config']==cfg and raw['step']==cfg['steps']
            net=tr.build(cfg).to(device).eval()
            enc=tr.encoder(device)
            tr.apply_delta(net,raw['delta'])
            for sid,x,notes in samples:
                mix=_context(enc,x,0,device)
                xs=resample_poly(x,2,3)
                cls=[]
                for n in range(min(6,len(x)//(5*SR))):
                    if not any(n*5<=a<(n+1)*5 for _,_,a,b in notes):continue
                    valid=torch.arange(501,device=device)[None]<500
                    w=torch.from_numpy(xs[n*SAMPLES:(n+1)*SAMPLES])[None].to(device)
                    ids=torch.tensor([[events.BOS,events.TIE]],device=device)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pref=net.prefix(w,valid,mix[:,n*125:n*125+125])
                        lg,_=net.lm(pref,ids,cache=True)
                    idx=GreedyGrammar([events.TIE],frames=500).allowed()
                    p=lg[0,-1,list(idx)].float().softmax(0)
                    cls.append([int(idx[p.argmax().item()]),round(float(p[idx.index(events.EOS)]),3), int((p==p.max()).sum()),int(lg[0,-1].argmax())])
                print('pilot',sid,'rms',round(float(np.sqrt(np.mean(x**2))),4),'no-tie first token, P(EOS)',cls,flush=True)
                audit={}
                est=transcribe(enc,net,x,device,audit=audit,limit=2000)
                print('TRAIN',sid,len(notes),len(est),stats(est),audit['issues'],audit['missing_eos'],flush=True)
    assert e1.stamp()[0] == seal
    print('TRAIN_DIAGNOSTIC_END' if stage == 'pilot' else 'DONE')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['pilot', 'long'])
    parser.add_argument('arm', choices=list(e1.IDS))
    args = parser.parse_args()
    diagnose(args.stage, args.arm)
