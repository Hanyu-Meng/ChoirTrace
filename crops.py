"""Training-only sample selection, label alignment, and frozen feature cache."""
import hashlib, json, math, os, random, shutil
from pathlib import Path
import numpy as np
import torch
from frontend import (SR, FPS, HOP, PART, LABELS, MIN_PITCH, PITCHES,
                      REV, read_audio, spectrum, embed, checksum, write_json)
from protocol import ROOT, read, must

DURATION=30
SAMPLES=SR*DURATION
FRAMES=FPS*DURATION

def crop(audio,start):
    segment=audio[start:start+SAMPLES]
    return np.pad(segment,(0,SAMPLES-len(segment))).astype(np.float32,copy=False)

def render(notes,start,valid_samples,voice_valid,frames=FRAMES):
    """No manufactured attacks/releases at crop boundaries. End is exclusive."""
    n=min(frames,math.ceil(valid_samples/HOP))
    valid=torch.arange(frames)[None,:]<n
    data={k:np.zeros((1,frames,len(LABELS),PITCHES),np.uint8) for k in ['onset','frame','offset']}
    for label,pitch,on,off in notes:
        v,p=PART[label],int(pitch)-MIN_PITCH
        if not (0<=p<PITCHES and voice_valid[v]): continue
        a,b=(on-start/SR)*FPS,(off-start/SR)*FPS
        if b<=0 or a>=n: continue
        l=max(0,min(n-1,round(a)))
        r=min(n,max(l+1,round(b)))
        data['frame'][0,l:r,v,p]=1
        if a>=0:
            data['onset'][0,max(0,l-2):min(n,l+3),v,p]=1
        if b<=valid_samples/HOP:
            u=min(n-1,round(b))
            data['offset'][0,max(0,u-2):min(n,u+3),v,p]=1
    out={k:torch.from_numpy(x) for k,x in data.items()}
    out['voice_valid']=torch.as_tensor(voice_valid,dtype=torch.bool).view(1,-1)
    return out,valid

def windows(item):
    """Cover each training track once with a deterministic target per audible window."""
    notes=item['notes']; n=item['samples']; sid=item['id']
    for start in range(0,n,SAMPLES):
        size=min(SAMPLES,n-start)
        if size<SR: continue
        lo,hi=start/SR,(start+size)/SR
        active={v for v,p,a,b in notes if v in item['stems'] and MIN_PITCH<=p<MIN_PITCH+PITCHES
                and min(b,hi)>max(a,lo)}
        if not active: continue
        rng=random.Random(f'{sid}_{start}_stem_v1')
        yield (sid,start,size,rng.choice(sorted(active)))

def cache_root(info):
    key=hashlib.sha256()
    for tag in [REV, info['archive'],info['splits']]+[checksum(ROOT/(n+'.py')) for n in
            ('dataset','frontend','crops','alignment')]:
        key.update(tag.encode('ascii'))
    return ROOT/'cache'/('train_'+key.hexdigest()[:24])

def get_index(db,info,limit=0):
    """Audit only train. Per-work results are reusable after an interrupted QA pass."""
    from dataset import Skipped
    root=cache_root(info)
    directory=root/'qa'
    directory.mkdir(parents=True,exist_ok=True)
    if not limit: must(shutil.disk_usage(root).free>50*2**30,'insufficient cache space')
    items={}; skipped={}; jobs=[]
    for row in db.rows('train'):
        sid=str(row['song_id'])
        must(sid.isdigit() and row['split']=='train','non-training example')
        path=directory/(sid+'.json')
        if not path.exists():
            try:
                obj=db.song(row)
                meta=dict(id=sid,samples=len(obj['audio']),notes=obj['notes'],qc=obj['qc'],
                          stems=obj['stems'],valid=obj['voice_valid'].tolist(),master=row['master'])
            except Skipped as exc:
                meta=dict(id=sid,excluded=str(exc))
            write_json(path,meta)
        meta=read(path)
        must(meta['id']==sid,'bad cache')
        if 'excluded' in meta:
            skipped[sid]=meta['excluded']; continue
        clips=list(windows(meta))
        if not clips:
            skipped[sid]='no audible training windows'; continue
        items[sid]=meta
        jobs.extend(clips)
        if len(items)%25==0: print('QA',len(items),len(skipped),len(jobs),flush=True)
        if limit and len(items)>=limit: break
    must(len(items)>0 and len(jobs)>0,'all training tracks were excluded')
    if not limit:
        write_json(root/'audit.json',dict(songs=len(items),clips=len(jobs),excluded=skipped,
            masked_parts=sum(len(x['valid'])-sum(x['valid']) for x in items.values()),
            used=sorted(items),hours=sum(j[2] for j in jobs)/SR/3600))
    return root,items,jobs

def features(db,root,item,job,enc,device,want_stem):
    sid,start,size,label=job
    folder=root/'features'/sid
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(str(start)+'.npz')
    aux=folder/(str(start)+'_'+label+'.npy')
    # Cache only 30 s windows. Both conditions consume the same FP16-quantized features.
    if not path.exists():
        audio=read_audio(db_raw(db,item['master']))
        must(len(audio)==item['samples'],'unexpected duration')
        wave=torch.from_numpy(crop(audio,start))[None].to(device)
        spec=spectrum(wave)[0].cpu().numpy().astype('float16')
        h=embed(enc,wave)[0].cpu().numpy().astype('float16')
        tmp=path.with_suffix('.tmp.'+str(os.getpid()))
        with tmp.open('xb') as f: np.savez(f,hidden=h,spectral=spec)
        os.replace(tmp,path)
    def tensor(arr):
        must(np.isfinite(arr).all(),'corrupt features')
        return torch.from_numpy(arr)[None].to(device=device,dtype=torch.float32)
    with np.load(path,allow_pickle=False) as z:
        hidden,spectral=tensor(z['hidden']),tensor(z['spectral'])
    target=None
    if want_stem:
        if not aux.exists():
            stem=read_audio(db_raw(db,item['stems'][label]))
            wave=torch.from_numpy(crop(stem,start))[None].to(device)
            z=embed(enc,wave)[0].cpu().numpy().astype('float16')
            tmp=aux.with_suffix('.tmp.'+str(os.getpid()))
            with tmp.open('xb') as f: np.save(f,z,allow_pickle=False)
            os.replace(tmp,aux)
        target=tensor(np.load(aux,allow_pickle=False))
    return hidden,spectral,target

def db_raw(db,path):
    return db.read_member(path)

