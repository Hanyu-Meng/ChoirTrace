"""Held-out evaluation of mixture-only predictions, grouped by work."""
import argparse, csv, json, os, time
from pathlib import Path
import torch
from protocol import ROOT, ZIP, CSV, EXTERNAL, YOU, RUNS, protocol, read, must, safe_name
from frontend import SR, encoder, read_audio, checksum, write_json
from train import gpu, make_net, sources
from dataset import ChoirArchive, Skipped
from inference import transcribe, write_midi
from metrics import evaluate
from youchorale import load_valid

PRESETS={
    'default':dict(onset_threshold=.50,frame_threshold=.50,release_threshold=.30,offset_threshold=.50,presence_threshold=.40),
    'sensitive':dict(onset_threshold=.30,frame_threshold=.35,release_threshold=.20,offset_threshold=.40,presence_threshold=.35),
    'strict':dict(onset_threshold=.60,frame_threshold=.65,release_threshold=.45,offset_threshold=.60,presence_threshold=.50)
}
LOCK=ROOT/'manifests/final/decision.json'

def subset(split,failures):
    if split=='you':
        with EXTERNAL.open() as f:
            groups={r['source_id']:r['composer']+'|'+r['title'] for r in csv.DictReader(f) if r['split']=='valid'}
        must(len(groups)==40 and len(set(groups.values()))==24,'invalid YouChorale groups')
        for rid,path,notes in load_valid(YOU):
            t0=time.perf_counter()
            wav=read_audio(path)
            yield rid,groups[rid],wav,notes,time.perf_counter()-t0
    else:
        db=ChoirArchive(ZIP,CSV)
        try:
            for row in db.rows(split):
                try:
                    # Measure decoding of the actual mixture separately from reference preparation.
                    t0=time.perf_counter()
                    wav=read_audio(db.read_member(row['master']))
                    elapsed=time.perf_counter()-t0
                    song=db.song(row)
                    yield row['song_id'],row['group_id'],wav,song['notes'],elapsed
                except Skipped as ex:
                    failures[row['song_id']]=str(ex)
        finally: db.close()

def run_state(run,info):
    root=RUNS/safe_name(run)
    cfg=read(root/'config.json')
    status=read(root/'status.json')
    must(cfg['run']==run and cfg['data']==info and cfg['code']==sources(),'code or protocol changed')
    must(not cfg['limit'] and status['state']=='done' and status['step']==cfg['steps'],'ineligible run')
    must(checksum(root/'latest.pt')==status['checkpoint'],'checkpoint mismatch')
    return root,status['checkpoint']

def selected(root,ck):
    options=[]
    for key in PRESETS:
        p=root/('val_'+key)/'result.json'
        if not p.exists(): continue
        d=read(p)
        must(d['checkpoint']==ck and d['thresholds']==PRESETS[key] and d['fold']=='val',
             'invalid validation record')
        options.append((key,d['scores']['macro_f1']))
    must(options,'run internal validation first')
    return max(options,key=lambda x:x[1])[0]

def freeze(runs):
    info=protocol()
    must(not LOCK.exists(),'test decisions already frozen')
    decisions={}
    for run in runs:
        root,ck=run_state(run,info)
        key=selected(root,ck)
        val=root/('val_'+key)/'result.json'
        ext=root/('you_'+key)/'result.json'
        must(read(ext)['checkpoint']==ck and read(ext)['scores']['recordings']==40,'missing YouChorale validation')
        must(read(val)['scores']['macro_f1']>0,'degenerate validation results')
        decisions[run]=dict(preset=key,checkpoint=ck,val=checksum(val),external=checksum(ext))
    must(decisions,'name at least one eligible run')
    with LOCK.open('x') as f: json.dump(dict(data=info,decisions=decisions),f,indent=2)
    print(LOCK)

def check_decision(root,run,ck,info,key):
    control=read(LOCK)
    choice=control['decisions'][run]
    must(control['data']==info and choice==dict(checkpoint=ck,preset=key,
         val=checksum(root/('val_'+key)/'result.json'),external=checksum(root/('you_'+key)/'result.json')),
         'not the frozen model and thresholds')

def score(run,fold,preset):
    info=protocol()
    root,ck=run_state(run,info)
    if fold=='val':
        key=preset or 'default'
        must(not LOCK.exists() and not any(root.glob('you_*')),'validation selection closed')
    else:
        key=selected(root,ck)
        must(preset in (None,key),'use the internal validation choice')
        if fold=='test': check_decision(root,run,ck,info,key)
        else: must(not LOCK.exists(),'external validation closed')
    cfg=read(root/'config.json')
    out=root/(fold+'_'+key)
    with gpu() as device:
        enc=encoder(device)
        state=torch.load(root/'latest.pt',map_location='cpu',weights_only=True)
        must(state['config']==cfg,'config mismatch')
        net=make_net(cfg['mode'],cfg.get('decoder','tcn'))
        net.load_state_dict(state['model'])
        net.to(device).eval()
        out.mkdir(exist_ok=False)
        pairs=[]; records=[]; failures={}; duration=0.; runtime=0.
        for rid,group,wav,ref,seconds in subset(fold,failures):
            torch.cuda.synchronize()
            t0=time.perf_counter()
            est=transcribe(enc,net,wav,device,**PRESETS[key])
            torch.cuda.synchronize()
            seconds+=time.perf_counter()-t0
            runtime+=seconds
            duration+=len(wav)/SR
            pairs.append((ref,est))
            sample=evaluate([(ref,est)])
            if len(records)<3:
                write_midi(est,out/('example_%02d.mid'%len(records)))
            records.append(dict(id=rid,group=group,scores=sample,seconds=seconds,duration=len(wav)/SR))
            if len(records)%5==0: print(fold,len(records),'tracks',round(runtime/duration,4),'RTF',flush=True)
        must(len(records)>0 and (fold!='you' or len(records)==40),'missing recordings')
        report=dict(fold=fold,run=run,checkpoint=ck,thresholds=PRESETS[key],data=info,
                    seconds=runtime,audio_seconds=duration,rtf=runtime/duration,
                    peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    rtf_scope='decode audio, resample, spectrum, MERT, neural and event decoding; excludes weights, references and export',
                    scores=evaluate(pairs),records=records,excluded=failures)
        write_json(out/'result.json',report)
        print(json.dumps({k:v for k,v in report.items() if k!='records'},ensure_ascii=False))

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fold',choices=('val','you','freeze','test'))
    p.add_argument('runs',nargs='+',type=safe_name)
    p.add_argument('--preset',choices=PRESETS)
    args=p.parse_args()
    if args.fold=='freeze': freeze(args.runs)
    else:
        must(len(args.runs)==1,'score one run at a time')
        score(args.runs[0],args.fold,args.preset)
