"""Joint A/B/C/D freeze and single-use C/D internal test. Never opens external test."""
import argparse, csv, json, os, time
from collections import Counter
import torch
import evaluate as baseline
from frontend import SR, encoder, checksum, write_json
from inference import write_midi
from metrics import evaluate
from protocol import RUNS, CSV, must, protocol, read, safe_name, private
from train import gpu
from . import compare, evaluate as validation
from .train import restore

LOCK=baseline.LOCK


def decision(run,info):
    root=RUNS/safe_name(run)
    must(private(root),'untrusted run')
    cfg=read(root/'config.json')
    if cfg['decoder']=='muscriptor-small':
        val,_,v=compare.validated(run,'val',info)
        ext,_,e=compare.validated(run,'you',info)
        key='greedy'
        ck=val['checkpoint']
        must(v==ext['val_sha256'] and ext['checkpoint']==ck,'unmatched external result')
    else:
        must(cfg['decoder'] in ('tcn','conformer'),'unknown decoder')
        root,ck=baseline.run_state(run,info)
        key=baseline.selected(root,ck)
        vp,ep=[root/(f+'_'+key)/'result.json' for f in ('val','you')]
        val,ext=read(vp),read(ep)
        v,e=checksum(vp),checksum(ep)
        for record in (val,ext):
            must(record['thresholds']==baseline.PRESETS[key],'wrong decoding preset')
    for f,record in (('val',val),('you',ext)):
        must(record['fold']==f and record['run']==run and record['checkpoint']==ck
             and record['data']==info,'wrong validation result')
        validation._coverage(f,record['records'],record['excluded'],record['scores'])
    must(val['scores']['macro_f1']>0,'inspect collapsed model before freeze')
    return dict(preset=key,checkpoint=ck,val=v,external=e)


def freeze(runs):
    must(runs and len(set(runs))==len(runs),'expected unique candidate IDs')
    must(not LOCK.exists() and not LOCK.is_symlink(),'selection already closed')
    info=protocol()
    decisions={r:decision(r,info) for r in runs}
    must(protocol()==info,'protocol changed')
    with LOCK.open('x') as stream:
        json.dump(dict(data=info,decisions=decisions),stream,indent=2)
    print(LOCK)


def authorized(run,info):
    must(LOCK.is_file() and LOCK.resolve()==LOCK,'freeze required')
    lock=read(LOCK)
    choice=lock['decisions'].get(run)
    must(lock['data']==info and choice and choice['preset']=='greedy','not a frozen C/D model')
    must(decision(run,info)==choice,'selection no longer matches frozen records')
    return choice


def score(run):
    root=RUNS/safe_name(run)
    out=root/'test_greedy'
    info=protocol()
    choice=authorized(run,info)
    must(not out.exists() and not out.is_symlink(),'one test per frozen run')
    with gpu() as device:
        net,cfg,digest=restore(run,device)
        identity=validation._identity(run,net,cfg,digest,info)
        enc=encoder(device) if net.use_mix else None
        must(authorized(run,info)==choice and choice['checkpoint']==digest,'checkpoint changed')
        out.mkdir(mode=0o700,exist_ok=False)
        # Reserve the one permitted pass before opening test audio.
        write_json(out/'selection.json',choice)
        records=[]; pairs=[]; excluded={}; totals=Counter()
        runtime=duration=0.
        with CSV.open() as f:
            expected={r['song_id'] for r in csv.DictReader(f) if r['split']=='test'}
        for rid,group,audio,ref,read_s in baseline.subset('test',excluded):
            must(rid in expected,'unexpected recording')
            audit={}
            torch.cuda.synchronize(device)
            t=time.perf_counter()
            pred=validation.transcribe(enc,net,audio,device,audit=audit)
            torch.cuda.synchronize(device)
            seconds=time.perf_counter()-t+read_s
            runtime+=seconds
            duration+=len(audio)/SR
            totals.update({k:audit[k] for k in ('windows','tokens','limit_hits','missing_eos','notes')})
            if len(records)<3: write_midi(pred,out/f'example_{len(records):02d}.mid')
            records.append(dict(id=rid,group=group,scores=evaluate([(ref,pred)]),predictions=pred,
                                generation=audit,seconds=seconds,duration=len(audio)/SR))
            pairs.append((ref,pred))
        seen={r['id'] for r in records}
        must(records and len(seen)==len(records) and seen.isdisjoint(excluded)
             and seen.union(excluded)==expected,'test coverage mismatch')
        must(protocol()==info and authorized(run,info)==choice,'selection changed')
        report=dict(identity,fold='test',records=records,scores=evaluate(pairs),excluded=excluded,
                    generation=dict(totals),selection=choice,seconds=runtime,audio_seconds=duration,
                    rtf=runtime/duration,peak_mib=torch.cuda.max_memory_allocated(device)/2**20)
        write_json(out/'result.json',report)
        print(json.dumps(report['scores'],allow_nan=False))


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','test'))
    parser.add_argument('runs',nargs='+',type=safe_name)
    args=parser.parse_args()
    if args.stage=='freeze':
        freeze(args.runs)
    else:
        must(len(args.runs)==1,'one supervised test at a time')
        score(args.runs[0])

