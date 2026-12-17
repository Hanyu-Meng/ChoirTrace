"""Compare registered greedy runs without re-running inference or opening test data."""
import argparse, json
from . import attribution, evaluate as ev
from .train import source_hashes
from metrics import evaluate
from protocol import RUNS, protocol, must, read, safe_name
from frontend import checksum
from uncertainty import paired


def validated(run,fold,info):
    must(fold in ('val','you'),'validation only')
    root=RUNS/safe_name(run)
    path=root/(fold+'_greedy')/'result.json'
    must(path.is_file() and path.resolve()==path,'missing validation record')
    rec=read(path)
    cfg,status=read(root/'config.json'),read(root/'status.json')
    must(cfg['run']==rec['run']==run and rec['fold']==fold and rec['data']==info==cfg['data']
         and rec['decoding']==ev.DECODE and not cfg['smoke'] and not cfg['limit']
         and cfg['code']==source_hashes() and status['state']=='done'
         and checksum(root/'latest.pt')==status['checkpoint']==rec['checkpoint'],
         'invalid experiment provenance')
    must(all(rec[k]==cfg[k] for k in ('mode','arm','decoder','seed','clip_sha','steps')),
         'results differ from training configuration')
    if fold=='you':
        must(checksum(root/'val_greedy/result.json')==rec['val_sha256'],'internal result changed')
    ev._coverage(fold,rec['records'],rec['excluded'],rec['scores'])
    return rec,cfg,checksum(path)


def match(fold,base,variant):
    must(fold in ('val','you') and base!=variant,'expected two validation runs')
    info=protocol()
    a,x,left=validated(base,fold,info)
    b,y,right=validated(variant,fold,info)
    for k in ('clip_sha','lr','seed','steps','accum','rank','muscriptor','mert','weight'):
        must(x[k]==y[k],'unmatched '+k)
    ci=paired(a['records'],b['records'])
    first={r['id']:r for r in a['records']}
    second={r['id']:r for r in b['records']}
    excluded={}; triples=[]
    for rid,work,_,notes,_ in ev.subset(fold,excluded):
        lhs,rhs=first.pop(rid),second.pop(rid)
        for row in (lhs,rhs):
            must(row['group']==work and row['scores']==evaluate([(notes,row['predictions'])]),
                 'reference, score or work changed')
        triples.append((notes,lhs['predictions'],rhs['predictions']))
    must(not first and not second and excluded==a['excluded']==b['excluded'],'coverage mismatch')
    return dict(base=base,variant=variant,fold=fold,results_sha256=[left,right],
                macro_onset_f1=ci,attribution=attribution.evaluate(triples))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fold',choices=('val','you'))
    p.add_argument('base',type=safe_name)
    p.add_argument('variant',type=safe_name)
    print(json.dumps(match(**vars(p.parse_args())),allow_nan=False,indent=2))

