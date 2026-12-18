"""S30/S31. Train-only cross-validation. No validation, test or external entry point."""
import collections,csv,fcntl,hashlib,json,math,os,random,re,sys,time,unittest,zipfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(HERE.parent/'ct_score'),str(ROOT)]
from s31_model import MeterTCN,METERS
from score_qa import inspect
from protocol import private,protocol,CSV,ZIP
from crops import cache_root
RUNS=ROOT/'runs'
def pin(name):
    value=os.environ.get('CT_'+name+'_SHA256','')
    if not re.fullmatch('[0-9a-f]{64}',value):
        raise ValueError("Set CT_"+name+"_SHA256 to the reviewed digest")
    return value


def digest(p):
    assert p.is_file() and p.resolve()==p
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    assert p.is_file() and p.resolve()==p
    return json.loads(p.read_bytes())

def save(p,v):
    with p.open('x') as f:json.dump(v,f,sort_keys=True,allow_nan=False)

def run(m):
    assert m in ('smoke','s30','s31')
    return RUNS/('ct-score-v3-active-'+m+'01')

def check(m):
    p=run(m)
    assert read(p/'stage.exit')==0 and digest(p/'result.json')==pin('PREVIOUS')
    info=read(p/'result.json')
    assert info['mode']==m and info['code']==digest(HERE/'SHA256SUMS')
    return info

def smoke():
    suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_s31_model.py')
    res=unittest.TextTestRunner(verbosity=2).run(suite)
    assert res.wasSuccessful() and not res.skipped and res.testsRun==3
    return dict(passed=res.testsRun,parameters=sum(p.numel() for p in MeterTCN().parameters()))

def data(info):
    cache=cache_root(info)
    assert cache.resolve()==cache and cache.parent==ROOT/'cache'
    assert digest(cache/'audit.json')==pin('CACHE_AUDIT')
    assert digest(RUNS/'d201/audit.json')==pin('D2_AUDIT')
    src=RUNS/'ct-score-train01/records.jsonl'
    assert digest(src)==pin('TRAIN_RECORDS')
    with CSV.open() as f:index={r['song_id']:r for r in csv.DictReader(f) if r['split']=='train'}
    prior={x['id']:x for x in map(json.loads,src.read_bytes().splitlines())}
    pool=set(read(cache/'audit.json')['used'])
    d2=pool-set(read(RUNS/'d201/audit.json')['excluded'])
    assert len(index)==792 and set(index)==set(prior) and len(pool)==732 and pool<=set(index) and len(d2)==659
    selected={k for k,v in prior.items() if v['status']=='eligible'}
    assert len(selected)==len({index[k]['group_id'] for k in selected})==151
    return cache,index,prior,pool,d2,selected

def features(cache,sid,n):
    assert sid.isdecimal() and n>=24000
    parts=[]
    notes=read(cache/'qa'/(sid+'.json'))['notes']
    starts=[t for t in range(0,n,720000) if any(min(u,min(n,t+720000)/24000)>max(a,t/24000) for _,_,a,u in notes)]
    assert starts and starts==list(range(starts[0],starts[-1]+1,720000))
    assert starts==sorted(int(p.stem) for p in (cache/'features'/sid).glob('*.npz'))
    assert n-starts[-1]>=24000
    for start in starts:
        length=min(720000,n-start)
        if length<24000:break
        src=cache/'features'/sid/(str(start)+'.npz')
        assert src.is_file()
        assert src.resolve()==src
        with np.load(src,allow_pickle=False) as f:h=f['hidden']
        assert h.shape==(750,1024) and h.dtype==np.float16 and np.isfinite(h).all()
        h=h[:math.ceil(length/960)].astype('float32')
        parts.extend(h[i:i+25].mean(axis=0) for i in range(0,len(h),25))
    return np.stack(parts)

def s30(dest,info):
    check('smoke')
    cache,index,prior,pool,d2,selected=data(info)
    rows=[];missing=[];timing=set();seconds=0;bars=0;groups=collections.Counter()
    with zipfile.ZipFile(ZIP) as z:
        for sid in sorted(selected&d2):
            item=index[sid];meta,score=inspect(z,item)
            assert score is not None and meta==prior[sid] and meta['meter'] in METERS
            qa=read(cache/'qa'/(sid+'.json'))
            assert qa['id']==sid and qa['master']==item['master']
            man=json.loads(z.read(item['manifest']))
            for obj in [man,*man['parts'],qa]:
                timing.update(k for k in obj if re.search('tick|beat|align|stamp|timing|render|offset|tempo|anchor|sync',k,re.I))
            n=qa['samples'];nb=len(score['bars'])
            seconds+=n/24000;bars+=nb;groups[meta['meter']]+=1
            x=features(cache,sid,n)
            if x is None:missing.append(sid);continue
            with (dest/(sid+'.npy')).open('xb') as f:np.save(f,x,allow_pickle=False)
            rows.append(dict(sid=sid,work=item['group_id'],meter=meta['meter'],n=n,bars=nb,seconds=len(x),
                             sha=digest(dest/(sid+'.npy'))))
    rng=random.Random(6416)
    assert len(rows)==len({r['work'] for r in rows})
    offset=0
    for meter in METERS:
        part=[r for r in rows if r['meter']==meter];rng.shuffle(part)
        for k,r in enumerate(part):r['fold']=(offset+k)%3
        offset+=len(part)
    save(dest/'inventory.json',dict(records=rows,missing=missing))
    return dict(intersection=len(selected&d2),outside_qa=len(selected-pool),
                outside_d2=len((selected&pool)-d2),intersection_meters=dict(groups),minutes=seconds/60,bars=bars,
                timing_keys=sorted(timing),verified_anchors=0,time_supervision=False,cache_missing=len(missing),
                inventory=digest(dest/'inventory.json'),usable=len(rows),
                usable_minutes=sum(r['n'] for r in rows)/24000/60,pooled_seconds=sum(r['seconds'] for r in rows),
                usable_bars=sum(r['bars'] for r in rows),usable_counts={m:sum(r['meter']==m for r in rows) for m in METERS},
                folds=[dict(collections.Counter(r['meter'] for r in rows if r['fold']==i)) for i in range(3)])

def s31(dest,info):
    s=check('s30'); src=run('s30')
    assert digest(src/'inventory.json')==s['inventory']
    cache,index,prior,pool,d2,selected=data(info)
    rows=read(src/'inventory.json')['records']
    assert len(rows)==len(set(r['work'] for r in rows))==s['usable'] and len(rows)>15
    X=[];Y=[]
    for r in rows:
        sid=r['sid'];assert sid in selected&d2 and index[sid]['group_id']==r['work']
        assert r['meter']==prior[sid]['meter'] and r['fold'] in range(3)
        p=src/(sid+'.npy')
        assert digest(p)==r['sha']
        x=torch.from_numpy(np.load(p,allow_pickle=False))
        assert x.shape==(r['seconds'],1024) and torch.isfinite(x).all()
        X.append(x);Y.append(METERS.index(r['meter']))
    labels=torch.tensor(Y)
    conf=torch.zeros((6,6),dtype=torch.long);oof={};stat=[];major=0
    for fold in range(3):
        torch.manual_seed(6416+fold)
        train=[i for i,r in enumerate(rows) if r['fold']!=fold]
        dev=[i for i,r in enumerate(rows) if r['fold']==fold]
        assert train and dev and not {rows[i]['work'] for i in dev}&{rows[i]['work'] for i in train}
        joint=torch.cat([X[i] for i in train])
        mean=joint.mean(0);scale=joint.std(0).clamp_min(1e-5)
        frequency=labels[train].bincount(minlength=6)
        weight=frequency.float().clamp_min(1).rsqrt()
        major+=int((labels[dev]==frequency.argmax()).sum())
        net=MeterTCN()
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        def batch(ix):
            items=[(X[i]-mean)/scale for i in ix]
            scores=net(torch.nn.utils.rnn.pad_sequence(items,batch_first=True),[len(x) for x in items])
            assert torch.isfinite(scores).all()
            return scores
        losses=[]
        for epoch in range(12):
            net.train();losses_epoch=[]
            order=[train[i] for i in torch.randperm(len(train)).tolist()]
            for k in range(0,len(train),8):
                ix=order[k:k+8];opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(batch(ix),labels[ix],weight=weight)
                assert torch.isfinite(loss)
                loss.backward()
                assert torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)>0
                opt.step();losses_epoch.append(loss.item())
            losses.append(float(np.mean(losses_epoch)))
        net.eval();hits=0
        with torch.no_grad():
            for k in range(0,len(dev),8):
                ix=dev[k:k+8]
                for i,prob in zip(ix,batch(ix).softmax(-1)):
                    j=int(prob.argmax());hits+=int(j==Y[i]);conf[Y[i],j]+=1
                    assert rows[i]['sid'] not in oof
                    oof[rows[i]['sid']]=dict(prob=prob.tolist(),fold=fold)
            path=dest/('fold%d.npz'%fold)
            with path.open('xb') as f:np.savez_compressed(f,**{k:v.numpy() for k,v in net.state_dict().items()},
                                                         train_mean=mean.numpy(),train_scale=scale.numpy())
        stat.append(dict(fold=fold,train=len(train),dev=len(dev),hits=hits,first=losses[0],last=losses[-1],sha=digest(path)))
        print('FOLD',stat[-1])
    save(dest/'oof.json',oof)
    assert int(conf.sum())==len(rows)==len(oof)
    and_counts=conf.sum(1); nonzero=and_counts>0
    return dict(meters=METERS,confusion=conf.tolist(),folds=stat,works=len(rows),majority_hits=major,
                hits=int(conf.diagonal().sum()),balanced_recall=float((conf.diagonal()[nonzero].double()/and_counts[nonzero]).mean()),
                oof=digest(dest/'oof.json'),inventory=s['inventory'],epochs=12,seed=6416)

def main(mode):
    os.umask(0o077);torch.set_num_threads(1)
    assert sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
    assert ROOT==Path.cwd() and digest(HERE/'SHA256SUMS')==pin('CODE')
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        h,name=line.split()
        assert Path(name).name==name and digest(HERE/name)==h
    dest=run(mode)
    assert dest.resolve()==dest and not os.path.lexists(ROOT/'manifests/final/decision.json')
    assert not (ROOT/'gpu.lock').is_symlink()
    with (ROOT/'gpu.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic();info=protocol();assert info['splits']==pin('SPLIT')
        dest.mkdir(mode=0o700,parents=True,exist_ok=False)
        assert private(dest)
        if mode=='smoke':stats=smoke()
        elif mode=='s30':stats=s30(dest,info)
        elif mode=='s31':stats=s31(dest,info)
        assert protocol()==info and not (ROOT/'manifests/final/decision.json').exists()
        stats.update(mode=mode,code=digest(HERE/'SHA256SUMS'),split=info['splits'],elapsed=time.monotonic()-start,
                     torch=torch.__version__,numpy=np.__version__)
        save(dest/'result.json',stats)
        save(dest/'stage.exit',0)
        print('CT_V3_OK',mode,digest(dest/'result.json'),stats['elapsed'])
if __name__=='__main__':
    m,=sys.argv[1:]
    main(m)
