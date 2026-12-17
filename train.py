"""Matched synthetic pretraining pilots, with one named run per invocation."""
import argparse, contextlib, fcntl, hashlib, json, math, os, random, time
from pathlib import Path
import torch
from protocol import ROOT, ZIP, CSV, RUNS, protocol, read, must, safe_name
from frontend import LABELS, N_BINS, PITCHES, PART, REV, checksum, write_json, encoder
from dataset import ChoirArchive
from crops import render, get_index, features
from model import ChoirNet, note_loss

MODES=('base','aligned','mixture','shifted')
DECODERS=('tcn','conformer')
MODEL=dict(hidden_dim=1024,spectral_dim=N_BINS,voices=len(LABELS),pitches=PITCHES,dim=192,guard=18)
def make_net(mode,decoder='tcn'):
    must(mode in MODES,'unknown objective')
    must(decoder in DECODERS,'unknown decoder')
    if decoder=='conformer':
        from variants.conformer.decoder import ConformerChoirNet
        return ConformerChoirNet(**MODEL,jepa=(mode!='base'))
    return ChoirNet(**MODEL,jepa=(mode!='base'))

def sources():
    files=list(ROOT.glob('*.py'))+list((ROOT/'variants').rglob('*.py'))
    return {str(p.relative_to(ROOT)):checksum(p) for p in sorted(files)
            if not p.name.startswith('test_') and p.name!='deploy.py'}

@contextlib.contextmanager
def gpu():
    """Restrict only this project. The operator must inspect GPU processes before dispatch."""
    with (ROOT/'gpu.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        must(torch.cuda.is_available() and '5090' in torch.cuda.get_device_name(0),'expected an NVIDIA RTX 5090')
        free,total=torch.cuda.mem_get_info(0)
        must(free>=16*2**30,'insufficient free GPU memory')
        torch.cuda.set_per_process_memory_fraction(min(0.4,12*2**30/total),0)
        torch.cuda.reset_peak_memory_stats(0)
        yield torch.device('cuda:0')

def plan(jobs,seed,count):
    order=list(jobs); rng=random.Random(seed)
    while count:
        rng.shuffle(order)
        for j in order:
            yield j
            count-=1
            if not count: return

def batch(net,mode,hidden,spectral,target,job,item,device,weight):
    _,start,size,label=job
    labels,valid=render(item['notes'],start,size,item['valid'])
    valid=valid.to(device)
    labels={k:v.to(device=device,dtype=torch.float32) for k,v in labels.items()}
    if mode=='mixture': target=hidden
    if mode=='shifted':
        # Deterministic half-window circular shift within the unpadded region.
        n=max(1,round(target.shape[1]*size/(30*24000)))
        target=target.clone()
        target[:,:n]=torch.roll(target[:,:n],max(n//2,1),dims=1)
    voice=torch.tensor([PART[label]],device=device)
    pred=net(hidden,spectral,valid=valid,stem=target,stem_voice=voice)
    loss,terms=note_loss(pred,labels,valid=valid,jepa_weight=weight)
    must(torch.isfinite(loss).item(),'nonfinite loss')
    return loss,terms

def checkpoint(path,state):
    tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    with tmp.open('xb') as f: torch.save(state,f)
    os.replace(tmp,path)

def optimize(cfg,db,cache,items,jobs,folder,device,enc,initial=None):
    torch.manual_seed(cfg['seed'])
    net=make_net(cfg['mode'],cfg.get('decoder','tcn')).to(device).train()
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=.01)
    start=0
    if initial:
        old=torch.load(initial,map_location='cpu',weights_only=True)
        must(all(cfg[k]==old['config'][k] for k in cfg if k not in ('run','resume')),'resume config mismatch')
        net.load_state_dict(old['model']); opt.load_state_dict(old['optimizer']); start=old['step']
        must(start<cfg['steps'],'already finished')
    steps,acc=cfg['steps'],cfg['accum']
    it=plan(jobs,cfg['seed'],steps*acc)
    for _ in range(start*acc): next(it)
    t0=time.monotonic()
    with (folder/'steps.jsonl').open('x') as log:
        for i in range(start+1,steps+1):
            opt.zero_grad(set_to_none=True)
            terms={}; seen=[]
            for m in range(acc):
                job=next(it); item=items[job[0]]; seen.append(job[:2])
                h,s,target=features(db,cache,item,job,enc,device,cfg['mode'] in ('aligned','shifted'))
                # Shared dropout masks at each micro-step and an identical shuffle across arms.
                torch.manual_seed(cfg['seed']+(i-1)*acc+m)
                loss,part=batch(net,cfg['mode'],h,s,target,job,item,device,cfg['weight'])
                (loss/acc).backward()
                for name,value in part.items(): terms[name]=terms.get(name,0.)+float(value)/acc
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
            progress=i/steps
            warm=min(100,max(1,int(steps*.05)))
            lr=cfg['lr']*min(i/warm,1.)*(.1+.9*(1+math.cos(math.pi*progress))/2)
            for group in opt.param_groups: group['lr']=lr
            opt.step(); net.update_ema()
            report=dict(step=i,steps=steps,lr=lr,norm=float(norm),seconds=time.monotonic()-t0,
                        peak_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0.,
                        crops=seen,**terms)
            print(json.dumps(report,allow_nan=False),file=log,flush=True)
            if i==start+1 or i%20==0 or i==steps:
                print(json.dumps(report),flush=True)
                write_json(folder/'status.json',dict(state='running',**report))
            if i%200==0 or i==steps:
                checkpoint(folder/'latest.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),
                                                   step=i,config=cfg))
    write_json(folder/'status.json',dict(state='done',checkpoint=checksum(folder/'latest.pt'),**report))

def train(args):
    info=protocol()
    cfg=vars(args).copy()
    if args.decoder=='conformer':
        from variants.conformer.decoder import CONFIG
        cfg['conformer']=CONFIG.copy()
    must(0<args.steps<=100000 and 1<=args.accum<=16 and 0<args.lr<=.01 and 0<args.weight<1,
         'invalid hyperparameters')
    must(not args.limit or (1<=args.limit<=10 and args.steps<=20),'limited data only for smoke runs')
    db=ChoirArchive(ZIP,CSV)
    try:
        cache,items,jobs=get_index(db,info,args.limit)
        if not args.limit:
            must(len(items)>=.60*len(db.rows('train')),'inspect QA before proceeding')
        cfg.update(data=info,mert=REV,model=MODEL,code=sources(),torch=str(torch.__version__),
                   clips=len(jobs),songs=len(items),clip_sha=hashlib.sha256(json.dumps(jobs).encode()).hexdigest())
        initial=RUNS/safe_name(args.resume)/'latest.pt' if args.resume else None
        folder=RUNS/safe_name(args.run)
        with gpu() as device:
            folder.mkdir(parents=True,exist_ok=False)
            write_json(folder/'config.json',cfg)
            try: optimize(cfg,db,cache,items,jobs,folder,device,encoder(device),initial)
            except BaseException as ex:
                write_json(folder/'status.json',dict(state='failed',reason=type(ex).__name__))
                raise
    finally: db.close()

def audit_train():
    info=protocol()
    db=ChoirArchive(ZIP,CSV)
    try:
        cache,items,jobs=get_index(db,info)
        print(cache/'audit.json',len(items),len(jobs),flush=True)
    finally: db.close()

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=safe_name,required=True)
    p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--decoder',choices=DECODERS,default='tcn')
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--seed',type=int,default=6416)
    p.add_argument('--lr',type=float,default=.0005)
    p.add_argument('--weight',type=float,default=.05)
    p.add_argument('--accum',type=int,default=2)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--resume',type=safe_name)
    train(p.parse_args())
