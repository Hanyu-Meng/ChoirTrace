"""Paired MuScriptor adaptation. Run as python -B -m d2.train from project root."""
import argparse, hashlib, json, math, os, time
import torch
from train import checkpoint, gpu, plan, sources
from protocol import ROOT, ZIP, CSV, RUNS, protocol, read, must, safe_name, private
from frontend import REV, checksum, write_json, encoder
from dataset import ChoirArchive
from crops import get_index
from . import backbone, data
from .model import ChoralTranscriber, ARMS

WEIGHTS=ROOT/'muscriptor/model.safetensors'
CONTROLS=('aligned','mixture','shifted','anonymous','unmasked')


def check_weights():
    must(private(WEIGHTS.parent) and WEIGHTS.is_file() and not WEIGHTS.is_symlink()
         and WEIGHTS.stat().st_uid==os.getuid() and not WEIGHTS.stat().st_mode & 0o077,
         'private official weights required')
    receipt=WEIGHTS.parent/'receipt.json'
    must(receipt.is_file() and not receipt.is_symlink(),'missing official weight receipt')
    rec=read(receipt)
    must(rec==dict(name='MuScriptor/muscriptor-small',revision=backbone.REV,
                   sha256=backbone.SHA,bytes=411888600) and WEIGHTS.stat().st_size==411888600
         and checksum(WEIGHTS)==backbone.SHA,'official checkpoint mismatch')


def source_hashes():
    code=sources()
    for p in sorted((ROOT/'d2').glob('*.py')):
        if not p.name.startswith('test_'):
            code[str(p.relative_to(ROOT))]=checksum(p)
    return code


def parameters(net):
    return {k:p for k,p in net.named_parameters() if p.requires_grad}


def delta(net):
    return {k:p.detach().cpu().clone() for k,p in parameters(net).items()}


@torch.no_grad()
def apply_delta(net,state):
    trainable=parameters(net)
    must(set(state)==set(trainable),'delta keys differ')
    for k,p in trainable.items():
        x=state[k]
        must(x.shape==p.shape and x.dtype==p.dtype and torch.isfinite(x).all(),'bad delta '+k)
    for k,p in trainable.items(): p.copy_(state[k])


def build(cfg):
    torch.manual_seed(cfg['seed'])
    net=ChoralTranscriber(cfg['arm'],WEIGHTS,rank=cfg['rank'])
    must(net.lm.pretrained,'unverified initialization')
    return net


def restore(run,device):
    folder=RUNS/safe_name(run)
    must(private(folder),'untrusted run folder')
    info=protocol()
    cfg=read(folder/'config.json')
    status=read(folder/'status.json')
    must(cfg['run']==run and cfg['decoder']=='muscriptor-small' and cfg['arm'] in ARMS
         and cfg['data']==info and cfg['code']==source_hashes() and cfg['mert']==REV
         and cfg['muscriptor']==backbone.SHA,'code, model or protocol changed')
    must(not cfg['limit'] and not cfg['smoke'] and status['state']=='done'
         and status['step']==cfg['steps'],'incomplete or smoke run')
    path=folder/'latest.pt'
    must(path.resolve()==path and checksum(path)==status['checkpoint'],'untrusted checkpoint')
    check_weights()
    raw=torch.load(path,map_location='cpu',weights_only=True)
    must(raw['config']==cfg and raw['step']==cfg['steps'],'checkpoint metadata changed')
    net=build(cfg)
    apply_delta(net,raw['delta'])
    return net.to(device).eval(),cfg,status['checkpoint']


def settings(args):
    cfg=vars(args).copy()
    must(0<args.steps<=100000 and 1<=args.accum<=16 and 0<args.lr<=.01 and 0<args.weight<1,
         'invalid training settings')
    must(0<=args.seed<2**31,'invalid seed')
    must(not args.limit or (1<=args.limit<=10 and args.steps<=100),'limited pilot only')
    must(args.arm.endswith('2') or args.control=='aligned','control requires JEPA')
    mode=args.control if args.arm.endswith('2') else 'base'
    cfg.update(mode=mode,decoder='muscriptor-small',rank=8,mert=REV,muscriptor=backbone.SHA,
               smoke=bool(args.limit or args.steps<100),torch=str(torch.__version__),
               precision='bf16',code=source_hashes())
    return cfg


def optimize(net,cfg,folder,batches,device):
    net.train()
    params=list(parameters(net).values())
    opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=.01)
    steps,acc=cfg['steps'],cfg['accum']
    start=time.monotonic()
    with (folder/'steps.jsonl').open('x') as log:
        for i in range(1,steps+1):
            opt.zero_grad(set_to_none=True)
            terms={}; seen=[]; tokens=0
            for m in range(acc):
                job,inputs=next(batches)
                seen.append(job)
                tokens+=inputs[-1].numel()
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    loss,parts=net(*inputs,seed=cfg['seed']+(i-1)*acc+m,
                                   control=cfg['control'],weight=cfg['weight'])
                (loss/acc).backward()
                for k,v in parts.items(): terms[k]=terms.get(k,0.)+float(v)/acc
            grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            must(grad>0 and (terms['jepa']>0)==net.use_je,'inactive objective')
            warm=min(100,max(1,int(steps*.05)))
            progress=(i-warm)/max(1,steps-warm)
            lr=cfg['lr']*min(i/warm,1.)*(.1+.45*(1+math.cos(math.pi*max(progress,0.))))
            for g in opt.param_groups: g['lr']=lr
            opt.step()
            report=dict(step=i,steps=steps,lr=lr,norm=grad,seconds=time.monotonic()-start,
                        tokens=tokens,crops=seen,**terms,
                        peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0.)
            print(json.dumps(report,allow_nan=False),file=log,flush=True)
            if i==1 or i%20==0 or i==steps:
                print(json.dumps(report,allow_nan=False),flush=True)
                write_json(folder/'status.json',dict(state='running',**report))
            if i%200==0 or i==steps:
                state=delta(net)
                must(all(torch.isfinite(t).all() for t in state.values()),'nonfinite model state')
                checkpoint(folder/'latest.pt',dict(delta=state,optimizer=opt.state_dict(),step=i,config=cfg))
    return dict(state='done',checkpoint=checksum(folder/'latest.pt'),**report)


def train(args):
    info=protocol()
    lock=ROOT/'manifests/final/decision.json'
    must(not (lock.exists() or lock.is_symlink()),'training closed after selection')
    cfg=settings(args)
    check_weights()
    db=ChoirArchive(ZIP,CSV)
    try:
        cache,items,parent=get_index(db,info,args.limit)
        audit={}
        jobs=data.clips(items,parent,audit=audit)
        print(json.dumps(audit,allow_nan=False),flush=True)
        must(jobs and (args.limit or audit['songs']>=.60*len(db.rows('train'))),
             'insufficient fully annotated songs, inspect train QA')
        folder=RUNS/safe_name(args.run)
        cfg.update(data=info,clips=len(jobs),songs=audit['songs'],
                   clip_sha=hashlib.sha256(json.dumps(jobs).encode()).hexdigest())
        with gpu() as device:
            must(folder.resolve()==folder,'redirected run')
            folder.mkdir(mode=0o700,parents=True,exist_ok=False)
            try:
                net=build(cfg).to(device)
                cfg.update(trainable=sum(p.numel() for p in parameters(net).values()))
                write_json(folder/'config.json',cfg)
                write_json(folder/'audit.json',audit)
                enc=encoder(device)
                ordered=plan(jobs,args.seed,args.steps*args.accum)
                batches=((j,data.fetch(db,cache,items[j[0]],j,enc,device)) for j in ordered)
                status=optimize(net,cfg,folder,batches,device)
                must(protocol()==info and source_hashes()==cfg['code'],'data or code changed')
                write_json(folder/'status.json',status)
            except BaseException as exc:
                write_json(folder/'status.json',dict(state='failed',reason=type(exc).__name__))
                raise
    finally:
        db.close()


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=safe_name,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--control',choices=CONTROLS,default='aligned')
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--seed',type=int,default=6416)
    p.add_argument('--lr',type=float,default=.0002)
    p.add_argument('--weight',type=float,default=.05)
    p.add_argument('--accum',type=int,default=2)
    p.add_argument('--limit',type=int,default=0)
    return p


if __name__=='__main__':
    os.umask(0o077)
    train(parser().parse_args())

