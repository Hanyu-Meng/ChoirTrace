"""CT-Score v2. Joint meter and pulse level on predicted events only.

Every candidate has its own bar capacity, printed beat, tempo and pickup.
The pulse finder and final note quantization stay identical to v1. Independent
bar and quarter votes separate equal-bar-length alternative notations.
"""
import math
from collections import Counter
import numpy as np
from score_decode import _tempo, _family, _bar_grid
from score_xml_v2 import METERS, DIV

RATES = (.5, 1., 2.)
OPTIONS = [(m, r) for r in RATES for m in METERS]


def width(meter):
    n,d = map(int,meter.split('/'))
    return n*4//d


def prepare(notes):
    events=[]; low=0
    for f,p,a,b in notes:
        f=_family(f)
        if not (0<=float(p)<=127 and float(p).is_integer() and 0<=a<b and math.isfinite(b)):
            raise ValueError("bad event")
        if p<12:
            low+=1
        else:
            events.append((a,b,f,int(p)))
    events.sort()
    if not events:
        return None,low
    origin=events[0][0]
    on=np.array([a-origin for a,b,f,p in events])
    off=np.array([b-origin for a,b,f,p in events])
    bass=np.array([f=='B' for a,b,f,p in events])
    weight=(1.+.2*bass)*(.5+.5*np.minimum(1.,(off-on)/.5))
    pulse,strength=_tempo(on,weight)
    return (events,on,off,bass,weight,pulse,strength),low


def snapped(on,off,weight,qpm):
    rate=DIV*qpm/60
    z=np.average(np.exp(2j*math.pi*on*rate), weights=weight)
    phase=float(np.angle(z)/(2*math.pi)) if abs(z)>.2 else 0.
    start=np.maximum(0,np.floor(on*rate-phase+.5)).astype(np.int64)
    start[on==0]=0
    stop=np.maximum(start+1,np.floor(off*rate-phase+.5).astype(np.int64))
    return start,stop


def _phase(start,stop,weights,bass,period,old):
    """Account for duration, bass and simultaneous attacks. Phase is in ticks."""
    accent=weights*(1+.25*bass)*np.sqrt(np.clip(stop-start,1,16))
    level=np.bincount(start,weights=accent)
    # Slight extra vote for coordinated attacks, saturating spurious piles.
    level=np.minimum(level,12)**1.12
    offsets=np.arange(len(level))%period
    bins=np.bincount(offsets,weights=level,minlength=period)
    bins=bins/max(1e-8,bins.sum())
    contrast=(bins-1/period)/(bins+1/period)
    # An initial partial bar needs repeated evidence. Avoid tiny artifacts at 10 ms.
    ends=np.arange(period)-int(stop.max())
    final=np.minimum(ends%period,(-ends)%period)
    rank=contrast+.09*(final<=1)+.06*(np.arange(period)%DIV==0)
    rank[0]+=.24
    if old and old<period:
        rank[old]+=.12
    rank[1::2]-=.20
    pos=int(rank.argmax())
    if int(stop.max())<period*3 or contrast[pos]<.22:
        pos=0
    return pos,[contrast[0],contrast.max(),bins[0],bins.max(),bins[period//2],
                bins[pos],final[0]/period,final[pos]/period, int(pos==0)]


def candidates(notes):
    state,low=prepare(notes)
    if state is None:
        return None
    events,on,off,bass,w,pulse,strength=state
    prepared={}; features=[]; choices=[]
    for rate in RATES:
        qpm=pulse*rate
        st,en=snapped(on,off,w,qpm)
        q=on*qpm/60
        dq=(off-on)*qpm/60
        dur=(en-st)/DIV
        h=lambda a: np.mean(a)
        raw=np.minimum(dq,8.)
        old_len,old_pick=_bar_grid(st,w)
        rhythm=[pulse,qpm,rate,strength,len(q),len(q)/max(1,q[-1]),np.median(raw),
                np.mean(raw),np.quantile(raw,.80),np.quantile(raw,.25),
                np.median(np.clip((off-on),0,8)),old_len]
        rhythm.extend(h(dur==x) for x in (.25,.5,.75,1,1.5,2,3,4,6,8))
        for unit in (.25,.5,1.,2.,4.):
            rhythm.extend((h(st%(DIV*unit)==0),h((en-st)%(DIV*unit)==0),
                           abs(np.average(np.exp(2j*np.pi*q/unit),weights=w))))
        prepared[rate]=(st,en)
        for meter in METERS:
            n,d=map(int,meter.split('/'))
            L=width(meter); W=DIV*L; beat=4/d
            pickup,shape=_phase(st,en,w,bass,W,old_pick*DIV if L==old_len else 0)
            # Periodicity, strong beats and non-tied endings. No audio/score metadata.
            z=np.exp(2j*np.pi*q/L)
            signed=np.average(z,weights=w)
            loc=(st-pickup)%W
            first=loc==0
            bar=[n,d,L,beat,qpm/beat,qpm/L,np.log2(qpm/beat/85)**2,
                 np.median(raw)/beat,raw.mean()/L,len(q)*L/max(q[-1],1),
                 abs(signed),signed.real,abs(np.average(z,weights=w*(.01+bass))),
                 h(first),h((en-pickup)%W==0),h(loc%(DIV*beat)==0),
                 h((en-st)%(DIV*beat)==0),h((en-st+loc)>W),
                 h((en-st)==W),h((en-st)==W/2),h((en-st)==DIV*beat),
                 np.max(dur[-min(len(dur),5):])/L,
                 np.sum(first*bass)/max(1,bass.sum()),h((dur>=2)*first),
                 float(old_len==L),float(L==4),float(d==2)]
            features.append(rhythm+bar+shape)
            choices.append((meter,rate,pickup))
    return dict(events=events,low=low,pulse=pulse,strength=strength,prepared=prepared,
                x=np.asarray(features,dtype=np.float32),choices=choices)


def decode(item,index):
    if item is None:
        return dict(notes=[],bars=[0.],meter="4/4",bpm=96.,pickup_quarters=0)
    m,r,pickup=item['choices'][int(index)]
    start,stop=item['prepared'][r]
    ticks=DIV*width(m)
    bars=[0.]+[x/DIV for x in range(pickup or ticks,int(stop.max()),ticks)]
    notes=[(f,p,int(a)/DIV,int(b-a)/DIV)
           for (_,_,f,p),a,b in zip(item['events'],start,stop)]
    notes.sort(key=lambda e:(e[2],e[0],e[1],e[3]))
    return dict(notes=notes,meter=m,bars=bars,bpm=item['pulse']*r,
                pickup_quarters=pickup/DIV,low_pitch_dropped=item['low'],
                pulse=item['pulse'],rate=r,pulse_strength=item['strength'])


def noisy(notes,rng,level):
    """Fixed training-only perturbations for jitter, voice swaps and missing notes."""
    if not level:
        return notes
    answer=[]
    for f,p,a,b in notes:
        if rng.random()<.16*level: continue
        t=max(0.,round((a+rng.normal(.015,.025*level))*100)/100)
        u=max(t+.02,round((b+rng.normal(-.025,.045*level))*100)/100)
        answer.append((rng.choice(list('SATB')) if rng.random()<.12*level else f,p,t,u))
        if rng.random()<.07*level:
            a2=max(0.,t+rng.normal(0,.18))
            answer.append((f,p,a2,a2+rng.uniform(.07,1.3)))
    return answer or notes


def train(examples):
    """Shallow tree votes calibrate 18 fixed rules using synthetic training MIDI.
    Split by work before any fold-level choice. No training performance is a
    measurement on inferred audio notes. Only numeric tree tables are saved.
    """
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import GroupKFold
    rng=np.random.default_rng(6416)
    X=[]; Y=[]; groups=[]; bars=[]; qtrue=[]; counts=Counter()
    for row in examples:
        counts[row['meter']]+=1
        for noise in (0.,.65,1.,1.3):
            obs=candidates(noisy(row['notes'],rng,noise))
            root=obs['pulse']
            r=min(RATES,key=lambda x:abs(math.log2(root*x/row['qpm'])))
            Y.append(OPTIONS.index((row['meter'],r)))
            X.append(obs['x']); groups.append(row['work'])
            bars.append(len(row['bars']))
            qtrue.append(row['qpm']/root)
    X=np.asarray(X); Y=np.array(Y); bars=np.array(bars)
    assert set(counts)==set(METERS) and np.isfinite(X).all()
    def fit(ix):
        clf=ExtraTreesClassifier(n_estimators=128,max_depth=13,min_samples_leaf=4,
                                 max_features=.6,random_state=6416,n_jobs=1)
        labels=(Y[ix,None]==np.arange(len(OPTIONS))).reshape(-1)
        return clf.fit(X[ix].reshape(-1,X.shape[-1]),labels)
    prob=np.zeros(X.shape[:2])
    for ix,hold in GroupKFold(n_splits=4).split(X,Y,groups):
        model=fit(ix)
        prob[hold]=model.predict_proba(X[hold].reshape(-1,X.shape[-1]))[:,1].reshape(-1,len(OPTIONS))
    results=[]
    for prior in (0.,.10,.25,.50):
        answer=choose(prob,prior)
        right=np.array([OPTIONS[v][0]==OPTIONS[t][0] for v,t in zip(answer,Y)])
        rate_ok=np.array([OPTIONS[v][1]==OPTIONS[t][1] for v,t in zip(answer,Y)])
        # The relative bar duration determines time-domain downbeat spacing.
        correct_period=np.array([width(OPTIONS[v][0])/OPTIONS[v][1]==width(OPTIONS[t][0])/OPTIONS[t][1] for v,t in zip(answer,Y)])
        score=.5*right.mean()+.3*correct_period.mean()+.2*rate_ok.mean()
        results.append(dict(prior=prior,score=float(score),meter=float(right.mean()),
                            bar_period=float(correct_period.mean()),pulse=float(rate_ok.mean())))
    prior=max(results,key=lambda z:z['score'])['prior']
    forest=fit(np.arange(len(X)))
    tables={}
    for i,t in enumerate(forest.estimators_):
        a=t.tree_; v=a.value[:,0,:]
        tables[str(i)]=np.column_stack([a.children_left,a.children_right,a.feature,
                                        a.threshold,v[:,1]/v.sum(axis=1)])
    saved=dict(prior=prior,rows=len(Y),works=len(set(groups)),meters=dict(counts),
               folds=4,variants=4,cv=results,trees=len(tables),features=X.shape[-1],
               qpm_outside_octaves=int(sum(min(abs(math.log2(q/r)) for r in RATES)>.10 for q in qtrue)))
    assert np.allclose(vote(tables,X[:3].reshape(-1,X.shape[-1])),
                       forest.predict_proba(X[:3].reshape(-1,X.shape[-1]))[:,1])
    return saved,tables


def vote(tables,X):
    out=np.zeros(len(X))
    for t in tables.values():
        at=np.zeros(len(X),dtype=int)
        for _ in range(16):
            active=np.flatnonzero(t[at,0]>=0)
            if not len(active):break
            node=t[at[active]]
            left=X[active,node[:,2].astype(int)]<=node[:,3]
            at[active]=np.where(left,node[:,0],node[:,1]).astype(int)
        if np.any(t[at,0]>=0):raise ValueError('unexpected tree depth')
        out+=t[at,4]
    return out/len(tables)


def choose(prob,prior):
    """Regularize octave switches. Half/double remain reachable for every meter."""
    return np.argmax(prob*np.array([1 if r==1 else math.exp(-prior) for m,r in OPTIONS]),axis=-1)
