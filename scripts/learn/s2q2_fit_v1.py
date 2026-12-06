"""CPU FP32 partial-state veto heads on frozen optical descriptors."""
import numpy as np


NAMES=('single','temporal')
DIMS=(576,1536)
STEPS=160


def sigmoid(x):
    t=np.exp(-np.abs(x))
    return np.where(x>=0,1/(1+t),t/(1+t))


def normalized(x,model):
    return np.clip((x-model['mean'])/model['scale'],-6,6)


def logits(a,m):
    return np.tanh(normalized(a,m)@m['w']+m['b'])@m['v']+m['c']


def fit(x,records,index):
    assert x.dtype==np.float32 and x.shape==(len(records),DIMS[index])
    partial=[];clean=[];pairs=[]
    by={}
    for i,r in enumerate(records):by.setdefault(r['pair'],{})[r['class']]=i
    assert len(by)*2==len(records)
    for pair,ids in sorted(by.items()):
        pi,ci=ids['partial'],ids['clean']
        if np.isfinite(x[[pi,ci]]).all():
            partial.append(pi);clean.append(ci);pairs.append(pair)
    if len(pairs)<2:return {},pairs,[]
    n=len(pairs);a=x[partial+clean]
    strata=[(records[i]['row'],records[i]['band_id']) for i in partial]
    rw={5:1,7:1,9:2}
    active={r:{b for row,b in strata if row==r} for r in rw if any(row==r for row,_ in strata)}
    weights=np.array([rw[r]/(sum(rw[k] for k in active)*len(active[r])*strata.count((r,b))) for r,b in strata],np.float32)
    assert abs(weights.sum()-1)<1e-5
    rng=np.random.default_rng(42131+index);dim=a.shape[1]
    m=dict(mean=a.mean(0),scale=a.std(0).clip(.05,None),
           w=rng.standard_normal((dim,32),dtype=np.float32)*np.float32(np.sqrt(1/dim)),
           b=np.zeros(32,np.float32),v=rng.standard_normal(32,dtype=np.float32)*np.float32(1/np.sqrt(32)),
           c=np.zeros(1,np.float32))
    a=normalized(a,m);mom={k:np.zeros_like(m[k]) for k in ('w','b','v','c')};vel={k:p.copy() for k,p in mom.items()}
    loss=[]
    for step in range(1,STEPS+1):
        h=np.tanh(a@m['w']+m['b']);z=h@m['v']+m['c']
        u,v=z[:n],z[n:]
        rank=np.float32(.25)*weights*sigmoid(v-u)
        dz=np.concatenate((.5*weights*(sigmoid(u)-1)-rank,.5*weights*sigmoid(v)+rank))
        dh=dz[:,None]*m['v']*(1-h*h)
        g=dict(w=a.T@dh+.001*m['w'],b=dh.sum(0),v=h.T@dz+.001*m['v'],c=dz.sum(keepdims=True))
        if step in (1,STEPS):
            loss.append(float(weights@(.5*(np.logaddexp(0,-u)+np.logaddexp(0,v))+.25*np.logaddexp(0,v-u))+
                              .0005*((m['w']**2).sum()+(m['v']**2).sum())))
        for k,grad in g.items():
            assert grad.dtype==np.float32 and np.isfinite(grad).all()
            mom[k]*=.9;mom[k]+=.1*grad;vel[k]*=.999;vel[k]+=.001*grad*grad
            m[k]-=.003*(mom[k]/(1-.9**step))/(np.sqrt(vel[k]/(1-.999**step))+1e-8)
    assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in m.values())
    return m,pairs,loss


def classify(prob,threshold):
    if prob is None or threshold is None:return 'unknown'
    assert np.isfinite(prob) and np.isfinite(threshold) and 0<=prob<=1 and 0<=threshold<=1
    return 'partial' if prob>=threshold else 'clean'


def target_allowed(action,lo,hi,prob,threshold):
    """Veto-only offline composition. No actuator or certificate is created here."""
    return bool(action=='TARGET_CERT' and lo is not None and hi is not None and
                8.5<lo<=hi<10.5 and hi-lo<=.50 and classify(prob,threshold)=='clean')
