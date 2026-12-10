"""Optical-only scale and certificate; fitting and grouped order statistics are offline."""
from dataclasses import dataclass, fields
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


@dataclass(frozen=True,slots=True)
class Optical:
    peak_left:float
    peak_right:float
    peak_apex:float
    entropy_left:float
    entropy_right:float
    entropy_apex:float
    cycle_median_px:float
    cycle_max_px:float
    plane_residual_mm:float
    plane_inlier_fraction:float
    aperture_area_px:float
    bank_contrast_mm:float
    lateral_px:float
    bilateral_count:int
    row10:bool


FEATURES=tuple(f.name for f in fields(Optical))+('consistent_secondary','secondary_gap_mm')


def vector(opt,secondary_gap=None):
    if type(opt) is not Optical:raise TypeError('closed optical feature schema required')
    x=np.array([getattr(opt,n) for n in FEATURES[:-2]]+[secondary_gap is not None,secondary_gap or 0.],dtype=float)
    if not np.isfinite(x).all() or secondary_gap is not None and not 0<=secondary_gap<=.80:raise ValueError('invalid optical features')
    return x


def fit_scale(x,residual):
    x=np.asarray(x,float);y=np.asarray(residual,float)
    if x.shape!=(len(y),len(FEATURES)) or not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all() or (y<0).any():
        raise ValueError('no valid OOF training population')
    mean=x.mean(0);std=x.std(0);std[std<1e-8]=1.
    design=np.column_stack(((x-mean)/std,np.ones(len(x))))
    def fun(w):
        z=design@w;u=.05+np.logaddexp(0,z)
        a=(y/u)**2;loss=np.mean(np.log(u)+a*.5)+.001*(w[:-1]@w[:-1])
        grad=design.T@((1-a)*expit(z)/u)/len(y);grad[:-1]+=.002*w[:-1]
        return float(loss),grad
    res=minimize(fun,np.zeros(design.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':1500,'ftol':1e-12})
    if not res.success or not np.isfinite(res.fun):raise ValueError(res.message)
    return dict(features=FEATURES,mean=mean.tolist(),std=std.tolist(),weights=res.x.tolist(),n=len(y),loss=res.fun)


def scale(head,x):
    if tuple(head['features'])!=FEATURES:raise ValueError('scale schema mismatch')
    w=np.asarray(head['weights']);z=((np.asarray(x)-head['mean'])/head['std'])@w[:-1]+w[-1]
    return float(.05+np.logaddexp(0,z))


def order(scores):
    s=sorted(scores);n=len(s);k=(95*(n+1)+99)//100
    if not all(math.isfinite(x) and x>=0 for x in s):raise ValueError('nonfinite order statistic')
    return dict(n=n,k=k,q=s[k-1] if 1<=k<=n else None)


def certificate(lo,hi,aperture,row10):
    if not aperture or not math.isfinite(lo) or not math.isfinite(hi) or hi<lo:return 'UNKNOWN'
    if row10 and hi-lo<=.50 and lo>8.5 and hi<10.5:return 'TARGET_CERT'
    if hi<9:return 'BELOW_CERT'
    return 'UNKNOWN'


def observation(primary,secondary=None):
    """An intact categorical observation is comparable, not a numeric calibration window."""
    def value(r):
        if r is None:return None
        return 0. if r['uncut'] else r['mm']
    a,b=value(primary),value(secondary)
    delta=None if a is None or b is None else abs(a-b)
    if delta is not None and delta>.80:return dict(reason='dual_view_conflict',status='UNKNOWN',mm=None,phi=None)
    if primary['uncut']:return dict(reason='intact_bilateral',status='UNCUT',mm=None,phi=None)
    if a is None:return dict(reason=primary['reason'],status='UNKNOWN',mm=None,phi=None)
    return dict(reason=None,status='MEASURED',mm=a,phi=vector(primary['optical'],delta).tolist())


def issue(obs,head,q,constant=False):
    if obs['mm'] is None:return dict(status=obs['status'],interval=None,u=None,reason=obs['reason'])
    u=1. if constant else scale(head,obs['phi'])
    if q is None or not math.isfinite(q) or q<0:raise ValueError('no valid frozen quantile')
    lo,hi=obs['mm']-q*u,obs['mm']+q*u
    return dict(status=certificate(lo,hi,True,bool(obs['phi'][FEATURES.index('row10')])),interval=[lo,hi],u=u,reason=None)
