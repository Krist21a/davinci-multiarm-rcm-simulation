"""Late WORK sensing and third-stroke centring in a dedicated markerless simulation."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_chain_centring as centre
from phase4_chain_centring import local,chain,check,control
from phase4_chain_direction import session,current,direction_error,script,seal,MODE
import phase4_visible_rim as rim


def estimate(plan,views,reference):
    """Two parked and two or four near images refer to one observed slit, never a later cut."""
    check(len(views) in (2,4) and len(plan['views'])==len(plan['digests'])==2
          and all(view['prefix']==plan['prefix'] for view in views)
          and len(set(plan['digests']+[v['digest'] for v in views]+[reference['digest']]))==3+len(views),
          'incomplete or changed measurement')
    parked = [{k:np.asarray(view[k]) for k in ('u','v')} for view in plan['views']]
    sources = parked+list(views)
    axes = control.consensus(sources)
    def delta(a,b):
        return max(direction_error(u,v) for u,v in zip(a[:2],b[:2],strict=True))
    measured = [[o['u'],o['v']] for o in sources]
    residual = [delta(x,axes) for x in measured]
    drift = delta(axes,reference['axes'])
    spread = max(delta(a,b) for a in measured for b in measured)
    check(drift<=2. and spread<=2. and max(residual)<=2.,'inconsistent observed material direction')
    return axes,dict(residual_deg=residual[2:],raw_deg=[delta(x,reference['axes']) for x in measured[2:]],
                     parked_deg=residual[:2],drift_deg=drift,spread_deg=spread)


@contextmanager
def measured(d,n):
    plan = d['cycles'][str(n)]['approach']
    with patch.object(local,'estimate',lambda views,ref:estimate(plan,views,ref)):
        yield


def near(d,n,*args):
    with measured(d,n):
        return local.near(d,n,*args)


def prepare(d,n,*args):
    with measured(d,n):
        if n==2:
            return centre.prepare(d,n,*args,'registered')
        return local.prepare(d,n,*args)


@contextmanager
def development():
    with patch.multiple(chain,near=near,prepare=prepare):
        yield


class Trial(current.Trial):
    def observe_chain(self,n,i,model):
        with patch.object(self,'chart_eye',self.late_eye):
            return super().observe_chain(n,i,model)


def worker(out,lua,port,jobs):
    with (current.development(),development(),rim.channel(*session.first.archive.constants()) as eye,
          patch.object(Trial,'late_eye',eye,create=True),patch.object(session,'Trial',Trial)):
        return session.worker(out,lua,port,jobs)
