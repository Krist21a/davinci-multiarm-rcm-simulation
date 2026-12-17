"""Use a common visual basis for the next bounded stroke, retaining the two raw pose vetoes."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_chain_control as chain
import phase4_chain_session as session
import phase4_occluded_support as supplement
from phase4_chain_control import control,path,check,adjustment

CLOSED = control.policy.closed_start
PREPARE = control.prepare
SINGLE = adjustment.restage.single
NEAR = chain.near
PROJECT = path.projection


def proposal(uncut,frames,rows,station,model,limits,protocol,settings):
    """Average the two tip-relative displacements. Choose a feasible observed axis."""
    ref = adjustment.reference.reference(uncut,station)
    a,b = path.pair(frames,rows,station,model,'near')
    check(ref['stamp']<rows[0]['stamp'] and ref['sensor']==rows[0]['shutter']['sensor']
          and ref['digest'] not in (a['digest'],b['digest']),'changed or repeated reference')
    views = (a,b,dict(u=ref['axes'][0],v=ref['axes'][1]))
    tip = model.pose(b['q'])[:,3]
    relative = {k:tip+.5*((a[k]-a['tip'])+(b[k]-b['tip'])) for k in ('target','front')}
    feasible = []
    for index,view in enumerate(views):
        u,v = view['u'],view['v']
        centre = dict(b,**relative,tip=tip,u=u,v=v,pitch=.5*(a['pitch']+b['pitch']))
        try:
            candidate = PROJECT(centre,model,limits,protocol,settings)
            start,end = [np.asarray(candidate[k]) for k in ('start_q','hypothetical_q')]
            path.common_start((a,b),model,limits,start,.40)
            initial,terminal = model.pose(start),model.pose(end)
            checks = [adjustment.orientation(dict(axes=[o['u'],o['v']]),z['front'],model,initial,terminal)
                      for o in views for z in (a,b)]
            if not all(item['ok'] for item in checks):
                continue
            worst = max(angle['hinge_deg'] for item in checks for angle in item['angles'])
            feasible.append(dict(candidate,basis=index,maximum_hinge_deg=worst,
                                 sources=[ref['digest'],a['digest'],b['digest']]))
        except ValueError:
            continue
    check(feasible,'no feasible shared blade direction')
    return min(feasible,key=lambda item:item['maximum_hinge_deg'])


def closed(uncut,plan,frames,rows,station,model,limits,protocol,settings):
    """Retain the original first candidate as a diagnostic and the common one as the proposal."""
    choice = proposal(uncut,frames,rows,station,model,limits,protocol,settings)

    def single(frame,row,*args):
        if row['digest']==rows[0]['digest']:
            return SINGLE(frame,row,*args)
        check(frame==frames[1] and row==rows[1],'unbound common proposal')
        return choice

    with patch.object(adjustment.restage,'single',single):
        result = CLOSED(uncut,plan,frames,rows,station,model,limits,protocol,settings)
    return dict(result,choice=choice)


def prepare(d,station,model,limits,protocol,settings):
    def staged(frame,row,*args):
        check(row==d['next_confirm'] and frame==d['landmarks']['next_confirm'],'wrong staged frame')
        return d['continuation']['evidence']['choice']
    with patch.object(adjustment.restage,'single',staged):
        return PREPARE(d,station,model,limits,protocol,settings)


def near(d,n,station,model,limits,protocol,settings):
    keys = chain.tags(n)[:2]
    records = d['cycles'][str(n)]
    choice = proposal(d['observations']['settled'],[records['images'][k] for k in keys],
                      [d[k] for k in keys],station,model,limits,protocol,settings)

    def project(o,*args):
        if o['digest']==choice['sources'][1]:
            return PROJECT(o,*args)
        check(o['digest']==choice['sources'][2],'unexpected continuation')
        return choice
    with patch.object(path,'projection',project):
        return NEAR(d,n,station,model,limits,protocol,settings)


@contextmanager
def development():
    with (patch.object(control.policy,'closed_start',closed),patch.object(control,'prepare',prepare),
          patch.object(chain,'near',near)):
        yield


class Trial(session.Trial):
    def observe_chain(self,n,i,model):
        # The first two cuts keep the original support algorithm. The additional measurement is
        # available only on new frames after the second accepted closed return.
        with patch.object(session.tracked.bridge,'read',supplement.read):
            return super().observe_chain(n,i,model)


def worker(out,lua,port,jobs):
    with development(),patch.object(session,'Trial',Trial):
        return session.worker(out,lua,port,jobs)


script,seal,MODE = session.script,session.seal,session.MODE
