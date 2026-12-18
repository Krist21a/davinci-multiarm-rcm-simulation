"""Apply one preselected centring and heading before the third move. No post-hoc recentering."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_cross_live as previous
import phase4_third_fit as fit
from phase4_cross_live import visible
from phase4_chain_direction import tags,path,check,adjustment

MODE = 'direction'
KEYS = tags(2)[:2]


def observation(d,station,model):
    c = d['cycles']['2']
    obs = path.pair([c['images'][k] for k in KEYS],[d[k] for k in KEYS],station,model,'near')
    ref = adjustment.reference.reference(d['observations']['settled'],station)
    return obs,ref


def near(d,n,station,model,limits,protocol,settings):
    baseline = previous.near(d,n,station,model,limits,protocol,settings)
    if n!=2:
        return baseline
    obs,ref = observation(d,station,model)
    candidate = baseline['candidates'][-1]
    proposal = fit.fit(candidate,obs,ref,model,limits,settings,MODE)
    check(proposal['loss_mm']==0. and proposal['sources'][1:]==baseline['digests'] and
          proposal['start_q']!=candidate['start_q'] and proposal['hypothetical_q']!=candidate['hypothetical_q'],
          'inactive or unbound third plan')
    return dict(baseline,goal_q=proposal['start_q'],travel_mm=proposal['closed_mm'],
                min_clearance_mm=proposal['clearance_mm'],candidates=[baseline['candidates'][0],proposal])


def staged(d,n,station,model,limits,mode):
    check(n==2 and mode=='registered','unknown placement')
    cycle = d['cycles']['2']
    c = cycle['near']['candidates'][-1]
    obs,ref = observation(d,station,model)
    check(c['fitted']==MODE and c['sources']==[ref['digest'],*[o['digest'] for o in obs]]
          and c['loss_mm']==0.,'different proposal')
    q,end = [np.asarray(c[k]) for k in ('start_q','hypothetical_q')]
    verification = fit.margins(obs,ref,model,limits,q,end)
    check(all(c[k]==v for k,v in verification.items()),'different pre-move margin')
    # The caller binds the six-frame wall heading. This executes the original
    # final checks on the actual new pair with the already centred endpoint.
    proof = visible.local.prepare(d,2,station,model,limits)
    check(proof['end_q']==c['hypothetical_q'] and proof['ids'][:2]==c['sources'][1:]
          and proof['ids'][2:4]==[d[k]['digest'] for k in tags(2)[2:4]],'changed staged plan')
    return dict(proof,placement=dict(mode=MODE,sources=c['sources'],staged=proof['ids'][2:4],
                                    margin=verification))


@contextmanager
def development():
    with patch.object(visible,'near',near),patch.object(visible.centre,'prepare',staged):
        yield
