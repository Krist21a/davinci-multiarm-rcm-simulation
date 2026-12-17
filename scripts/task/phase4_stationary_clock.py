"""Functional development on stepped P1 simulations. No motion or qualification interface."""
from math import isfinite

import numpy as np

import phase4_first_open as original
from phase4_first_open import bind,check

LIMIT_MS = 200.


def elapsed(ms):
    check(type(ms) in (int,float) and isfinite(ms) and ms>0.,'missing or malformed timer')
    return ms


def assess(ok,ms):
    """Evaluate both bits on exactly the same sample. Never clamp or rewrite elapsed time."""
    check(type(ok) is bool,'missing functional verdict')
    timely = elapsed(ms)<=LIMIT_MS
    return dict(functional=ok,ms=ms,timely_200_ms=timely,strict=ok and timely)


def geometry(decision,ms):
    """The two independent spatial predicates from the stationary open interlock."""
    return assess(bool(decision is not None and 0.<=decision['encoder_mm']<=.4
                       and 0.<=decision['entrance_mm']<=.4),ms)


def observation(row,tag,ticket,sensor,q,jaws,stamp,steps,guard):
    """Consume only an already evaluated optical decision, at its original simulated instant.

    The caller supplies independent readbacks after exposure. A late answer can be used for
    functional diagnostics only when the simulated world has stayed at this exact snapshot.
    No construction of a decision is permitted here.
    """
    check(tag in ('open','advanced'),'not a stationary open observation')
    serial,expected = (9,180) if tag=='open' else (10,195)
    shot,call = row['shutter'],row['call']
    result = call['result']
    parts = row['parts_ns']
    check(len(parts)==6 and all(type(p) is int and p>0 for p in parts)
          and elapsed(row['ms'])==sum(parts)*1.e-6 and elapsed(call['ms'])<=parts[3]*1.e-6
          and call['late'] is (call['ms']>LIMIT_MS),'inconsistent measurement clock')
    check(steps==row['steps']==expected and shot['serial']==serial and shot['sensor']==sensor
          and isfinite(stamp) and stamp==shot['stamp']==row['stamp']
          and abs(stamp-ticket['stamp']-.05*(steps-177))<1.e-7
          and ticket['steps']==177 and ticket['serial']==8
          and np.array_equal(q,row['q']) and np.shape(q)==(6,) and np.isfinite(q).all()
          and np.array_equal(jaws,row['jaws']) and np.shape(jaws)==(2,)
          and np.allclose(jaws,.5,atol=1.e-6,rtol=0.),'stale or moving frame')
    seen = ticket['exposures']+ticket['review']
    check(len(seen)==len(set(seen))==10 and all(bind.digest(d) for d in seen)
          and bind.digest(row['digest']) and row['digest']==result['digest'] and row['digest'] not in seen,
          'reused or unbound frame')
    check(len(guard['work'])==1 and guard['ordinary']['stamp']==stamp==guard['work'][0]['stamp']
          and guard['ordinary']['digest']==guard['work'][0]['digest'],'changed support guard')
    status = geometry(row['decision'],row['ms'])
    observed = bool(result['jaw']=='open' and result['bound'] is True and result.get('observed') is True
                    and 10<=result['width']<=21 and result['samples']>=220)
    return assess(observed and status['functional'],row['ms'])
