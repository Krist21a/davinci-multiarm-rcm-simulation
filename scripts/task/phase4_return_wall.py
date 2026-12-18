"""Keep the transported left ray on the second stationary post-cut exposure."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_terminal_hold as terminal
from phase4_hold_adjacent import CHOICE,source,span,check
from phase4_second_session import hold

WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_hold_wall_worker.py'
WARM = hold.warm
OBSERVE = terminal.observe
K = np.array(source.worker.intrinsics(CHOICE),np.float32)


def ray(x):
    check(np.shape(x)==(3,) and np.isfinite(x).all() and 0.<x[2]<.30,'invalid depth')
    return K[2:]-K[:2]*np.asarray(x[:2])/x[2]


def replace(direct,previous,adjacent,samples,ids):
    """Recover one missing correspondence. No reanchoring or previous depth substitution."""
    check(len(ids)==len(set(ids))==3 and all(len(i)==64 for i in ids)
          and all(r['alignment']==CHOICE for r in (direct,previous,adjacent))
          and previous['facts']==direct['facts'] and previous['points']==direct['points'],
          'changed hold reference')
    now = direct['current']
    before = previous['current']
    old = before['measurement']
    check(now['measurement']['action']=='missing' and not now['measurement']['usable']
          and old==span(previous,before) and old['usable'] and old['pair']==[1,14]
          and terminal.no_pull(old['action'],old['e_out_mm'],old['MAD_out_mm'])
          and adjacent['current']['points']==now['points'] and
          source.sensor.visibility.inspect(adjacent['current'])['good'],'changed stationary pair')
    facts = now['facts']
    a,b = [np.array(v['facts']['xyz'],float) for v in (before,now)]
    check(a.shape==b.shape==(4,4,3) and np.isfinite([a,b]).all() and facts['by_column'][3]==0 and
          direct['filter']['agreement'][0]>=3 and facts['pairs']['1-14']==2,'not a one-point loss')
    rows = [i-4 for i in old['rows']]
    needs = [i for i in rows if b[i,0,2]==0. and b[i,2,2]>0.]
    check(len(needs)==1 and all(b[i,2,2]>0. for i in rows),'not a single missing outer depth')
    i = needs[0]
    chosen = [item for item in samples if item['row']==i+4]
    check(len(chosen)==1,'missing motion or repeated sample')
    item = chosen[0]
    point = item['xyz']
    check(item['on_wall'] and point is not None and 0.<item['centre_m']<.30
          and abs(point[2]-item['centre_m'])<=.003 and
          np.linalg.norm(ray(point)-item['pixel'])<=1.e-5,'wrong wall ray or missing depth')
    b[i,0] = point
    for col in (0,2):
        check(len({tuple(np.rint(ray(b[j,col]))) for j in rows})==len(rows)
              and all(np.linalg.norm(ray(b[j,col])-ray(a[j,col]))<=1. for j in rows),
              'duplicate or displaced ray')
    counts = list(facts['by_column'])
    counts[0] += 1
    updated = dict(facts,xyz=b.tolist(),lifted=facts['lifted']+1,by_column=counts,
                   on_sheet=facts['on_sheet']+int(not item['on_mask']),
                   pairs=dict(facts['pairs'],**{'1-14':3}))
    recovered = dict(now,facts=updated)
    measurement = span(direct,recovered)
    check(measurement['rows']==old['rows'] and len(rows)==3 and measurement['usable']
          and abs(measurement['e_out_mm']-old['e_out_mm'])<=.12,'inconsistent support')
    recovered['measurement'] = measurement
    source.sensor.visibility.inspect(recovered)
    proof = dict(ids=ids,original=now,previous=before,adjacent=adjacent['current'],
                 sample=item,rows=old['rows'])
    return dict(direct,current=recovered,wall=proof)


class Optical:
    """Expose extra measurements only to the registered second terminal observation."""
    def __init__(self,call):
        self.call = call

    def __call__(self,choice,frames):
        result = self.call(choice,frames)
        result.pop('wall_samples',None)
        return result

    def final(self,previous,denied):
        first = True
        def read(choice,frames):
            nonlocal first
            if not first:
                return self(choice,frames)
            first = False
            reply = self.call(choice,frames)
            samples = reply.pop('wall_samples',[])
            if not samples or reply['current']['measurement']['action']!='missing':
                return reply
            anchor,now = frames
            ids = [source.sensor.optics.fingerprint(p) for p in (anchor,previous,now)]
            prior = self(choice,(anchor,previous))
            adjacent = self(choice,(previous,now))
            try:
                return replace(reply,prior,adjacent,samples,ids)
            except ValueError as exc:
                # A failed direct check cannot be rescued by changing the reference ray.
                denied.append(dict(reply,wall_refusal=str(exc)))
                return reply
        return read


@contextmanager
def channel(python,worker):
    check(worker==hold.WORKER,'unknown support reader')
    with WARM(python,WORKER) as ask:
        yield Optical(ask)


def observe(tick):
    base = OBSERVE(tick)
    if tick==35:
        return base
    check(tick==36,'wrong passive tick')
    def measure(ask,reference,previous,arrays,eligible):
        check(eligible and previous is not None and reference is not None,'missing stationary image')
        denied = []
        anchor,now,event = base(ask.final(previous,denied),reference,previous,arrays,eligible)
        if denied:
            rejected = dict(ids=event['ids'],reply=denied[0],
                            timing=terminal.CLOCK.assess(False,event['timing']['ms']))
            event = terminal.passive(rejected,tick)
        return anchor,now,event
    return measure


@contextmanager
def development():
    with patch.object(hold,'warm',channel),patch.object(terminal,'observe',observe):
        yield
