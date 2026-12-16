"""One-use, stationary opening interlock for the disposable P1 simulation."""
from copy import deepcopy

import numpy as np

import phase4_entry_bind as bind
from phase4_first_reserve import ORDER,STEPS,ADJUSTED,check,geo

PREFIX = ORDER[:8]
AT_OPEN = STEPS[7]+3


def reference(pair):
    check(pair['token']==[0,4] and pair['wide']['action']==pair['narrow']['result']['decision']=='UNCUT'
          and pair['stamp']==pair['work']['stamp'] and len(pair['acquisition_ms'])==2
          and all(0.<t<=200. for t in (*pair['acquisition_ms'],pair['processing_ms'])),
          'unverified reference')
    return deepcopy({k:pair[k] for k in ('token','work','stamp','sensor','pose','wide','narrow',
                                        'wide_hash','narrow_hash','acquisition_ms','processing_ms')})


def proposal(pair,records,stamp,q):
    check(list(records)==list(PREFIX) and pair['accepted'] is True and pair['committed'] is True
          and pair['work']==bind.credential({k:records[k] for k in PREFIX[:3]})
          and records['settled']['stamp']==stamp and len(pair['guards'])==6,'uncommitted or stale')
    seen = {pair['wide_hash'],pair['narrow_hash']}
    q = geo.array(q,(6,))
    for i,(tag,row) in enumerate(records.items()):
        obs = row['call']['result']
        shot = row['shutter']
        check(row['steps']==STEPS[i] and abs(stamp-row['stamp']-.05*(STEPS[7]-STEPS[i]))<1.e-7
              and row['consumed'] is True and row['call']['late'] is False and 0.<row['call']['ms']<=row['ms']<=200.
              and shot['stamp']==row['stamp'] and shot['serial']==i+1 and shot['sensor']==pair['sensor']
              and obs['jaw']=='closed' and obs['bound'] is True and obs['observed'] is True
              and np.allclose(geo.array(row['jaws'],(2,)),0.,rtol=0.,atol=1.e-6)
              and bind.digest(row['digest']) and obs['digest']==row['digest'] and row['digest'] not in seen,
              'missing or stale closed exposure')
        seen.add(row['digest'])
        if tag in ADJUSTED:
            dec = row['decision']
            step = dec['projection']
            check(np.array_equal(q,row['q']) and np.array_equal(q,step['start_q'])
                  and step['closed_mm']==0. and .2<=step['travel_mm']<=3. and 0.<=step['loss_mm']<=.15
                  and 0.<=dec['change_mm']<=.05 and dec['encoder']['ok'] and dec['optical']['ok']
                  and dec['fk_angles']['admissible'] and dec['image_angles']['admissible']
                  and max(dec['encoder_gap_mm'],dec['visual_gap_mm'])<=.4,
                  'unsettled first proposal')
    return dict(stamp=stamp,steps=STEPS[7],q=q.tolist(),serial=len(records),
                exposures=[r['digest'] for r in records.values()],review=[pair['wide_hash'],pair['narrow_hash']])


class Interlock:
    """Observe the original live reconciliation. Diagnostic replay never owns this instance."""
    def __init__(self):
        self.accepted = None
        self.checked = self.used = False
        self.reconcile = bind.checked

    def witness(self,gate,pair):
        check(not self.checked and not self.used,'second reconciliation')
        self.checked = True
        verdict = self.reconcile(gate,pair)
        check(verdict.status=='UNCUT' and gate.phase=='advance' and not pair['committed']
              and not pair['accepted'] and verdict.closures==0,'uncorroborated opening')
        self.accepted = (pair,reference(pair))
        return verdict

    def take(self,pair,records,stamp,q,stream,unused):
        value,self.accepted = self.accepted,None
        fresh,self.used = not self.used,True
        check(fresh and value is not None and pair is value[0] and value[1]==reference(pair)
              and stream.aligned and stream.index==8 and stream.pending is None
              and not stream.stopped and not stream.complete and stream.stamp==stamp
              and np.array_equal(unused,stream.base.target),'no one-use opening')
        stream.stopped = True
        return proposal(pair,records,stamp,q)


def stationary(before,after):
    check(set(before)==set(after)=={'psm1','psm2','psm3'}
          and all(before[k]==after[k] for k in ('psm1','psm3'))
          and np.array_equal(geo.array(before['psm2']['q'],(6,)),after['psm2']['q'])
          and np.allclose(geo.array(before['psm2']['joints'],(2,)),0.,atol=1.e-6,rtol=0.)
          and np.allclose(geo.array(after['psm2']['joints'],(2,)),.5,atol=1.e-6,rtol=0.),
          'unexpected arm change during opening')


def inspect(row,ticket,goal,model,station):
    obs = row['call']['result']
    shot = row['shutter']
    check(row['steps']==AT_OPEN and abs(row['stamp']-ticket['stamp']-.15)<1.e-7
          and row['q']==ticket['q'] and np.allclose(geo.array(row['jaws'],(2,)),.5,atol=1.e-6,rtol=0.)
          and shot['serial']==9 and shot['stamp']==row['stamp'] and obs['bound'] is True
          and row['call']['late'] is False and 0.<row['call']['ms']<=200.
          and obs['digest']==row['digest'] and bind.digest(row['digest'])
          and row['digest'] not in ticket['exposures']+ticket['review']
          and obs['jaw']=='open' and obs['observed'] is True
          and 10<=obs['width']<=21 and obs['samples']>=220,'no independent open tip')
    R,t = geo.array(station['cam_R'],(3,3)),geo.array(station['cam_t'],(3,))
    tip = R@geo.array(obs['tip_m'],(3,))+t
    axis = model.pose(geo.array(row['q'],(6,)))[:,3]
    def gap(target):
        return float(np.linalg.norm(tip-geo.array(target,(3,)))*1000.)
    return dict(tip=tip.tolist(),encoder_mm=gap(axis),entrance_mm=gap(goal))


def valid(decision,ms):
    return bool(0.<ms<=200. and decision is not None and 0.<=decision['encoder_mm']<=.4
                and 0.<=decision['entrance_mm']<=.4)
