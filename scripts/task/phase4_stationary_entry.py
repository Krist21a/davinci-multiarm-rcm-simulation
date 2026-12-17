"""Wall-clock comparisons for frozen, closed WORK captures in development simulations."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_first_reserve as original
import phase4_near_sequence as near
import phase4_stationary_review as paired
from phase4_first_open import PREFIX,STEPS,ADJUSTED,geo,check,bind

credential_strict = bind.credential


def timing(row):
    """The elapsed time is the sum of measured work, including all transport and guards."""
    parts,call = row['parts_ns'],row['call']
    check(len(parts)==6 and all(type(t) is int and t>0 for t in parts)
          and row['ms']==sum(parts)*1.e-6 and bind.number(call['ms'])
          and 0.<call['ms']<=parts[3]*1.e-6 and call['late'] is (call['ms']>200.),
          'invalid closed observation clock')
    return paired.clock.assess(call['late'] is False,row['ms'])


class Sequence(original.Sequence):
    def consume(self,stamp,q,closed,elapsed_ms):
        # Use the original pose, time, one-use and ordering checks at all three nested stages.
        # Only their aggregate-time test changes. The camera response check remains in observe().
        with (patch.object(original.stage,'timed',paired.clock.elapsed),
              patch.object(near,'timed',paired.clock.elapsed),
              patch.object(near.stage,'timed',paired.clock.elapsed)):
            return super().consume(stamp,q,closed,elapsed_ms)


def credential(records):
    """Use the unchanged initial WORK check, including each individual sensor response."""
    def checked(total,call):
        bind.check(bind.number(total) and 0.<call<=total,'invalid acquisition')
        strict(call)
    strict = bind.deadline
    for row in records.values():
        check(timing(row)['functional'],'missing timely reader response')
    with patch.object(bind,'deadline',checked):
        return credential_strict(records)


def proposal(pair,records,stamp,q):
    check(list(records)==list(PREFIX) and pair['accepted'] is True and pair['committed'] is True
          and pair['work']==credential({k:records[k] for k in PREFIX[:3]})
          and records['settled']['stamp']==stamp and len(pair['guards'])==6,'uncommitted or stale')
    seen = {pair['wide_hash'],pair['narrow_hash']}
    q = geo.array(q,(6,))
    for i,(tag,row) in enumerate(records.items()):
        obs = row['call']['result']
        shot = row['shutter']
        check(row['steps']==STEPS[i] and abs(stamp-row['stamp']-.05*(STEPS[7]-STEPS[i]))<1.e-7
              and row['consumed'] is True and timing(row)['functional']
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


@contextmanager
def development():
    with (paired.development(),patch.object(original,'Sequence',Sequence),patch.object(bind,'credential',credential),
          patch.object(paired.gate,'proposal',proposal)):
        yield
