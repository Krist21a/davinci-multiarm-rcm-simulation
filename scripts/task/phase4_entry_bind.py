"""A single stationary, post-WORK reference in the simulation. No tool motion API."""
from time import perf_counter_ns

import numpy as np

import phase4_dual_review as host
from phase4_review_veto import deadline,check,digest,fsm,number
import phase4_fixed_response as response


def credential(records):
    check(list(records)==['reference','stage','arrival'],'not the first arrival')
    seen = set()
    prior = None
    for i,row in enumerate(records.values()):
        shot = row['shutter']
        call = row['call']
        obs = call['result']
        stamp = row['stamp']
        deadline(row['ms'],call['ms'])
        check(number(stamp) and stamp>=0. and (not i or abs(stamp-prior-(.05 if i==1 else .75))<1.e-7)
              and row['steps']==(128,129,144)[i] and row['consumed'] is True and call['late'] is False
              and shot['serial']==i+1 and shot['sensor']==records['reference']['shutter']['sensor']
              and shot['stamp']==stamp and digest(row['digest']) and row['digest'] not in seen
              and obs['digest']==row['digest'] and obs['observed'] is True and obs['bound'] is True
              and obs['jaw']=='closed' and 10.5<obs['length_mm']<12. and obs['samples']>=24
              and np.shape(row['jaws'])==(2,) and np.allclose(row['jaws'],0.,atol=1.e-6,rtol=0.)
              and np.shape(row['q'])==(6,) and np.isfinite(row['q']).all(),'unverified closed WORK')
        prior = stamp
        seen.add(row['digest'])
    current = records['arrival']
    dec = current['decision']
    check(max(dec['visual_gap_mm'],dec['encoder_gap_mm'])<=.40
          and np.allclose(current['q'],records['stage']['decision']['goal_q'],rtol=0.,atol=1.e-6),
          'missing arrival confirmation')
    initial = records['reference']['call']['result']['length_mm']
    # This prespecified intact-edge discrepancy can only reject. Never use it for a later stroke.
    mm = 13.*(1.-current['call']['result']['length_mm']/initial)
    return dict(tag='entrance_work_ref',closures=0,tick=3,mm=mm,stamp=current['stamp'],
                digest=current['digest'],sensor=current['shutter']['sensor'],
                q=list(current['q']),jaws=list(current['jaws']))


def checked(veto,entry):
    row,work,call = entry['wide'],entry['work'],entry['narrow']
    check(entry['pose']==list(fsm.REVIEW) and entry['token']==[0,4] and row['ecm']==entry['pose']
          and entry['stamp']==work['stamp'] and entry['sensor']==work['sensor']
          and work['tick']==3 and work['tag']=='entrance_work_ref' and work['closures']==0
          and row['R']==entry['cam_R'] and row['t']==entry['cam_t'] and row['focal']==host.K[2]
          and len({entry['wide_hash'],entry['narrow_hash'],work['digest']})==3,
          'unpaired station or WORK')
    deadline(*entry['acquisition_ms'],entry['processing_ms'])
    check(len(entry['acquisition_ms'])==2 and entry['processing_ms']>=
          row['ready_to_reply_ms']+call['ready_ms']-1.e-6,'unaccounted processing')
    return veto.reconcile(row,work,None,0,tuple(entry['token']),entry['wide_hash'],entry['narrow_hash'],call)


def reset(pipe,narrow):
    narrow.reset()
    check(pipe.request(dict(reset=True))==dict(reset=True),'dirty reference')


def read_pair(pipe,narrow,models,selection,entry,expose,guard):
    """expose returns immutable pixels and a receipt including time since sensor transfer."""
    gate = host.Veto(models,selection)
    pending = False
    entry.update(token=[0,4],accepted=False,committed=False,acquisition_ms=[])
    try:
        wide,meta = expose('wide')
        start = perf_counter_ns()
        mapped = response.mapped(wide[0]),wide[1]
        entry['wide_hash'] = host.optics.fingerprint(mapped)
        pose = dict(R=np.asarray(entry['cam_R']),t=np.asarray(entry['cam_t']))
        row = host.wide_read(pipe,mapped,tuple(entry['token']),True,pose)
        pending = True
        one = perf_counter_ns()-start+sum(meta['parts_ns'][2:])
        row.update(ready_to_reply_ms=one*1.e-6,post_bite_mm=None)
        entry.update(wide=row,wide_digest=meta['digest'])
        entry['acquisition_ms'].append(meta['acquisition_ms'])
        guard()
        detail,meta = expose('narrow')
        start = perf_counter_ns()
        call = narrow.read(detail)
        two = perf_counter_ns()-start+sum(meta['parts_ns'][2:])
        call.update(ready_ms=two*1.e-6)
        entry.update(narrow=call,narrow_hash=meta['digest'],processing_ms=(one+two)*1.e-6)
        entry['acquisition_ms'].append(meta['acquisition_ms'])
        guard()
        verdict = checked(gate,entry)
        check(verdict.status=='UNCUT' and gate.phase=='advance','missing first reference')
        pending = False
        check(pipe.request(dict(commit=True,tick=4,state='READ'))==dict(committed=True),'commit failed')
        entry.update(committed=True)
        guard()
        entry.update(accepted=True)
    except fsm.Stop as exc:
        entry.update(refusal=str(exc))
    finally:
        if pending:
            check(pipe.request(dict(commit=False,tick=4,state='READ'))==dict(committed=False),
                  'reference not discarded')
        # A subsequent episode must start with a fresh gate even after a successful diagnostic commit.
        gate.phase = 'stopped'
