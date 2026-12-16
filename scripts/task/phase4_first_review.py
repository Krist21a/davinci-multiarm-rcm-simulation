"""First closed retrace and post-bite optical cross-check. No second motion decision."""
from time import perf_counter_ns

import numpy as np

import phase4_entry_bind as bind
import phase4_work_gauge as gauge

check = bind.check
ORDER = ('verify','confirm','stage')
EYES = ('post','park')


def reverse(records,moves):
    """Reverse the executed closed commands, never a newly solved pose or the initial ready pose."""
    check(len(moves)==4 and all(m['accepted'] and m['closed'] is (i<3) for i,m in enumerate(moves)),
          'unverified forward trail')
    result = []
    for key,step,move in zip(ORDER,(161,145,129),reversed(moves[:3]),strict=True):
        row = records[key]
        q = np.asarray(row['decision']['goal_q'],dtype=float)
        check(row['steps']==step and row['consumed'] is True and q.shape==(6,) and np.isfinite(q).all()
              and np.array_equal(q,move['q']),'changed forward command')
        result.append(q.copy())
    return result


def reference(arrival,call):
    g = gauge.Gauge()
    first = g.observe(arrival['stamp'],arrival['digest'],call)
    check(first is not None and first.mm==0. and arrival['consumed'] is True
          and arrival['steps']==144 and arrival['shutter']['serial']==3,'missing parked reference')
    return g


def after_open(g,advanced):
    packet = advanced['call']
    result = packet['result']
    check(advanced['consumed'] is True and advanced['steps']==195 and advanced['shutter']['serial']==10
          and result['jaw']=='open' and result['observed'] is True,'missing open arrival')
    cue = dict(packet,result=dict(result,span_mm=None))
    check(g.observe(advanced['stamp'],advanced['digest'],cue) is None,'old reading survived opening')


def reading(g,row,index):
    check(type(index) is int and index in (0,1) and row['steps']==248+index
          and row['shutter']['serial']==11+index and row['shutter']['stamp']==row['stamp']
          and row['call']['result']['jaw']=='closed','wrong post-bite acquisition')
    result = g.observe(row['stamp'],row['digest'],row['call'])
    check(result is not None and result.mm>0.,'missing visual progress')
    return result.mm


def witness(log):
    """Use the original parked pixels and current same-simulation-instant secondary observation."""
    reference_row = log['observations']['arrival']
    g = reference(reference_row,log['anchor'])
    after_open(g,log['advanced'])
    post,park = [log[k] for k in EYES]
    for i,row in enumerate((post,park)):
        bind.deadline(row['ms'])
        check(row['consumed'] is True and reading(g,row,i)==row['mm']
              and row['shutter']['sensor']==log['pair']['sensor']
              and row['q']==post['q'] and np.allclose(row['q'],reference_row['q'],atol=1e-6,rtol=0.)
              and row['jaws']==[0.,0.] and abs(row['stamp']-log['bite']['stamp']-.05*(45+i))<1e-7,
              'stale or misbound secondary view')
    return dict(tag='closed_secondary',closures=1,tick=12,stamp=park['stamp'],digest=park['digest'],
                mm=park['mm'],post_digest=post['digest'],post_mm=post['mm'],sensor=park['shutter']['sensor'],
                q=park['q'],jaws=park['jaws'])


def reconcile(veto,entry,work):
    row,call = entry['wide'],entry['narrow']
    keys = [work['digest'],work['post_digest'],entry['wide_digest'],entry['wide_hash'],entry['narrow_hash']]
    check(entry['token']==[1,13] and entry['work']==work and entry['stamp']==work['stamp']
          and entry['sensor']==work['sensor'] and work['tick']==12 and work['closures']==1
          and entry['pose']==list(bind.fsm.REVIEW)==row['ecm'] and row['focal']==bind.host.K[2]
          and row['R']==entry['cam_R'] and row['t']==entry['cam_t']
          and entry['frames']['wide']['digest']==entry['wide_digest']
          and entry['frames']['narrow']['digest']==entry['narrow_hash']
          and len(set(keys))==len(keys) and all(bind.digest(k) for k in keys)
          and veto.seen.isdisjoint(keys) and len(entry['acquisition_ms'])==2
          and abs(entry['processing_ms']-row['ready_to_reply_ms']-call['ready_ms'])<1.e-6,
          'changed REVIEW binding')
    bind.deadline(*entry['acquisition_ms'],entry['processing_ms'])
    result = veto.reconcile(row,work,work['post_mm'],1,tuple(entry['token']),
                            entry['wide_hash'],entry['narrow_hash'],call)
    check(result.status=='BELOW_CERT' and veto.phase=='advance' and 0.<result.primary<9.,
          'no fresh below-target evidence')
    return result


def read_pair(pipe,narrow,veto,entry,expose,guard,current):
    """The first pair already committed the sole intact reference in both workers."""
    entry.update(token=[1,13],accepted=False,acquisition_ms=[])
    try:
        wide,meta = expose('wide')
        start = perf_counter_ns()
        inputs = bind.response.mapped(wide[0]),wide[1]
        entry['wide_hash'] = bind.host.optics.fingerprint(inputs)
        pose = dict(R=np.asarray(entry['cam_R']),t=np.asarray(entry['cam_t']))
        row = bind.host.wide_read(pipe,inputs,tuple(entry['token']),False,pose)
        one = perf_counter_ns()-start+sum(meta['parts_ns'][2:])
        row.update(ready_to_reply_ms=one*1.e-6,post_bite_mm=entry['work']['post_mm'])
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
        result = reconcile(veto,entry,current())
        guard()
        entry.update(accepted=True,verdict=vars(result).copy())
    except bind.fsm.Stop as exc:
        entry.update(refusal=str(exc))
    finally:
        # The experiment owns no subsequent advance even on a positive reading.
        veto.phase = 'stopped'
