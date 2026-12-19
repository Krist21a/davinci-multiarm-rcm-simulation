"""Optical correspondence only during the closed third placement after a confirmed restart."""
from time import perf_counter_ns

import numpy as np

import phase4_common_row_hold as optical
import phase4_dual_confirmation_v2 as dual
import phase4_repeat_support as repeat
from phase4_recovered_stage import origin_frames
from phase4_common_row_hold import check,source,review,span

READ = repeat.Sequence.__call__
TAGS = ('third_stage','third_settled')


def core(event):
    return {k:v for k,v in event.items() if k not in ('timing','original','prior_timing')}


def conflict(event,near,track):
    """The untrusted prior stage must show the same displaced outer row, not a new alarm."""
    if not track['usable'] or event['timing']['functional'] or 'adjacent' not in event:
        return []
    other = event['adjacent']
    relative,loaded = other['reply']['current'],other['anchored']
    if ('supplement' in event or other['accepted'] or relative['measurement']['action']!='in_band'
            or event['initial_reply']['current']['measurement']['action']!='missing'
            or loaded!=dict(relative,measurement=span(event['initial_reply'],relative))
            or loaded['measurement']['action']!='would_pull'):
        return []
    views = [v['reply']['current'] for v in near.values()]+[track['current']]
    rows = [v['row'] for v in track['incompatible'] if v['row'] in loaded['measurement']['rows']]
    return optical.incompatible(loaded,views,rows)


def measure(seq,ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    ref,now,old = READ(seq,ask,reference,previous,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.sources,seq.near,seq.pending_rows = {},{},None
    if i in (0,1):
        key = optical.ANCHORS[i]
        seq.sources[key],seq.near[key] = now,old
    if i not in (2,3) or i==3 and not seq.pending_rows:
        return ref,now,old
    if i==2 and not review.eligible(review.original(old)):
        return ref,now,old
    events = {}
    for k,view in seq.sources.items():
        events[k] = old if i==2 and k==optical.ANCHORS[-1] else repeat.READ(
            ask,reference,view,arrays,True)[2]
    track = optical.track(events,seq.near)
    displaced = []
    ok = track['usable']
    if i==3:
        check(old['ids']==events[optical.ANCHORS[-1]]['ids']
              and old.get('initial_reply',old['reply'])==events[optical.ANCHORS[-1]].get(
                  'initial_reply',events[optical.ANCHORS[-1]]['reply'])
              and source.sensor.optics.fingerprint(previous)==seq.pending_rows['ids'][-1],
              'different stage reference')
        displaced = conflict(old,seq.near,track)
        common = {r['row'] for r in seq.pending_rows['incompatible']}
        ok = bool(ok and any(r['row'] in common for r in displaced))
    proof = dict(shadow=core(old),paths={k:core(e) for k,e in events.items()},
                 tracked=track,displaced=displaced,selected=ok)
    if i==2 and ok:
        seq.pending_rows = track
    if not ok:
        return ref,now,dict(old,correspondence=proof)
    initial = old['initial_reply']
    result = dict(ids=old['ids'],initial_reply=initial,reply=dict(initial,current=track['current']),
                  correspondence=proof,timing=repeat.clock.assess(True,(perf_counter_ns()-start)*1.e-6))
    return ref,now,result


def evidence(d,frames,loaded,hd,radii,proof):
    """Images, measured axes and the original visual loading only. No simulator state."""
    dual.confirmed(d)
    origins = origin_frames(d,frames)
    wide = 'dual_'+hd
    a = d['observations']['arrival']
    axes = a['call']['result']
    direct = proof['paths'][optical.ANCHORS[-1]]['supplement']['direct']
    check(proof['selected'] and d[wide]['paired_digest']==d[hd]['digest']
          and d[wide]['steps']==d[hd]['steps'] and d[wide]['stamp']==d[hd]['stamp']
          and axes['digest']==a['digest'],'different shutter')
    report = review.observer.measure(dual.read_pair,axes,d['hold']['arrival']['reply'],loaded,origins,
                                   (frames[hd],frames[wide]),direct,radii)
    move = review.peak.observe(origins['restart'][1],frames[wide],np.asarray(axes['u'],float))
    last = d['recovery']['observed'][-1]
    keys = ('second_park',dual.key(0),last,d['dual_evidence'][last]['wide'],hd,wide)
    ids = [a['digest'],*(d[k]['digest'] for k in keys)]
    verdict = optical.assess(proof['tracked'],report,move,radii,ids)
    return dict(assessment=verdict,tracked=proof['tracked'],report=report,movement=move)


def permit(log,hd):
    check(list(log)==list(TAGS[:TAGS.index(hd)+1]),'missing first stationary pair')
    if hd==TAGS[0]:
        return log[hd]['assessment']['consistent']
    return optical.consecutive(*log.values())


class Trial(dual.Trial):
    def observe_chain(self,n,i,model):
        start = perf_counter_ns()
        super().observe_chain(n,i,model)
        if n!=2 or i not in (2,3):
            return
        d = self.data
        hd = TAGS[i-2]
        proof = d['cycles']['2']['hold'][hd].get('correspondence',{})
        if not proof.get('selected'):
            check('row_evidence' not in d,'second exposure missing corroboration')
            return
        def fixed():
            check(self.port.closed() and self.port.closures==2,'changed closure before agreement')
            return self.ensure(n,dual.bridge.chain.STEPS[i],i+1,2)
        pose = fixed()
        log = d.setdefault('row_evidence',{})
        log[hd] = evidence(d,self.open_images,self.loaded_work,hd,
                           self.batch['binding']['dual_confirmation']['radii'],proof)
        accepted = permit(log,hd)
        log[hd]['clock'] = repeat.clock.assess(accepted,(perf_counter_ns()-start)*1.e-6)
        print('correspondence',hd,accepted,flush=True)
        check(accepted and fixed()==pose,'unconfirmed stationary correspondence')

    def execute(self,n,i):
        # The first witness can only be followed by the native one-step stationary shutter.
        if n==2 and i==2 and 'row_evidence' in self.data:
            log = self.data['row_evidence']
            check(permit(log,TAGS[1]) and all(q['clock']['functional'] for q in log.values()),
                  'opening without both witnesses')
        return super().execute(n,i)
