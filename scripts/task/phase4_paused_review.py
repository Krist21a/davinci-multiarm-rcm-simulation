"""Paired READ on a stationary, stepped P1 scene. No timing exception in the signed runtime."""
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_stationary_review as paired
from phase4_review_veto import Veto,Reading,fsm,optics,check,number,digest
import phase4_narrow_channel as bridge
import phase4_distal_review as distal

WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_paused_review_worker.py'
ORIGINAL = paired.reconcile


class Camera(bridge.Camera):
    """Preserve the narrow worker's actual first response and its real transfer time."""
    def read(self,inputs):
        start = perf_counter_ns()
        failed,self.fault = self.fault,True
        for dest,source in zip(self.buffer,inputs,strict=True):
            bridge.require(source.dtype==dest.dtype and source.shape==dest.shape)
            np.copyto(dest,source,casting='no')
        bridge.write(self.proc.stdin,'capture')
        token = optics.fingerprint(inputs)
        result = bridge.receive(self.proc.stdout)
        bridge.require(result['digest']==token)
        self.fault = failed or result['bound'] is not True
        if self.fault:
            result.update(optics.UNKNOWN,bound=False)
        elapsed = (perf_counter_ns()-start)*1.e-6
        return dict(result=result,ms=elapsed,late=elapsed>bridge.LIMIT_MS)


def clocks(row,call):
    times = (row['wall_ms'],row['observer_wall_ms'],row['ready_to_reply_ms'],call['ms'],call['ready_ms'])
    for t in times:
        paired.clock.elapsed(t)
    check(call['late'] is (call['ms']>200.) and row['wall_ms']<=row['ready_to_reply_ms']
          and call['ms']<=call['ready_ms'],'inconsistent stationary timers')
    # The legacy worker reports timeout above 200 ms. The legacy narrow channel masks late
    # answers and latches a fault. Neither performance result is a development motion permit.
    return dict(wide_action_200_ms='timeout' if times[1]>200. else row['action'],
                narrow_decision_200_ms='UNKNOWN' if call['late'] else call['result']['decision'],
                individual_200_ms=max(times)<=200.,times=list(times))


class PausedVeto(Veto):
    """Mirror the original optical and geometric tests, after paired.stationary has bound the instant."""
    def _reconcile(self,row,work,post,closures,token,wide_hash,narrow_hash,call):
        ref = self.last is None
        epoch,tick = token
        check(type(closures) is int and 0 <= closures <= 5
              and closures == (0 if ref else self.last.closures+1)
              and all(type(x) is int and x >= 0 for x in (epoch,tick,row['epoch'],row['tick'],work['tick']))
              and (row['epoch'],row['tick']) == token and work['tick'] < tick
              and (ref or epoch > self.last.token[0] and work['tick'] > self.last.token[1])
              and type(work['closures']) is int and work['closures'] == closures
              and work['tag'] in (('entrance_work_ref','view_recheck') if ref else ('closed_secondary',)),
              'unbound or stale closed WORK')
        check(row['state'] == 'READ' and row['closed'] is True and row['reference'] is ref
              and row['tag'] == ('review_ref' if ref else 'review') and fsm.first_shot(row)
              and row['action'] == row['raw_action'] == row['certificate']
              and row['post_bite_mm'] == post,'invalid first-shot READ credential')
        clocks(row,call)
        obs = call['result']
        check(obs['bound'] is True and obs['initial'] is ref
              and digest(wide_hash) and digest(narrow_hash) and wide_hash != narrow_hash
              and obs['digest'] == narrow_hash and self.seen.isdisjoint((wide_hash,narrow_hash)),
              'unbound or duplicate packet')
        self.seen.update((wide_hash,narrow_hash))
        features = obs['features']
        check(type(features) is list and len(features) == 16 and all(number(x) for x in features)
              and obs['previous_supported'] is (not ref and self.last.prefix in (3,5,7)),
              'missing optical history')
        if not ref:
            name = self.selection['variant']
            vector = optics.descriptor(features,self.history,name)
            prob = optics.probability(self.models[name],vector)
            received = obs['probabilities'][name]
            check(number(received) and abs(prob-received) <= 1.e-12,'different feature history')
        expected = optics.decide(obs,self.selection)
        check(all(obs[k] == v for k,v in expected.items()) and obs['candidate'] is expected['candidate']
              and type(obs['prefix']) is int,'modified narrow verdict')
        action = row['action']
        if ref:
            check(action == 'UNCUT' and row['s_hat_mm'] is None and row['interval_mm'] is None
                  and obs['decision'] == obs['wall'] == 'UNCUT' and obs['prefix'] == 0
                  and obs['mm'] is None and obs.get('bounds_mm') is None and post is None,
                  'missing intact reference')
            primary = upper = projected = 0.
        else:
            primary = row['s_hat_mm']
            lo,hi = row['interval_mm']
            a,b = obs['bounds_mm']
            check(all(number(x) for x in (lo,hi,a,b,primary,obs['mm'],*obs['banks_mm']))
                  and lo <= primary <= hi and a <= b and obs['prefix'] > self.last.prefix
                  and obs['wall'] == 'FULL' and primary > self.last.primary,'invalid review progress')
            projected = (a+b)*.5
            upper = max(hi,b)
            if action == 'TARGET_CERT':
                check(obs['decision'] == 'TARGET_CANDIDATE' and obs['candidate'] is True
                      and 8.5 < lo <= hi < 10.5 and hi-lo <= .50 and max(lo,a) <= min(hi,b),
                      'unconfirmed target interval')
            else:
                check(action == 'BELOW_CERT' and hi < 9. and obs['decision'] == 'BELOW'
                      and not obs['candidate'] and closures < 5,'no confirmed continuation')
        check(number(work['mm']) and (post is None or number(post)),'missing WORK or invalid post-bite')
        conflict = any(abs(x-y) > .80 for x in (primary,projected)
                       for y in (primary,work['mm'],post) if y is not None)
        check(fsm.review_status(row,conflict) == (action,False),'inconsistent review readings')
        self.last = Reading(token,closures,float(primary),float(upper),obs['prefix'],action)
        self.history = features.copy()
        self.phase = 'withdraw' if action == 'TARGET_CERT' else 'advance'
        return self.last


def reconcile(veto,entry,work,completed):
    # Preserve the existing veto object, its seen set and sequential history. Only this exact
    # stationary reconciliation can use the development reader. Every other caller stays strict.
    method = PausedVeto._reconcile.__get__(veto,type(veto))
    with patch.object(veto,'_reconcile',method):
        return ORIGINAL(veto,entry,work,completed)


@contextmanager
def development():
    optical = distal.approach.channel.WIDE.ALIGNED.candidate
    channel = optical.channel
    def open_wide():
        check(optical.WORKER==distal.WORKER,'unexpected wide reader')
        with patch.object(optical,'WORKER',WORKER):
            return channel()
    with (patch.object(optical,'channel',open_wide),patch.object(bridge,'Camera',Camera),
          patch.object(paired,'reconcile',reconcile)):
        yield
