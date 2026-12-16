"""Simulation-only Q5 REVIEW interlock. Neither channel can promote the other."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]
import phase4_narrow_observer as optics
import s2c_optical_fsm_v3_6 as fsm

check = fsm.check


def number(x):
    return type(x) in (int,float) and math.isfinite(x)


def deadline(*times):
    check(all(number(t) and 0 <= t <= 200 for t in times),'missing or late review')


def digest(x):
    return type(x) is str and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


@dataclass(frozen=True)
class Reading:
    token: tuple
    closures: int
    primary: float
    upper: float
    prefix: int
    status: str


class Veto:
    """One instance per episode. A refusal or a consumed endpoint is irreversible."""
    def __init__(self,models,selection):
        self.models,self.selection = models,selection
        self.history = None
        self.last = None
        self.seen = set()
        self.phase = 'review'

    def take(self,phase):
        previous,self.phase = self.phase,'stopped'
        check(previous == phase,'out of sequence or stopped review')

    def reconcile(self,row,work,post,closures,token,wide_hash,narrow_hash,call):
        self.take('review')
        try:
            return self._reconcile(row,work,post,closures,token,wide_hash,narrow_hash,call)
        except (KeyError,TypeError,IndexError,ValueError,ArithmeticError) as exc:
            raise fsm.Stop('malformed paired review') from exc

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
        deadline(row['wall_ms'],row['observer_wall_ms'],row['ready_to_reply_ms'],call['ms'],call['ready_ms'])
        obs = call['result']
        check(call['late'] is False and obs['bound'] is True and obs['initial'] is ref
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

    def advance_amount(self,review_mm,tip,d,aim,room):
        self.take('advance')
        check(number(review_mm) and review_mm == self.last.primary,'wrong review prior')
        original = fsm.advance_amount(review_mm,tip,d,aim,room)
        amount = min(original,.001*(9.5-self.last.upper))
        check(math.isfinite(amount) and amount >= .0002,'insufficient conservative clearance')
        self.phase = 'review'
        return amount
