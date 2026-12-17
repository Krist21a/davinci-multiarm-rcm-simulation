"""Independently replay camera steering and report signed timing comparisons on the same visits."""
from types import FunctionType
from unittest.mock import patch

import phase4_field_step_audit as base
from phase4_field_step_audit import replay,chain,check,sha
import phase4_paused_review as paused

ORIGINAL = chain.paired_decisions


def predict(exp,pin):
    with paused.development():
        base.predict(exp,pin)


def decisions(exp,batch,d,measured,pred):
    visits = ORIGINAL(exp,batch,d,measured,pred)
    for name,visit in visits.items():
        row = d[name]
        visit['performance'] = paused.clocks(row['wide'],row['narrow'])
    return visits


def summarize(rows,batch):
    report = base.summarize(rows,batch)
    samples = [v for r in rows.values() for v in r['visits'].values()]
    for v in samples:
        metrics = v['performance']
        wall,observer,ready,ms,total = metrics['times']
        check(metrics==paused.clocks(dict(action=v['wide'],wall_ms=wall,observer_wall_ms=observer,
                                         ready_to_reply_ms=ready),
                                    dict(ms=ms,late=ms>200.,ready_ms=total,result=dict(decision=v['narrow'])))
              and abs(ready+total-v['clocks']['processing']['ms'])<1.e-6
              and v['clocks']['processing']==paused.paired.clock.assess(True,v['clocks']['processing']['ms']),'invalid timing evidence')
    return dict(report,paired_visits=len(samples),
        individual_200_ms=sum(v['performance']['individual_200_ms'] for v in samples),
        processing_200_ms=sum(v['clocks']['processing']['timely_200_ms'] for v in samples),
        roundtrip_200_ms=sum(paused.paired.clock.assess(True,v['elapsed_ms'])['timely_200_ms'] for v in samples),
        accepted_over_200_ms=sum(v['accepted'] and not v['performance']['individual_200_ms'] for v in samples))


def score(exp,pin):
    check(all(sha(exp.ROOT/p)==h for p,h in exp.read(exp.OUT/'registration.json')['acquisition_sources'].items()),
          'different registered optics')
    source = base.score
    bindings = dict(source.__globals__,summarize=summarize,__file__=__file__)
    with paused.development(),patch.object(chain,'paired_decisions',decisions):
        return FunctionType(source.__code__,bindings,source.__name__)(exp,pin)
