"""Independently replan both accepted terminal placement routes and verify the original motion gates."""
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import phase4_terminal_short as local
import phase4_chain_distal_audit as previous_audit
from phase4_chain_distal_audit import (bank,previous,check,live,read,sha,SLOTS,replay,predict)


def travel(rows):
    report = bank.budget.visible.summarize(rows)
    total,joint = 0,0
    for row in rows.values():
        if 'final_plan' not in row:
            check(row['closures']<4,'missing terminal plan')
            continue
        plan = row['final_plan']
        cap = plan['budget']
        check(row['visits']['fourth']['accepted'] and plan['clearance_mm']>=.40
              and .20<=plan['travel_mm']<cap['limit_mm']<=2. and cap['trim_mm']>=0.
              and plan['travel_mm']<=cap['limit_mm']-.01,
              'unverified travel budget')
        if cap['mode']=='shorten':
            check(cap['approach_mm']==0. and abs(cap['setback_mm']-cap['trim_mm'])<.01,
                  'changed closed start or missing endpoint adjustment')
        else:
            check(cap['mode']=='restage' and cap['setback_mm']==0.
                  and abs(cap['approach_mm']-cap['trim_mm'])<.01,'changed terminal endpoint')
            joint += 1
        total += 1
    return dict(report,final_plans=total,joint_plans=joint)


def summarize(rows):
    with patch.object(bank.budget,'summarize',travel):
        return previous_audit.summarize(rows)


def score(exp,pin):
    # Keep all earlier raw and physical comparisons. The bound live planner reproduces
    # both online and stored near decisions before the travel tests are applied.
    method = previous_audit.score
    bindings = dict(method.__globals__,local=local,summarize=summarize,__file__=__file__)
    return FunctionType(method.__code__,bindings,method.__name__)(exp,pin)
