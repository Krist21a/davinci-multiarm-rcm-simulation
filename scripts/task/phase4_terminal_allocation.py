"""Test alternative allocations only when the closed start fails after a closed reorientation or budget split."""
from unittest.mock import patch

import numpy as np

import phase4_terminal_budget as budget
import phase4_resume_span as baseline
from phase4_terminal_budget import check

FIT = budget.fit
MODES = ('baseline','keep_start','middle','furthest')


def segment(start,end,cap,mode,fraction):
    check(mode in ('split','restage') and 0.<=fraction<=(.5 if mode=='split' else 1.),'different terminal allocation')
    a,b,trim = FIT(start,end,cap,'shorten')
    check(trim>0.,'no available trim')
    offset = fraction*(end-b)
    return a+offset,b+offset,trim


def inspect(args):
    """Try the registered plan once. Never retry an observation or a command."""
    check(args[1]==3,'wrong stroke')
    used = []
    def track(*values):
        x = FIT(*values)
        used.append((values[-1],x[2]))
        return x
    try:
        with patch.object(budget,'fit',track):
            plan = baseline.near(*args)
    except ValueError as exc:
        failure = dict(error=str(exc))
        if not (str(exc)=='no common closed pose' and len(used)==1 and
                used[0][0] in ('split','restage') and used[0][1]>0.):
            return {k:failure for k in MODES}
    else:
        return {k:dict(plan=plan) for k in MODES}

    original,trim = used[0]

    def solve(fraction):
        def allocate(*values):
            check(values[-1]==original,'changed original basis')
            return segment(*values,fraction)
        try:
            with patch.object(budget,'fit',allocate):
                p = baseline.near(*args)
        except ValueError as exc:
            return dict(error=str(exc))
        check(p['budget']['mode']==original and p['budget']['trim_mm']==trim and
              p['candidates'][-1]['travel_mm']<=p['budget']['limit_mm'],'unbound motion')
        return dict(plan=p,fraction=fraction,original=original)

    # The admissible interval need not be connected. Test the full segment at each
    # allocation. Never infer permission for a location between two successes.
    samples = [solve(float(f)) for f in np.arange(16 if original=='split' else 32)/32.]
    feasible = [r for r in samples if 'plan' in r]
    if not feasible:
        failure = dict(failure,attempts=[s['error'] for s in samples],original=original)
    middle = feasible[(len(feasible)-1)//2] if feasible else failure
    furthest = feasible[-1] if feasible else failure
    return dict(baseline=failure,keep_start=samples[0],middle=middle,furthest=furthest)
