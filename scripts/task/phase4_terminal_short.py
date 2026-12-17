"""Reserve the full closed clearance at the final approach when a measured basis is feasible."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_common_frame as common
from phase4_common_frame import prior,current,chain,check
from phase4_terminal_hold import (session,script,seal,MODE,prepare,rim,optical,use,WORKER,distal,
                                  TAGS,permission,stationary,no_pull,confirmed)
from phase4_terminal_hold import prior as planner


def near(d,n,*args):
    if n!=3:
        return prior.near(d,n,*args)
    online = dict(d,fourth=distal.previous.canonical(d['fourth']))
    try:
        return planner.budget.plan(online,n,*args,'shorten')
    except ValueError as exc:
        if str(exc)!='no feasible shared blade direction':
            raise
    with patch.object(current,'proposal',common.balanced):
        result = planner.budget.plan(online,n,*args,'restage')
    check(result['candidates'][-1]['basis']=='joint' and result['budget']['setback_mm']==0.,
          'lost measured endpoint')
    return result


@contextmanager
def development():
    with prior.development(),patch.object(chain,'near',near):
        yield


def worker(out,lua,port,jobs):
    # Bind the proposed planner only at the same protected fourth approach.
    with patch.object(distal.previous,'near',near):
        return prior.worker(out,lua,port,jobs)
