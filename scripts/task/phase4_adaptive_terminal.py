"""Reallocate travel before a failed closed placement, with the original plan as first choice."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_terminal_allocation as allocation
from phase4_terminal_allocation import baseline,check

NEAR = baseline.near
METHOD = 'furthest'


def near(d,n,*args):
    if n!=3:
        return NEAR(d,n,*args)
    keys = allocation.budget.tags(n)[:2]
    cycle = d['cycles']['3']
    evidence = {k:d[k] for k in keys}
    evidence.update(cycles={'3':dict(approach=cycle['approach'],images={k:cycle['images'][k] for k in keys})},
                    observations=dict(settled=d['observations']['settled']),fourth=d['fourth'])
    with patch.object(baseline,'near',NEAR):
        items = allocation.inspect((evidence,3,*args))
    if 'plan' in items['baseline']:
        return items['baseline']['plan']
    changed = items[METHOD]
    if 'error' in changed:
        raise ValueError(items['baseline']['error'])
    p = changed['plan']
    check(items['baseline']['error']=='no common closed pose' and changed['original']==p['budget']['mode']
          and p['digests']==[d[k]['digest'] for k in keys],'changed terminal observation')
    cap = dict(p['budget'],mode='allocated',source=changed['original'],fraction=changed['fraction'],
               refusal=items['baseline']['error'])
    return dict(p,budget=cap)


@contextmanager
def development():
    with patch.object(baseline,'near',near):
        yield
