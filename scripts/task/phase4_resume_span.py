"""Only the last near-view planner changes. All recovery and motion checks run in the V2 session."""
from unittest.mock import patch

import phase4_resume_lens as previous
from phase4_resume_lens import clock,check,s,script,seal,MODE,WORKER,conditions,SCENARIOS,World,install,validate
import phase4_blade_bisector as span

BASELINE = span.baseline.near
METHOD = 'entry_split'


def near(d,n,*args):
    if n!=3:
        return BASELINE(d,n,*args)
    plan = span.propose(d,n,*args,METHOD)
    location = plan['candidates'][-1]
    proof = location['span']
    check(proof['datum']=='entry' and proof['digests']==location['sources']
          and proof['entrance_mm']<0.<min(proof['distal_mm'])
          and (not location.get('bisector') or location['basis']=='joint'),'unbound terminal span')
    return plan


def worker(out,lua,port,jobs):
    with patch.object(span.baseline,'near',near):
        return previous.worker(out,lua,port,jobs)
