"""Validate a changed rendered surface offline, including the first experiment's pre-retrace stops."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
    import run_phase4_first_review as exp

import phase4_first_review_audit as audit
from phase4_first_review_audit import check,read

predict = audit.predict
summarize = audit.summarize


def skin_counts(lost):
    losses = {tuple(sorted(x)) for x in lost}
    usage = Counter()
    faces = 0
    for i in range(13):
        for j in range(23):
            a = i*24+j
            for x,y,z in ((a,a+1,a+25),(a,a+25,a+24)):
                triangle = [tuple(sorted(pair)) for pair in ((x,y),(y,z),(z,x))]
                if losses.isdisjoint(triangle):
                    faces += 2
                    usage.update(triangle)
    return [faces,2*sum(count==1 for count in usage.values())]


def static(before,after):
    """Only the native surface mesh is rebuilt on fracture. All optical exclusions stay invariant."""
    keys = {'removed','axis_spheres','tcp_proxy','sheet','skins'}
    check(set(before)==set(after)==keys and all(before[k]==after[k] for k in keys-{'skins'})
          and before['removed']==['psm2_TipMarker'] and before['axis_spheres']==0
          and before['skins']==[1196,144] and len(after['skins'])==2
          and all(type(v) in (int,float) and v>0 and v%2==0 for v in after['skins']),
          'changed visibility, specimen or invalid skin')


def stopped(log,r,bite):
    check(r['outcome']=='rejected' and r['phase']=='closed_retrace' and r['error']=='stale closed trail'
          and len(r['monitor'])==203 and len(r['moves'])==4 and log['reverse']==[]
          and not any(k in log for k in ('post','park','second'))
          and r['plain']['skins']==skin_counts([]) and r['plain']['skins']!=skin_counts(bite['lost']),
          'unexplained rejection')
    return 0


def score(exp,pin):
    slot = audit.grade_slot
    def verify(module,name,batch,pred,models,selection,runtime):
        result = slot(module,name,batch,pred,models,selection,runtime)
        if result['bite']:
            r = read(module.OUT/name/'result.json')
            static(r['plain'],r['post_plain'])
            expected = skin_counts(result['bite']['lost'])
            check(r['post_plain']['skins']==expected,'different rendered surface')
            result['skin_counts'] = dict(before=r['plain']['skins'],after=r['post_plain']['skins'])
        return result
    with patch.object(audit,'grade_slot',verify):
        return audit.score(exp,pin)


def score_stops(exp,pin):
    # Failed slots keep the original denominator, optical replay and pre-bite scoring.
    # A guard refusal with no reverse command cannot be evaluated as a completed three-pose return.
    with patch.object(audit,'reverse',stopped):
        audit.score(exp,pin)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--score-stops','expected sealed prediction SHA')
    score_stops(exp,sys.argv[2])
