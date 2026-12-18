"""Audit each adaptive allocation separately while retaining the original V7 controls."""
from pathlib import Path
from unittest.mock import patch

import phase4_resume_audit as original
from phase4_resume_audit import check,sha,parent,replay,predict

SUMMARIZE = original.summarize


def validate(cap,travel):
    f,t = cap['fraction'],cap['trim_mm']
    upper = {'restage':1.,'split':.5}.get(cap['source'],0.)
    check(cap['mode']=='allocated' and cap['refusal']=='no common closed pose'
          and type(f) is float and 0.<=f<upper and (32.*f).is_integer()
          and t>0. and .2<=travel<cap['limit_mm']<=2.
          and abs(cap['approach_mm']-f*t)<.01 and abs(cap['setback_mm']-(1.-f)*t)<.01
          and abs(travel-(cap['limit_mm']-.02))<.01,'invalid reallocation')


def travel(rows):
    report = parent.bank.budget.visible.summarize(rows)
    total = joint = allocated = 0
    for row in rows.values():
        plan = row.get('final_plan')
        if not plan:
            check(row['closures']<4,'missing terminal plan')
            continue
        cap = plan['budget']
        check(row['visits']['fourth']['accepted'] and plan['clearance_mm']>=.40
              and .20<=plan['travel_mm']<cap['limit_mm']<=2. and cap['trim_mm']>=0.,
              'unverified travel budget')
        if cap['mode']=='allocated':
            validate(cap,plan['travel_mm'])
            allocated += 1
            joint += int(cap['source']=='restage')
        elif cap['mode']=='split':
            check(abs(cap['approach_mm']-cap['setback_mm'])<.02,'unequal shared adjustment')
        else:
            check(cap['mode']=='restage' and cap['setback_mm']==0.
                  and abs(cap['approach_mm']-cap['trim_mm'])<.01,'changed terminal endpoint')
            joint += 1
        total += 1
    return dict(report,final_plans=total,joint_plans=joint,allocated=allocated)


def summarize(rows,batch):
    with patch.object(parent,'travel',travel):
        return dict(SUMMARIZE(rows,batch),allocation_reader=sha(Path(__file__)))


def score(exp,pin):
    with patch.object(original,'summarize',summarize):
        original.score(exp,pin)
