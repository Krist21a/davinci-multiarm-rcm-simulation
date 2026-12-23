"""Shadow allocation of a positive optical request. No command interface."""
import math

import phase4_equal_tail as fixed
from phase4_burst_timing import check,dual


def offer(plan,prior,view,verdict):
    """Only after two complete requests. Never return a fourth update or a confirmation."""
    if verdict is None or verdict['action']!='would_pull' or not dual.match(verdict,view):
        return None
    check(len(prior)==2 and all(v['action']=='would_pull' and v['transition']=='RECOVER_TENSION'
          and v['requested_m']==.0006 and v['micro_m']==[.00015]*4 for v in prior),
          'different protected prefix')
    p = fixed.steps(plan)
    amount = verdict['requested_m']
    e,mad = verdict['e_out_mm'],verdict['MAD_out_mm']
    grants = verdict['micro_m']
    ceiling = .0015-sum(v['requested_m'] for v in prior)
    check(.12<e and 0.<=mad<=.15 and all(type(z) in (float,int) and math.isfinite(z)
          for z in [amount,e,mad,*grants]) and len(set(v['digest'] for v in (*prior,verdict)))==3
          and 0.<amount<=ceiling+1.e-15 and abs(amount-min(.0015*e,ceiling))<1.e-15
          and len(grants)==math.ceil(min(.0015*e,ceiling)/.00015)
          and 2<=len(grants)<=3 and abs(amount-sum(grants))<1.e-15
          and all(0.<m<=.00015 and abs(m*len(grants)-amount)<1.e-15 for m in grants),
          'changed third request')
    # Full grants stay on the protected equal-tail path. A shorter one
    # ends in a hold, with no permission to consume the remainder.
    if len(grants)==3:
        return None
    values = [m/3. for m in grants for _ in range(3)]
    check(len(values)==6 and all(0.<x<=.00005 for x in values)
          and sum(values)<=amount+1.e-15 and all(
          sum(v[j] for t,v in p[:24])+sum(values)<plan['moves']['independent'][j]*.001
          for j in range(2)),'changed motion budget')
    return dict(steps_m=values,requested_m=amount,unspent_m=ceiling-amount,authority=False)
