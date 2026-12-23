"""Right arm onset profiles for the existing paired, optically gated sequence."""
import math

from phase4_equal_tail import steps as baseline,check


def steps(plan,profile):
    base = baseline(plan)
    check(profile in ('uniform','ramp'),'unknown onset')
    unit = base[0][1][1]
    # Shift two right increments to the second request. Both profiles
    # have the same endpoints at all shutters, including the first.
    result = []
    for i,(t,(left,right)) in enumerate(base):
        if i<12:
            right *= (5./6. if profile=='uniform' else min(i+1,5)/5.)
        elif i<24:
            right = min(.00005,right+unit/6.)
        result.append((t,(left,right)))
    for end in (12,24,33):
        shift = math.fsum(r for _,(_,r) in base[:end])-math.fsum(r for _,(_,r) in result[:end])
        check(abs(shift-(2.*unit if end==12 else 0.))<1.e-15,'changed recovery budget')
    check(all(0.<r<=.00005 for _,(_,r) in result),'invalid increment')
    return result
