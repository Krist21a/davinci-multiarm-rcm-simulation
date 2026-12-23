"""Change only the last two bilateral allocations. No motor or visibility authority."""
import math

from phase4_burst_timing import steps as prior,check


def steps(plan):
    normal = prior(plan)
    targets = plan['moves']['independent']
    first = [math.fsum(p[j] for _,p in normal[:12]) for j in range(2)]
    # The original ledger can issue at most 1.5 mm in total and at most
    # 0.6 mm per request. Keep the residual budget symmetric on the last
    # nine pairs. Each subsequent request is still independently verified.
    tail = .0015-2.*.0006
    middle = [v*.001-x-tail for v,x in zip(targets,first,strict=True)]
    check(all(.0<x<=.0006+1.e-15 for x in middle),'unavailable equal final segment')
    deltas = tuple(min(.00005,x/12.) for x in middle)
    final = (tail/9.,)*2
    computed = normal[:12]+[(t,deltas if i<24 else final) for i,(t,_) in enumerate(normal[12:],12)]
    for j,v in enumerate(targets):
        mm = math.fsum(p[j] for _,p in computed)*1000.
        check(abs(mm-v)<1.e-12 and mm<=1.5+1.e-12 and all(
              .0<p[j]<=.00005 for _,p in computed),'changed extent or step limit')
    return computed
