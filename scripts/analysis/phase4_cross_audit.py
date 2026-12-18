"""Attribute third closed placements to observation grouping and joint planning separately."""
from functools import partial
from pathlib import Path
from unittest.mock import patch

import phase4_approach_live as early
import phase4_cross_live as live
import phase4_paired_return_audit as previous
from phase4_paired_return_audit import original,sha,check,predict

KEYS = early.tags(2)[:2]
MODES = ('baseline','single','cross','combined')


def compare(d,station,model,limits,protocol,settings):
    cycle = d['cycles']['2']
    args = d,2,station,model,limits,protocol,settings
    result = dict(digests=[d[k]['digest'] for k in KEYS])
    plans = {}
    methods = (early.ORIGINAL,early.near,partial(live.paired.near,mode=live.MODE,shared=False),live.near)
    for mode,method in zip(MODES,methods,strict=True):
        try:
            proof = method(*args)
        except ValueError as exc:
            result[mode] = dict(ok=False,reason=str(exc))
        else:
            check(proof['digests']==result['digests'],'unbound third observation')
            plans[mode] = proof
            choice = proof['candidates'][-1]
            result[mode] = dict(ok=True,drift_deg=proof['direction']['drift_deg'],
                                basis=choice['basis'],bisector=choice.get('bisector',False))
    check(plans.get('combined')==cycle.get('near'),'different placement or refusal')
    overlap = list(plans.values())
    check(all(dict(p,direction=overlap[0]['direction'])==overlap[0] for p in overlap),
          'different proposal at a shared placement')
    if 'cross' in plans:
        check(plans.get('combined')==plans['cross'],'replaced a feasible plan')
    return result


def summarize(rows,batch):
    report = previous.summarize(rows,batch)
    counts = dict.fromkeys(MODES,0)
    gained = lost = shared = bisectors = third_exact = complete = total = 0
    for row in rows.values():
        pair = row['hold'].get(KEYS[1],{}).get('cross_pair')
        placed = row['directions'].get('third_near')
        if pair is None:
            check(not placed and row['closures']<=2,'missing direction comparison')
            continue
        total += 1
        check(len(pair['digests'])==len(set(pair['digests']))==2 and
              all(row['hold'][k]['functional'] for k in KEYS) and
              pair['combined']['ok']==bool(placed),'incomplete direction comparison')
        for mode in MODES:
            r = pair[mode]
            check(type(r['ok']) is bool and (0.<=r['drift_deg']<=2. if r['ok'] else bool(r['reason'])),
                  'unbound verdict')
            counts[mode] += int(r['ok'])
        final = pair['combined']
        check(not pair['cross']['ok'] or pair['cross']==final,'inconsistent joint plan')
        gained += int(final['ok'] and not pair['baseline']['ok'])
        lost += int(not final['ok'] and pair['baseline']['ok'])
        if not placed:
            continue
        check(placed['assessment']==live.MODE and len(placed['group_drift_deg'])==5 and
              all(0.<=a<=2. for a in placed['group_drift_deg']) and placed['drift_deg']==final['drift_deg']
              and (final['basis']=='joint')==(not pair['cross']['ok']) and
              (not final['bisector'] or final['basis']=='joint'),'unsupported placement')
        if final['basis']=='joint':
            check(pair['cross']['reason']=='no feasible shared blade direction','bad joint trigger')
            shared += 1
            bisectors += int(final['bisector'])
            third_exact += int(row['closures']>=3 and row['damage']['events'][2]['exact'])
            complete += int(row['verified'])
    return dict(report,approach_pairs=total,placement_counts=counts,gained_v10=gained,lost_v10=lost,
                third_joint=shared,third_bisector=bisectors,shared_exact=third_exact,
                shared_complete=complete,approach_reader=sha(Path(__file__)))


def score(exp,pin):
    batch = exp.read(exp.OUT/'registration.json')
    args = batch['station'],*exp.first.reach.constants(),batch['binding']['settings']

    def support(d,extended,nodes,held):
        previous.support(d,extended,nodes,held)
        if all(d.get(k,{}).get('consumed') for k in KEYS):
            check(all(d['cycles']['2']['images'][k]['result']==extended['2']['images'][k]['result']
                      for k in KEYS),'different approach readings')
            held[KEYS[-1]]['cross_pair'] = compare(d,*args)

    with patch.multiple(original,terminal_support=support,summarize=summarize):
        original.score(exp,pin)
