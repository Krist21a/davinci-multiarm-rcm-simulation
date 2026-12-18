"""Independently reconstruct the earlier direction gate and the new once-only third plan."""
from pathlib import Path
from unittest.mock import patch

import phase4_reference_control as reference
import phase4_third_placement as live
from phase4_reference_control import audit,sha,check
from phase4_third_placement import KEYS
from phase4_chain_direction import distance
import numpy as np


def compare(d,station,model,limits,protocol,settings):
    c = d['cycles']['2']
    # Keep the V14 approach comparison scoped to the original, pre-fit optical decision.
    before = dict(images={k:c['images'][k] for k in KEYS},approach=c['approach'])
    inputs = dict(cycles={'2':before},observations=dict(settled=d['observations']['settled']),
                  **{k:d[k] for k in KEYS})
    args = station,model,limits,protocol,settings
    try:
        old = live.previous.near(inputs,2,*args)
    except ValueError:
        old = None
    history = dict(inputs,cycles={'2':dict(before,near=old)})
    comparison = audit.compare(history,*args)
    try:
        plan = live.near(inputs,2,*args)
    except ValueError as exc:
        check('near' not in c and 'proof' not in c,'continued after failed fit')
        return dict(previous=comparison,planned=False,reason=str(exc))
    check(plan==c.get('near') and old is not None and comparison['combined']['ok'],'unverified proposal')
    base = old['candidates'][-1]
    candidate = plan['candidates'][-1]
    obs,ref = live.observation(inputs,station,model)
    check(candidate==live.fit.fit(base,obs,ref,model,limits,settings,live.MODE)
          and plan['direction']==old['direction'],'unmatched fit')
    moved = distance(*(model.pose(np.array(p['start_q']))[:,3] for p in (base,candidate)))
    stage = c.get('proof')
    if stage:
        check(stage['placement']['mode']==live.MODE and stage['placement']['sources']==candidate['sources']
              and stage['placement']['staged']==stage['ids'][2:4] and stage['end_q']==candidate['hypothetical_q'],
              'different post-move target')
    return dict(previous=comparison,planned=True,mode=candidate['fitted'],sources=candidate['sources'],
                moved_mm=moved,travel_mm=candidate['travel_mm'],loss_mm=candidate['loss_mm'],
                staged=bool(stage),clearance_mm=candidate['clearance_mm'])


def summarize(rows,batch):
    # V14 required equality with the old pre-fit command. Verify that gate separately
    # above and enforce the changed command and its own two new exposures below.
    with patch.object(reference,'SUMMARY',audit.previous.summarize):
        report = reference.summarize(rows,batch)
    seen = fitted = staged = exact = complete = 0
    for row in rows.values():
        evidence = row['hold'].get(KEYS[-1],{}).get('third_fit')
        near = row['directions'].get('third_near')
        if not evidence:
            check(not near and row['closures']<=2,'unverified third command')
            continue
        seen += 1
        check(evidence['planned']==bool(near) and all(row['hold'][k]['functional'] for k in KEYS),
              'unverified third observations')
        if not near:
            check(bool(evidence['reason']) and row['closures']<=2,'continued after refusal')
            continue
        prior = evidence['previous']
        check(evidence['mode']==live.MODE and evidence['loss_mm']==0. and prior['combined']['ok']
              and prior['digests']==evidence['sources'][1:] and len(set(evidence['sources']))==3
              and near['assessment']=='cross' and near['drift_deg']==prior['combined']['drift_deg']
              and len(near['group_drift_deg'])==5 and max(near['group_drift_deg'])<=2.
              and .2<=evidence['travel_mm']<=2. and evidence['clearance_mm']>=.40
              and evidence['moved_mm']>0. and evidence['staged']==('third_stage' in row['directions'])
              and (evidence['staged'] or row['closures']<=2),'different third evidence')
        fitted += 1
        staged += int(evidence['staged'])
        exact += int(row['closures']>=3 and row['damage']['events'][2]['exact'])
        complete += int(row['verified'])
    return dict(report,fit_pairs=seen,fitted=fitted,fit_staged=staged,fit_exact=exact,
                fit_completed=complete,fit_reader=sha(Path(__file__)),
                passed=report['passed'] and fitted==staged==exact==complete==4)


def score(exp,pin):
    batch = exp.read(exp.OUT/'registration.json')
    args = batch['station'],*exp.first.reach.constants(),batch['binding']['settings']

    def support(d,extended,nodes,held):
        audit.previous.support(d,extended,nodes,held)
        if all(d.get(k,{}).get('consumed') for k in KEYS):
            check(all(d['cycles']['2']['images'][k]['result']==extended['2']['images'][k]['result']
                      for k in KEYS),'different optical input')
            held[KEYS[-1]]['third_fit'] = compare(d,*args)

    with (patch.multiple(audit.original,terminal_support=support,summarize=summarize),
          patch.object(audit.original.timing,'paired_decisions',reference.paired)):
        audit.original.score(exp,pin)
