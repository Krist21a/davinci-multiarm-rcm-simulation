"""Compare the early direction decision on identical original image pairs, including refusals."""
from pathlib import Path
from unittest.mock import patch

import phase4_approach_live as approach
import phase4_paired_return_audit as previous
from phase4_paired_return_audit import original,sha,check,predict

KEYS = approach.tags(2)[:2]


def compare(d,station,model,limits,protocol,settings):
    cycle = d['cycles']['2']
    args = d,2,station,model,limits,protocol,settings
    result = dict(digests=[d[k]['digest'] for k in KEYS])
    plans = {}
    for mode,read in (('prior',approach.ORIGINAL),('early',approach.near)):
        try:
            plans[mode] = read(*args)
        except ValueError as exc:
            result[mode] = dict(ok=False,reason=str(exc))
        else:
            proof = plans[mode]
            check(proof['digests']==result['digests'],'unbound approach')
            result[mode] = dict(ok=True,drift_deg=proof['direction']['drift_deg'])
    check(plans.get('early')==cycle.get('near'),'unreproduced third placement or refusal')
    if len(plans)==2:
        check(dict(plans['early'],direction=plans['prior']['direction'])==plans['prior'],
              'changed movement on common placement')
    return result


def summarize(rows,batch):
    report = previous.summarize(rows,batch)
    pairs = []
    for row in rows.values():
        mark = row['hold'].get(KEYS[-1],{}).get('early_pair')
        placed = row['directions'].get('third_near')
        if mark is None:
            check(not placed and row['closures']<=2,'missing placement comparison')
            continue
        check(len(set(mark['digests']))==2 and all(row['hold'][k]['functional'] for k in KEYS)
              and mark['early']['ok']==bool(placed) and (not placed or
              placed['drift_deg']==mark['early']['drift_deg']),'incomplete early comparison')
        for m in (mark['early'],mark['prior']):
            check(type(m['ok']) is bool and (0.<=m['drift_deg']<=2. if m['ok'] else bool(m['reason'])),
                  'invalid direction verdict')
        pairs.append(mark)
    return dict(report,approach_pairs=len(pairs),prior_ready=sum(m['prior']['ok'] for m in pairs),
                early_ready=sum(m['early']['ok'] for m in pairs),
                early_gained=sum(m['early']['ok'] and not m['prior']['ok'] for m in pairs),
                early_lost=sum(m['prior']['ok'] and not m['early']['ok'] for m in pairs),
                approach_reader=sha(Path(__file__)))


def score(exp,pin):
    batch = exp.read(exp.OUT/'registration.json')
    args = batch['station'],*exp.first.reach.constants(),batch['binding']['settings']

    def support(d,extended,nodes,held):
        previous.support(d,extended,nodes,held)
        if all(d.get(k,{}).get('consumed') for k in KEYS):
            check(all(d['cycles']['2']['images'][k]['result']==extended['2']['images'][k]['result']
                      for k in KEYS),'changed approach pixels')
            held[KEYS[-1]]['early_pair'] = compare(d,*args)

    with patch.multiple(original,terminal_support=support,summarize=summarize):
        original.score(exp,pin)
