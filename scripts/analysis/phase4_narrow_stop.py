"""Archive the interrupted training cohort. No grading of its unsealed family."""
import argparse
from pathlib import Path
import re

import numpy as np

import phase4_narrow_audit as audit
from phase4_narrow_audit import PIN,cohorts,check,put,sha,read


def changes(nodes,v):
    # 420 monitored steps through the second hold, then 25 to WORK,
    # 15 positioning, three for jaw opening and 15 before the third close.
    check(len(nodes)==478 and nodes.shape[1:]==(14,24,3),'wrong stop time')
    front = .5*(nodes[:,6,11]+nodes[:,7,12])
    original,closed,opened,final = front[[444,459,462,477]]
    u = opened-original
    limited = original+u*min(1.,.0000125/max(1e-14,np.linalg.norm(u)))
    start = original-.002*v
    delta = limited-start
    candidate = start+delta*min(1.,.002/np.linalg.norm(delta))
    def um(x):
        return float(1e6*np.linalg.norm(x))
    return dict(stale_um=um(final-original),at_closed_um=um(closed-original),
                at_open_um=um(u),refresh_um=um(candidate-original),residual_um=um(final-candidate),
                step_um=um(candidate-start))


def report(raw,pred,labels,out):
    ids = cohorts()['train']
    entries = []
    previous = PIN
    history = []
    for i in ids[:18]:
        name = f'family_{i:03d}'
        path = raw/'train'/name/'acquired.json'
        check(read(path)['previous']==previous and read(path)['complete'],'broken acquisition')
        sealed = audit.check_training(pred,i)
        r = audit.verified_family(labels,pred,'train',i,sealed)
        check(r['acquired']==sha(path),'training receipt drift')
        previous = sha(path)
        clouds = np.load(labels/(name+'.npy'),allow_pickle=False)
        dist = [audit.separation(x,[y[k] for y in history]) for k,x in enumerate(clouds)]
        history.append(clouds)
        calls = [q for ep in r['episodes'] for q in ep['reviews']]
        entries.append(dict(family=i,acquired=previous,prediction_lock=sealed,scoring=sha(labels/(name+'.json')),
                            matched=sum(p['matched'] for p in r['pairs']),loads_ok=r['loads_ok'],
                            nearest_prior_mm=dist,reads=len(calls),correct=sum(q['correct'] for q in calls),
                            max_ms=max(q['ms'] for q in calls)))
    d = raw/'train'/'family_036'
    receipt = read(d/'acquired.json')
    check(receipt['previous']==previous and receipt['schedule']==PIN
          and receipt['family']==ids[18]==36 and not receipt['complete']
          and not any((pred/k).exists() for k in ('family_036.lock.json','lock.json'))
          and not (raw/'calibration').exists() and not (raw/'evaluation').exists(),
          'unexpected continuation')
    for file,h in receipt['files'].items():
        check(sha(d/file)==h,'changed interrupted input')
    cases = {}
    for name,status in sorted(read(d/'outcomes.json').items()):
        folder = d/name
        files = [p.name for p in folder.glob('0*.npz')]
        item = cases[name] = dict(status=status,exposures=len(files),eligible=False)
        if status!='rejected':
            check(status=='completed' and len(files)==10,'unclassified stop')
            continue
        # Only the mechanical failure and support pin are needed. Do not
        # consult structural endpoints from the incomplete family.
        text = (folder/'result.json').read_text(encoding='utf8')
        pin = re.search(r'"support_sha256":\s*"([a-f0-9]{64})"',text).group(1)
        check(re.search(r'"error":\s*"stale mechanical target"',text) and
              sha(folder/'support.npz')==pin and len(files)==6,'unknown failure')
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            item.update(support=pin,stop='stale mechanical target',diagnostic=changes(z['nodes'],z['v']))
    check(len(cases)==8 and sum(x['status']=='rejected' for x in cases.values())==4,'size mismatch')
    put(out,dict(schedule=PIN,source_sha256=sha(Path(__file__)),cohort='train',complete=False,
                 earlier=entries,interrupted=36,receipt=sha(d/'acquired.json'),cases=cases,
                 inference='No optical or structural grade on family 36. Offline displacement estimate only.',
                 fit=False,calibration=False,evaluation=False,qualified=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','pred','labels','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    report(a.raw,a.pred,a.labels,a.out)
