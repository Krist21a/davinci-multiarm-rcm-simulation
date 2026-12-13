"""Verify the interrupted v2 training chain. Keep the last family unscored."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

import phase4_narrow_receipt as receipt
from phase4_narrow_receipt import live,check,read,sha,put,blind


def failure(folder):
    # Extract only the mechanical failure, target and support evidence.
    raw = (folder/'result.json').read_text(encoding='utf8')
    check(re.search(r'"error":\s*"stale mechanical target"',raw) and
          re.search(r'"phase":\s*"approach"',raw),'unrecognized failure')
    pin = re.search(r'"support_sha256":\s*"([a-f0-9]{64})"',raw).group(1)
    record = json.loads(re.search(r'"refresh":\s*(\{[^}]*\})',raw).group(1))
    check(pin==sha(folder/'support.npz'),'changed motion')
    with np.load(folder/'support.npz',allow_pickle=False) as f:
        g,v,u = f['nodes'],f['v'],f['u']
    check(g.shape==(478,14,24,3),'wrong incident window')
    points = (g[:,6,11]+g[:,7,12])*.5-.0001*v
    start,opened,end = points[[444,462,477]]
    target,rebuilt = live.fixture.refresh(start,opened,v)
    check(all(np.allclose(record[k],rebuilt[k],atol=1e-10,rtol=0) for k in rebuilt),'refresh drift')
    residual = float(np.linalg.norm(end-target)*1e6)
    check(residual>=50.,'unexplained stop')
    axes = np.column_stack([u,v,np.cross(u,v)])
    return dict(support=pin,stopped_step=478,reason='stale mechanical target',
                opening_um=record['drift_um'],adjust_um=record['adjust_um'],
                original_um=float(np.linalg.norm(end-start)*1e6),residual_um=residual,
                displacement_uvn_um=((points[462:]-start)@axes*1e6).tolist())


def report(root,build,height,pin):
    reg = live.checked(build,height)
    pred,labels = (root/'analysis'/('train-'+s) for s in ('pred','audit'))
    ids = blind.cohorts()['train']
    check(ids[9]==18 and not any((root/s).exists() for s in ('evaluation','calibration'))
          and not (root/'analysis/train.json').exists() and not (labels/'audit.json').exists()
          and not (pred/'lock.json').exists() and not list(pred.glob('family_018*'))
          and not list(labels.glob('family_018*')) and
          sorted(f.name for f in (root/'train').glob('family_*'))==[f'family_{i:03d}' for i in ids[:10]],
          'unexpected stage')
    previous,items,files = pin,[],{}
    for i in ids[:9]:
        name = f'family_{i:03d}'
        seal = live.audit.check_training(pred,i)
        r = live.audit.verified_family(labels,pred,'train',i,seal)
        plan = live.family_plan(build,height,reg,i)
        previous = receipt.verify_family(root,'train',name,r,previous,plan)
        items.append(r)
        files[name] = dict(prediction=seal,acquired=previous,audit=sha(labels/(name+'.json')))
    folder = root/'train/family_018'
    partial = read(folder/'acquired.json')
    plan = live.family_plan(build,height,reg,18)
    check(partial['previous']==previous and not partial['complete'] and partial['family']==18
          and partial['schedule']==pin and partial['split']=='train' and read(folder/'registration.json')==plan
          and all(sha(folder/k)==h for k,h in partial['files'].items()),'incident receipt drift')
    result = read(folder/'outcomes.json')
    check(set(result)==set(blind.NAMES),'missing case')
    cases = {}
    for name in blind.NAMES:
        state = result[name]
        frames = [f.stem for f in sorted((folder/name).glob('0*.npz'))]
        failed = name in blind.NAMES[4:]
        check(state==('rejected' if failed else 'completed') and
              frames==blind.SHOTS[:6 if failed else 10],'unexpected interruption')
        cases[name] = dict(status=state,exposures=len(frames),eligible=False,
                           band_m=plan['probes'][name]['band'])
        if failed:
            cases[name]['motion'] = failure(folder/name)
    return dict(schedule=pin,source=sha(Path(__file__)),verifier=sha(Path(receipt.__file__)),
                cohort='train',complete=False,earlier=files,mechanical=receipt.mechanical(items),
                interrupted=18,receipt=sha(folder/'acquired.json'),cases=cases,
                fit=False,calibration=False,evaluation=False,qualified=False,online=False)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','build','height','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--pin',required=True)
    args = p.parse_args()
    with live.revision(args.pin):
        doc = report(args.root,args.build,args.height,args.pin)
        put(args.out,doc)
        print('interrupted',doc['interrupted'],doc['mechanical'],sha(args.out))
