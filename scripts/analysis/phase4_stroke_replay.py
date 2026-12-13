"""Counterfactual timing on retained support traces. Never replay a simulator slot."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_stroke_clock as clock
from phase4_stroke_clock import check


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def probe(folder,expected):
    file = folder/'result.json'
    check(sha(file)==expected,'changed motion log')
    pin = re.search(rb'"support_sha256":\s*"([a-f0-9]{64})"',file.read_bytes()).group(1).decode('ascii')
    check(sha(folder/'support.npz')==pin,'changed support trace')
    with np.load(folder/'support.npz',allow_pickle=False) as a:
        return dict(clock.replay(a['nodes'][444:478],a['v']),support=pin)


def cohort(root,version):
    file = ROOT/f'validation/task/phase4_narrow_development_v{version}/stop.json'
    record = read(file)
    check(not record['complete'] and not record['fit'],'not interrupted')
    if version==1:
        earlier = {f"family_{r['family']:03d}":r['acquired'] for r in record['earlier']}
    else:
        earlier = {k:v['acquired'] for k,v in record['earlier'].items()}
    cases = {}
    for name,acq in list(earlier.items())+[(f"family_{record['interrupted']:03d}",record['receipt'])]:
        d = root/'train'/name
        check(sha(d/'acquired.json')==acq,'wrong family')
        receipt = read(d/'acquired.json')
        check(receipt['complete']==(name in earlier),'wrong terminal status')
        for band in range(4):
            for j in range(2):
                slot = f'probe_{band}_{j}'
                # Incomplete families contribute only the four failed traces.
                if not receipt['complete'] and record['cases'][slot]['status']!='rejected':
                    continue
                cases[name+'/'+slot] = probe(d/slot,receipt['files'][slot+'/result.json'])
        print('checked',version,name,flush=True)
    return dict(version=version,stop=sha(file),cases=cases)


def report(roots):
    groups = [cohort(root,i+1) for i,root in enumerate(roots)]
    rows = [case for group in groups for case in group['cases'].values()]
    check([len(g['cases']) for g in groups]==[148,76],'incomplete history')
    peaks = {k:max(r[k] for r in rows) for k in ('peak_um','original_um','residual_um','update_um','step_mm')}
    return dict(scope='Retrospective mechanical displacement only. No new exposures or verified outcomes.',
                source=sha(Path(__file__)),timing=sha(Path(clock.__file__)),groups=groups,
                maximum=peaks,n=len(rows),all_fresh=all(r['all_fresh'] for r in rows))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',nargs=2,type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    doc = report(a.roots)
    with a.out.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(doc,stream,allow_nan=False,indent=2)
        stream.write('\n')
    print(doc['all_fresh'],doc['maximum'],sha(a.out))
