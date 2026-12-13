"""Match the dim and original film P1 traces and verify first-shot availability."""
import argparse
from unittest.mock import patch
from pathlib import Path
import numpy as np

from phase4_material_check import old,ROOT,require,load,emit,sha
import run_phase4_dim_film as live


def compare(root,prior,out):
    film = ROOT/'validation/task/phase4_film_pairs_v1'
    baseline = load(film/'summary.json')
    require(sha(film/'summary.json')==load(live.dark.SPEC)['previous']
            and baseline['lock']==sha(film/'lock.json')
            and load(film/'lock.json')['registration']==sha(film/'registration.json')
            and load(film/'registration.json')['inputs']==sha(prior/'registration.json'),'film drift')
    rows = {}
    for name,case in load(out/'summary.json')['cases'].items():
        row = rows[name] = dict(matched=False)
        if case['outcome']!='completed':
            continue
        a,b = prior/name,root/name
        runs = []
        for d,rec in [(a,baseline['physical'][name]),(b,case)]:
            require(sha(d/'result.json')==rec['result_sha256'],'unbound mechanics')
            r = load(d/'result.json')
            require(sha(d/'support.npz')==r['support_sha256'] and sha(d/'run.json')==r['run_sha256'],
                    'unbound trajectory or views')
            runs.append(r)
        with np.load(a/'support.npz') as x,np.load(b/'support.npz') as y:
            row['trace'] = all(x[k].tobytes()==y[k].tobytes() for k in ('nodes','tcp','u','v','rest'))
        row['mechanical'] = all(runs[0][k]==runs[1][k] for k in ('monitor','tracking','moves',
                                    'tissue','final_sha256','decisions','plain','room_mm'))
        shots = row['pixel_deltas'] = []
        for pair in zip(*(load(d/'run.json')['wide'] for d in (a,b)),strict=True):
            x,y = [r['views'][0] for r in pair]
            require(all(x[k]==y[k] for k in ('seed','pose','K','R','t')) and
                    sha(a/x['file'])==x['sha256'] and sha(b/y['file'])==y['sha256'],'unmatched sensors')
            with np.load(a/x['file']) as p,np.load(b/y['file']) as q:
                shots.append({k:int(np.count_nonzero(p[k]!=q[k])) for k in p.files})
        row['matched'] = row['trace'] and row['mechanical'] and len(shots)==5 and all(
            x['rgb']>0 and all(v==0 for k,v in x.items() if k!='rgb') for x in shots)
    emit(out/'contrast.json',dict(scores=sha(out/'summary.json'),pairs=rows,
         matched=len(rows)==4 and all(r['matched'] for r in rows.values()),qualification=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','inspect'))
    for key in ('root','prior','build','height'):
        p.add_argument(key,type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    plan = live.registration(a.build,a.height)
    with patch.object(old.live,'registration',lambda _:plan):
        if a.stage=='predict':
            old.predict(a.root,a.build,a.out)
        else:
            old.inspect(a.root,a.build,a.out)
            compare(a.root,a.prior,a.out)
