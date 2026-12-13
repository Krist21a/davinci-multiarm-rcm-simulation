"""P1 film evidence: first-shot READ, independently scored real opposite pairs."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_tilt_transfer_check as old
from phase4_tilt_transfer_check import score,load,sha,require,emit,ROOT
import run_phase4_film_pairs as film


def registration(root,build):
    with patch.object(old,'live',film):
        doc = original(root,build)
    doc['sources'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    return doc


original = old.registration


def predict(root,build,out):
    with patch.object(old,'registration',registration):
        old.predict(root,build,out)


def inspect(root,build,out):
    lock = load(out/'lock.json')
    require(lock==dict(predictions=sha(out/'read.json'),registration=sha(out/'registration.json'))
            and load(out/'registration.json')==registration(root,build),'changed prediction or acquisition')
    pred = load(out/'read.json')
    reg = load(root/'registration.json')
    rows = pred['rows']
    require('error' not in pred and pred['registration']==lock['registration']
            and list(rows)==list(reg['cases']) and len(rows)==8,'incomplete binding')
    physical = {}
    for name,row in rows.items():
        d = root/name
        require(row['run_sha256']==sha(d/'run.json'),'changed acquisition')
        info = score.inspect(d,reg,row['narrow'],score.reference_model())
        physical[name] = info
        if info['outcome']!='completed':
            continue
        r = load(d/'result.json')
        for m in r['monitor']:
            require(all(x['node']%24<=5 for x in m['contacts']['psm1']) and
                    all(x['node']%24>=18 for x in m['contacts']['psm3']),'contact beyond tab')
        frames = load(d/'run.json')['wide']
        require(row['shutters']==len(frames)==5,'missing exposure')
        for index,frame in enumerate(frames):
            v = frame['views'][0]
            require(v['seed']==reg['probes'][name]['seed']+index+1 and
                    v['sha256']==sha(d/v['file'])==row['primary'][index]['sha']==row['control'][index]['sha'],
                    'unbound shutter')
    pairs = []
    for i,band in enumerate(reg['acquisition']['bands_m']):
        a,b = [physical[f'probe_{i}_{j}'] for j in (0,1)]
        pair = dict(band_m=band,matched=False)
        if 'actual' in a and 'actual' in b:
            dist = float(np.linalg.norm(np.subtract(a['preclose_fk_m'],b['preclose_fk_m']))*1000)
            same = a['through_three_sha256']==b['through_three_sha256'] and a['blade_commands']==b['blade_commands']
            pair.update(fk_mm=dist,history=same,
                        matched=same and dist<=.15 and {a['actual'],b['actual']}=={'PARTIAL','FULL'})
        for info in (a,b):
            info.pop('blade_commands',None)
            info['legacy_narrow_passed'] = info.pop('passed')
        pairs.append(pair)
    metrics = {}
    for branch in ('primary','control'):
        seq = {n:row[branch] for n,row in rows.items()}
        targets = {n for n,q in seq.items() if len(q)==5 and q[-1]['reply']['action']=='TARGET_CERT'}
        clean = {n for n,v in physical.items() if v.get('actual')=='FULL'}
        partial = {n for n,v in physical.items() if v.get('actual')=='PARTIAL'}
        refs = sum(x[0]['committed'] for x in seq.values() if x)
        below = sum(f['reply']['action']=='BELOW_CERT' for x in seq.values() for f in x[1:4])
        elapsed = [f['elapsed_ms'] for x in seq.values() for f in x]
        metrics[branch] = dict(refs=refs,below=below,clean=len(clean),partial=len(partial),
            clean_targets=len(clean & targets),partial_targets=len(partial & targets),
            worst_ms=max(elapsed,default=None),exposures=len(elapsed),
            usable=all(p['matched'] for p in pairs) and refs==8 and below==24 and len(clean & targets)==4
                   and len(elapsed)==40 and max(elapsed)<=200)
    emit(out/'summary.json',dict(lock=sha(out/'lock.json'),scores=metrics,physical=physical,pairs=pairs,
                                 passed=metrics['primary']['usable'],qualified=False,online=False))
    print(metrics,pairs)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','inspect'))
    p.add_argument('root',type=Path)
    p.add_argument('build',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    (predict if a.stage=='predict' else inspect)(a.root,a.build,a.out)
