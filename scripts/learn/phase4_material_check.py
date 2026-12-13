"""Test the same frozen READ and compare dose-matched native RGB-D controls."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_tilt_transfer_check as old
from phase4_tilt_transfer_check import ROOT,require,load,emit,sha
import run_phase4_material as live

STATIONS = ROOT/'validation/task/phase4_station_v1'


def compare(root,prior,out):
    data = load(out/'summary.json')
    original = load(STATIONS/'registration.json')
    require(sha(STATIONS/'summary.json')=='fb26075991cf1d75f7bb22612d86851b64941f8f395fc320c7908d9af6dd21bb'
            and sha(STATIONS/'read.json')==load(STATIONS/'summary.json')['sha256']
            and sha(STATIONS/'registration.json')==load(STATIONS/'read.json')['registration_sha256']
            and sha(prior/'registration.json')==original['registration_sha256'],'control drift')
    rows = {}
    for name, case in data['cases'].items():
        known = original['ledger'][name]
        ref,d = prior/name,root/name
        require(sha(ref/'result.json')==known['result_sha256'] and
                sha(d/'result.json')==case['result_sha256'],'unbound mechanical evidence')
        left,right = [load(folder/'result.json') for folder in (ref,d)]
        row = rows[name] = dict(matched=False)
        if case['outcome']!='completed':
            continue
        for folder,r in ((ref,left),(d,right)):
            require(sha(folder/'support.npz')==r['support_sha256'],'support changed')
        with np.load(ref/'support.npz') as a,np.load(d/'support.npz') as b:
            row['trace'] = all(a[k].tobytes()==b[k].tobytes() for k in ('nodes','tcp','u','v','rest'))
        row['mechanical'] = all(left[k]==right[k] for k in ('monitor','tracking','moves','tissue',
                                                            'final_sha256','decisions','plain','room_mm'))
        shots = []
        for o,n in zip(known['views'],load(d/'run.json')['wide'],strict=True):
            prev,now = o['views'][0],n['views'][0]
            files = [ref/'station'/prev['file'],d/now['file']]
            require(sha(files[0])==prev['sha256'] and sha(files[1])==now['sha256']
                    and prev['seed']==now['seed'] and prev['pose']==now['pose'],'wrong pair')
            with np.load(files[0]) as a,np.load(files[1]) as b:
                diff = {k:int(np.count_nonzero(a[k]!=b[k])) for k in a.files}
            shots.append(diff)
        row['pixel_deltas'] = shots
        row['matched'] = row['trace'] and row['mechanical'] and len(shots)==5 and all(
            x['rgb']>0 and all(v==0 for k,v in x.items() if k!='rgb') for x in shots)
    emit(out/'contrast.json',dict(scores=sha(out/'summary.json'),pairs=rows,
         matched=all(r['matched'] for r in rows.values()),qualification=False))
    print('Exact depth and mechanics',all(r['matched'] for r in rows.values()))


def run(a):
    plan = live.registration(a.build,a.height)
    with patch.object(old.live,'registration',lambda _:plan):
        if a.stage=='predict':
            old.predict(a.root,a.build,a.out)
        else:
            old.inspect(a.root,a.build,a.out)
            compare(a.root,a.prior,a.out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','inspect'))
    for key in ('root','prior','build','height'):
        p.add_argument(key,type=Path)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
