"""Estimate one perspective-adjusted scale without any state, narrow input or label."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_wide_axis_replay as baseline
from phase4_wide_axis_replay import (ROOT,rig,sha,read,require,KEYS,prior,summarize,emit,RAW,STATION)
import phase4_wide_scale as axis

ID = 'phase4_wide_scale_v1'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'/baseline.ID
PIN = 'ea1e08742073bc9594ecc11bc1e55ef0b5f689f07b3c214e7d474bce67ba4d60'
previous = dict(OUT=baseline.OUT,axis=baseline.axis,registration=baseline.registration,calibrate=baseline.calibrate)


def registration():
    with patch.multiple(baseline,**previous):
        proof = read(HOME/'summary.json')
        require(sha(HOME/'summary.json')==PIN==sha(baseline.OUT/'summary.json')
                and sha(HOME/'lock.json')==proof['lock'] and sha(HOME/'scores.json')==proof['scores']
                and sha(HOME/'start.json')==read(HOME/'lock.json')['start']
                and sha(HOME/'calibration.json')==read(HOME/'lock.json')['files']['calibration.json']
                and proof['accurate']==11 and not proof['passed'],'changed perspective comparison')
        baseline.verify(proof['lock'])
        plan = baseline.registration()
    ledger = read(STATION)['ledger']
    series = {n:[r['views'][0] for r in v['views']] for n,v in ledger.items()}
    for name,refs in series.items():
        require(len(refs)==5 and refs[0]==plan['station'][name] and all(
            r['pose']==[0,4.5,.088] and r['K']==refs[0]['K']
            and all(np.allclose(r[k],refs[0][k],atol=1.e-9,rtol=0.) for k in ('R','t'))
            and sha(RAW/name/'station'/r['file'])==r['sha256'] for r in refs),'changed pilot sensor')
    paths = [Path(__file__),Path(axis.__file__),*(HOME/k for k in
             ('start.json','lock.json','scores.json','summary.json','calibration.json'))]
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(plan,id=ID,previous_axis=PIN,series=series,
                update='Post-hoc development on the same eight inspected histories. Keep the single '
                       'inverse-depth slope from the earlier four native pilot wide references. Before '
                       'loading the triplets fit one affine relation from the perspective-corrected '
                       'visible height to the measured curved 3D chord across all twenty older pilot '
                       'native wide photographs. No narrow images, labels, stop or guide indices as '
                       'features. Equal weight to all usable sides, at least four observed images and '
                       'a continuous image per history, coverage below 9 and above 23 pixels, positive '
                       'slope and calibration RMS <=0.45 mm. Report every refusal. Withhold if calibration '
                       'fails. Recheck native surface results and individual raw chord conflicts independently '
                       'at every exposure, identical scoring and abstention rules. No new qualification.')


def calibrate(plan):
    station = read(HOME/'calibration.json')['axis']
    samples = []
    for name,refs in plan['series'].items():
        row = []
        for r in refs:
            path = RAW/name/'station'/r['file']
            require(sha(path)==r['sha256'],'changed early shutter')
            with np.load(path,allow_pickle=False) as z:
                values = (z['rgb'],z['native_independent'],z['independent_valid'])
            row.append(axis.fit(values))
        samples.append(row)
    try:
        result = axis.calibration(samples,station)
    except axis.Unreadable:
        if not (OUT/'calibration_refused.json').exists():
            emit(OUT/'calibration_refused.json',dict(samples=samples,passed=False,authority=False))
        raise
    return dict(samples=samples,axis=result)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock')
    args = parser.parse_args()
    with patch.multiple(baseline,axis=axis,registration=registration,calibrate=calibrate,OUT=OUT):
        if args.lock:
            baseline.score(args.lock)
        else:
            baseline.acquire()
