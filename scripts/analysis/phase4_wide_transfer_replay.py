"""Known pilot cross-calibration. Wide-only evaluation on the earlier passive triplet set."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_wide_scale_replay as scale
from phase4_wide_scale_replay import (ROOT,rig,sha,read,require,KEYS,summarize,emit,RAW,STATION,baseline)
import phase4_wide_transfer as axis
import phase4_native_pixels as fine

ID = 'phase4_wide_transfer_v1'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'/scale.ID
PIN = '50f75095be059983542f1785ed2c905365971bbbebbf7daaed3ddf673694ccbe'
PAIRS = ROOT/'validation/task/phase4_coaxial_v1/registration.json'
CAL = HOME/'calibration.json'


def registration():
    result = read(HOME/'summary.json')
    plan = read(HOME/'start.json')
    lock = read(HOME/'lock.json')
    require(sha(HOME/'summary.json')==PIN==sha(scale.OUT/'summary.json')
            and result['lock']==sha(HOME/'lock.json') and result['scores']==sha(HOME/'scores.json')
            and lock['start']==sha(HOME/'start.json') and lock['files']['calibration.json']==sha(CAL)
            and all(sha(scale.OUT/k)==v for k,v in lock['files'].items()) and result['accurate']==15
            and not result['passed'] and result['surface_passed']
            and all(sha(ROOT/k)==v for k,v in plan['sources'].items()),'changed scale comparison')
    baseline.prior.trial.verify(baseline.prior.entry.TRIPLET)
    pairs = read(PAIRS)['pairs']
    require(sha(PAIRS)==read(PAIRS.with_name('lock.json'))['registration']
            and list(pairs)==list(plan['series']) and sha(STATION)==baseline.STATION_PIN,
            'changed pilot schedule')
    for name,images in pairs.items():
        folder = RAW/name
        ledger = read(STATION)['ledger'][name]
        require(sha(folder/'result.json')==ledger['result_sha256']
                and sha(folder/'run.json')==read(folder/'result.json')['run_sha256'],'changed pilot')
        captures = read(folder/'run.json')['captures']
        for ref,meta in zip(images,plan['series'][name],strict=True):
            shot = captures[ref['key']]
            require(sha(folder/(ref['key']+'.npz'))==shot['sha256']==ref['narrow']
                    and meta['sha256']==ref['wide']==sha(folder/'station'/meta['file'])
                    and shot['stamp']==ref['stamp'] and all(np.allclose(shot['cam_'+k],meta[k],rtol=0.,
                    atol=1.e-9) for k in ('R','t')),'unpaired calibration')
    paths = [Path(__file__),Path(axis.__file__),Path(fine.__file__),ROOT/'scripts/vision/phase4_span.py',
             Path(scale.__file__),PAIRS,PAIRS.with_name('lock.json'),*(HOME/k for k in
             ('start.json','lock.json','scores.json','summary.json','calibration.json'))]
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(plan,id=ID,previous_scale=PIN,pairs=pairs,
                transfer='New post-hoc calibration only. Replace the previous scale fit with a single shared '
                         'least-squares model of narrow optical length from wide projected height, measured '
                         'recession relative to both flanks and curved depth chord, plus intercept. All '
                         'observed sides in 20 older synchronous pilot pairs, at least 4 pairs per pilot. '
                         'Preserve every unavailable pair. No truth inputs. Evaluate residual RMS on each '
                         'pilot omitted in turn. Require each and the pooled fit <=0.45 mm before any '
                         'triplet distance. No selection. Recheck each estimate against its raw chord '
                         'within 1 mm. No new narrow observation at inference. Related histories prevent '
                         'any claim of independent review or certification. Keep all previous acceptance '
                         'criteria and report failed controls, chronology and partial endpoints separately.')


def calibrate(plan):
    previous = read(CAL)
    station = read(scale.HOME/'calibration.json')['axis']
    pairs = []
    for refs,(name,views) in zip(previous['samples'],plan['pairs'].items(),strict=True):
        row = []
        for wide,ref in zip(refs,views,strict=True):
            path = RAW/name/(ref['key']+'.npz')
            require(sha(path)==ref['narrow'],'changed narrow aperture')
            with np.load(path,allow_pickle=False) as z:
                require(set(z.files)=={'rgb','depth','valid'},'non-optical payload')
                images = tuple(z[k] for k in ('rgb','depth','valid'))
            try:
                optical = fine.measure(*fine.regions(*images),'projected')
                lengths = [b['length_mm'] for b in optical['banks']]
            except axis.Unreadable:
                lengths = None
            row.append(dict(wide=wide,narrow_mm=lengths))
        pairs.append(row)
    model = axis.calibration(pairs,station)
    if not model['usable']:
        emit(OUT/'calibration_refused.json',dict(samples=pairs,axis=model,authority=False))
        raise ValueError('optical calibration rejected')
    return dict(samples=pairs,axis=model)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock')
    args = parser.parse_args()
    with patch.multiple(baseline,axis=axis,registration=registration,calibrate=calibrate,OUT=OUT):
        if args.lock:
            baseline.score(args.lock)
        else:
            baseline.acquire()
