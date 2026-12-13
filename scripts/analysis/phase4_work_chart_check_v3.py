"""Fit two exposure-range offsets only on the original two calibration trials."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import phase4_work_chart_check_v2 as prior
from phase4_work_chart_check_v2 import initial,ROOT,read,require,sha
import phase4_work_chart_v3 as corrected

V2 = ROOT/'validation/task/phase4_work_chart_v2'
V1 = initial.fresh.V1
FIT = ('fit_0','fit_1')
legacy = initial.old


def setup(root):
    r = prior.setup(root)
    previous = read(V2/'summary.json')
    require(sha(V2/'summary.json')=='09dcc1e3b35ccc408e7ba004f140f74b18d3420784bdecddac1e404bf2e0fbe2'
            and previous['lock']==sha(V2/'lock.json')
            and all(sha(V2/k)==v for k,v in read(V2/'lock.json').items())
            and not previous['passed'],'prior receipt changed')
    for p in (V2/'summary.json',Path(prior.__file__),Path(__file__),Path(corrected.__file__)):
        r['sources'][p.relative_to(ROOT).as_posix()] = sha(p)
    r['bias'] = 'Estimate tip and point residuals in material axes on fit_0 and fit_1 only. '
    r['bias'] += 'Optical separation 0.4..1.4 or 4..<13 mm only. No frame index, interpolation or changed gates.'
    return r


def fit(training,out):
    previous = read(V1/'fit.json')
    require(sha(V1/'fit.json')==read(initial.fresh.SPEC)['fit_sha256'] and
            tuple(previous['fit_runs'])==FIT,'unverified training slots')
    errors = {'near':[],'remote':[]}
    for name in FIT:
        d = training/name
        run = read(d/'run.json')
        require(sha(d/'run.json')==previous['fit_runs'][name],'wrong training files')
        for j,k in enumerate(initial.EXPOSURES):
            p = d/(k+'.npz')
            obs = corrected.prior.observe(*legacy.sensor(p),previous['offsets'])
            state,B = corrected.coordinates(obs)
            mark = corrected.prior.landmark(obs)
            require(state in errors and mark is not None,'unobservable calibration')
            log = run['aux'] if k.startswith('aux/') else run
            pose = log['captures'][Path(k).name]
            key = f'{2*(j//2+1):03d}_work'
            _,actual,_,_ = legacy.labels(d,run,k,sha(p))
            _,_,_,next_frame = legacy.labels(d,run,key,run['captures'][key]['sha256'])
            goal = np.array(pose['cam_R']).T@(next_frame['tcp'][:,3]-pose['cam_t'])
            errors[state].append([1000*B.T@(goal-mark['point_m']),1000*B.T@(actual-obs['tip_m'])])
    offsets = {}
    for state,vectors in errors.items():
        require(len(vectors)==8,'incomplete calibration')
        point,tip = np.mean(vectors,axis=0)
        require(max(np.linalg.norm(point),np.linalg.norm(tip))<=.15,'excessive bias')
        offsets[state] = dict(point_mm=point.tolist(),tip_mm=tip.tolist())
    out.mkdir(parents=True,exist_ok=False)
    initial.write(out/'fit.json',dict(inputs=previous['fit_runs'],offsets=offsets,
                  sources={p.relative_to(ROOT).as_posix():sha(p) for p in
                  (Path(__file__),Path(corrected.__file__),Path(corrected.prior.__file__),V1/'fit.json')}))


def run(root,params,out,stage):
    calibration = read(params/'fit.json')
    require(all(sha(ROOT/k)==v for k,v in calibration['sources'].items())
            and calibration['inputs']==read(V1/'fit.json')['fit_runs'],'calibration changed')
    def registration(path):
        return dict(setup(path),fit_sha256=sha(params/'fit.json'),calibration=calibration)
    def apply(rgb,z,valid,offsets):
        return corrected.calibrated(rgb,z,valid,offsets,calibration['offsets'])
    # Keep v2 intact. The archived checker only calls this adapter's
    # observe and landmark. Its other attributes bind the inherited optics.
    from types import SimpleNamespace
    adapter = SimpleNamespace(__file__=corrected.prior.__file__,tip=corrected.prior.tip,
                              observe=apply,landmark=corrected.landmark)
    with patch.object(initial,'chart',adapter),patch.object(initial,'setup',registration):
        (initial.predict if stage=='predict' else initial.score)(root,out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('fit','predict','score'))
    p.add_argument('root',type=Path)
    p.add_argument('--params',type=Path,required=True)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.stage=='fit':
        fit(a.root,a.params)
    else:
        run(a.root,a.params,a.out,a.stage)
