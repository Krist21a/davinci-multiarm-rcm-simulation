"""Fit the lower end contour on the same two optical preparations, with held-out checks."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

import phase4_closed_span_replay as history
from phase4_closed_span_replay import ROOT, prior, archive, legacy, read, write, require, sha, transfer
import phase4_closed_cap as sensor

ID = 'phase4_closed_cap_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
HOME = ROOT/'validation/task'/ID
FAILED = history.HOME/'replay'


def registration():
    plan = read(SPEC)
    start = read(FAILED/'start.json')
    result = read(FAILED/'summary.json')
    require(plan['id']==ID and plan['previous']==sha(FAILED/'summary.json') and not result['passed']
            and sha(FAILED/'scores.json')==result['scores'] and sha(FAILED/'lock.json')==result['lock']
            and sha(FAILED/'start.json')==read(FAILED/'lock.json')['start'] and start['sources']==history.sources()
            and sha(transfer.HOME/'summary.json')==plan['first_transfer'],'missing prior evidence')
    inputs = read(prior.HOME/'fit.json')['inputs']
    require(list(inputs)==['fit_0','fit_1'] and len(prior.FRAMES)==8,'changed calibration split')
    files = [Path(__file__),Path(sensor.__file__),Path(sensor.original.__file__),SPEC,prior.HOME/'fit.json',
             FAILED/'summary.json',FAILED/'lock.json',FAILED/'start.json',FAILED/'scores.json']
    return dict(protocol=plan,frames=prior.FRAMES,inputs=inputs,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def fit(examples):
    repeats = Counter(obs[2].tobytes() for _,obs,_ in examples)
    x,y = [],[]
    for point,obs,_ in examples:
        pixels = obs[2]
        basis,height = sensor.features(pixels,point)
        w = repeats[pixels.tobytes()]**-.5
        x.append(basis*w)
        y.append(height*w)
    model,_,rank,_ = np.linalg.lstsq(np.vstack(x),np.concatenate(y),rcond=None)
    require(rank==7 and np.isfinite(model).all(),'insufficient contour variation')
    return model.tolist()


def calibrate(root,out):
    start = registration()
    out.mkdir(parents=True,exist_ok=False)
    write(out/'start.json',start)
    profile = prior.camera.calibration()
    constants = archive.constants()
    groups,checks = {},{}
    for name,pin in start['inputs'].items():
        folder = root/name
        require(sha(folder/'run.json')==pin,'changed optical preparation')
        log = read(folder/'run.json')
        examples = groups[name] = []
        records = checks[name] = []
        for key in start['frames']:
            path = folder/(key+'.npz')
            jaw,tcp,_,_ = legacy.labels(folder,log,key,sha(path))
            image = legacy.sensor(path)
            reading = prior.camera.BASE(image,constants)
            require(jaw==reading['jaw']=='closed','wrong jaw')
            row = dict(key=key,observed=False,ok=False)
            records.append(row)
            try:
                ref = sensor.contour.datum(*image,36)
                obs = sensor.landmarks(image,ref,reading['tip_m'],profile)
                sensor.features(obs[2],tcp*1000.)
            except ValueError:
                continue
            row['observed'] = True
            examples.append((tcp*1000.,obs,reading['tip_m']))
    if all(len(items)==8 for items in groups.values()):
        for test,train in [('fit_0','fit_1'),('fit_1','fit_0')]:
            coefficients = fit(groups[train])
            for row,(point,obs,rough) in zip(checks[test],groups[test],strict=True):
                try:
                    result = sensor.solve(obs,rough,profile,coefficients)
                except ValueError:
                    continue
                err = archive.distance(point*.001,result['tip_m'])
                row.update(error_mm=err,ok=err<.05,cap=result['cap'],
                           distal_mm=archive.distance(point*.001,result['distal_m']))
    passed = all(x['ok'] for items in checks.values() for x in items)
    result = dict(start=sha(out/'start.json'),checks=checks,passed=passed,
                  coefficients=fit(groups['fit_0']+groups['fit_1']) if passed else None)
    write(out/'fit.json',result)
    print('fit',sha(out/'fit.json'),passed,flush=True)
    for k,items in checks.items():
        print(k,[round(x.get('error_mm',-1.),5) if x['observed'] else None for x in items])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.root,args.out)
