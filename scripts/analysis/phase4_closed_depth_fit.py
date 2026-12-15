"""Calibrate an additional visible metal strip on the original two preparations."""
import argparse
from pathlib import Path

import numpy as np

import phase4_position_transfer as transfer
import phase4_closed_sections_replay as earlier
import phase4_closed_depth as sensor
from phase4_position_transfer import ROOT, read, write, sha, require, prior, archive, legacy

ID = 'phase4_closed_depth_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')


def registration():
    plan = read(SPEC)
    require(plan['id']==ID and len(prior.FRAMES)==8,'wrong calibration')
    for home,key,expected in [(transfer.HOME,'failure',False),(transfer.CLOSED,'previous',True)]:
        doc = read(home/'summary.json')
        require(sha(home/'summary.json')==plan[key] and doc['passed'] is expected
                and sha(home/'lock.json')==doc['lock'] and sha(home/'scores.json')==doc['scores']
                and sha(home/'start.json')==read(home/'lock.json')['start'],'changed evidence')
    require(read(transfer.HOME/'start.json')['sources']==transfer.sources()
            and read(transfer.CLOSED/'start.json')['sources']==earlier.sources(),'modified inputs')
    inputs = read(prior.HOME/'fit.json')['inputs']
    require(list(inputs)==['fit_0','fit_1'],'changed split')
    files = [SPEC,Path(__file__),Path(sensor.__file__),Path(earlier.__file__),
             Path(sensor.original.__file__),Path(sensor.contour.__file__),prior.HOME/'fit.json',
             transfer.HOME/'summary.json',transfer.CLOSED/'summary.json']
    return dict(protocol=plan,inputs=inputs,frames=prior.FRAMES,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def fit(examples):
    x,y,w = [],[],[]
    for point,sections,*_ in examples:
        rows = sensor.strip(sections)
        x.append(sensor.design(rows[:,2],point))
        y.append(rows[:,3]-point[2])
        w.append(np.sqrt(rows[:,4]))
    A,b,c = np.vstack(x),np.concatenate(y),np.concatenate(w)
    model,_,rank,_ = np.linalg.lstsq(A*c[:,None],b*c,rcond=None)
    require(rank==8 and np.isfinite(model).all(),'underconstrained metal profile')
    return model.tolist()


def calibrate(root,out):
    start = registration()
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    profile = prior.camera.calibration()
    constants = archive.constants()
    groups = {}
    for name,pin in start['inputs'].items():
        folder = root/name
        require(sha(folder/'run.json')==pin,'changed fit preparation')
        log = read(folder/'run.json')
        items = groups[name] = []
        for key in start['frames']:
            path = folder/(key+'.npz')
            jaw,tcp,_,_ = legacy.labels(folder,log,key,sha(path))
            arrays = legacy.sensor(path)
            coarse = prior.camera.BASE(arrays,constants)
            require(jaw==coarse['jaw']=='closed','wrong calibration posture')
            ref = sensor.contour.datum(*arrays,36)
            sections = sensor.contour.sections(*arrays,ref)
            hidden = sensor.original.clipped(arrays,sections[sensor.contour.FIT])
            rough = coarse['tip_m']
            initial = sensor.original.tool(arrays,ref,rough,profile)
            items.append((tcp*1000.,sections,hidden,rough,profile,initial))
    checks = {}
    for test,train in [('fit_0','fit_1'),('fit_1','fit_0')]:
        model = fit(groups[train])
        results = checks[test] = []
        for key,(point,*args) in zip(prior.FRAMES,groups[test],strict=True):
            try:
                obs = sensor.refine(*args,model)
            except ValueError:
                results.append(dict(key=key,ok=False))
                continue
            error = archive.distance(point*.001,obs['tip_m'])
            results.append(dict(key=key,ok=error<.05,error_mm=error,
                                distal_mm=archive.distance(point*.001,obs['distal_m']),
                                extension=obs['extension']))
    passed = all(x['ok'] for records in checks.values() for x in records)
    model = fit(groups['fit_0']+groups['fit_1']) if passed else None
    result = dict(start=sha(out/'start.json'),checks=checks,passed=passed,coefficients=model)
    write(out/'fit.json',result)
    print('calibration',sha(out/'fit.json'),passed,flush=True)
    for name,items in checks.items():
        print(name,[round(x.get('error_mm',-1),5) for x in items])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.root,args.out)
