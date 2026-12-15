"""Closed silhouette fit on the original parked and pre-opening calibration views."""
import argparse
from pathlib import Path

import numpy as np

import phase4_work_channel_replay as archive
from phase4_work_channel_replay import ROOT, read, write, sha, require, legacy
import phase4_rim_profile_replay as opened
import phase4_closed_profile as sensor

ID = 'phase4_closed_profile_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
WORK = HOME.parent/'phase4_work_channel_v1'
FRAMES = list(archive.AIM)


def registration():
    plan = read(SPEC)
    require(plan['id']==ID and sha(archive.CHART/'summary.json')==plan['chart']
            and sha(WORK/'summary.json')==plan['work'] and read(WORK/'summary.json')['passed']
            and sha(WORK/'lock.json')==read(WORK/'summary.json')['lock']
            and sha(WORK/'start.json')==read(WORK/'lock.json')['start']
            and sha(opened.HOME/'precision.json')==plan['rim']
            and read(opened.HOME/'precision.json')['passed'],'earlier evidence changed')
    pins = {**read(archive.CHART/'registration.json')['sources'],**read(WORK/'start.json')['sources']}
    require(all(sha(ROOT/k)==v for k,v in pins.items()),'prior source changed')
    files = [SPEC,Path(__file__),Path(sensor.__file__),Path(archive.__file__),
             opened.HOME/'precision.json',WORK/'summary.json',WORK/'lock.json',WORK/'start.json',
             archive.CHART/'registration.json',archive.CHART/'summary.json',archive.previous.V1/'fit.json']
    pins.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(protocol=plan,sources=pins,frames=FRAMES)


def profile(examples):
    design,values,weights = [],[],[]
    for rows,point,_ in examples:
        left,right,y,z,n = rows.T
        h = (719.5-y)*point[2]/sensor.FOCAL-point[1]
        ok = (h>=sensor.LEVELS[0]) & (h<=sensor.LEVELS[-1])
        design.append(sensor.features(y[ok],point))
        values.append(sensor.targets(rows[ok],point))
        # Above 1.55 mm the right flank joins other visible metal.
        weights.append(np.column_stack([np.ones(len(y)),h<=1.55,
                                        np.sqrt(n)*(right-left==n)*(h<=1.55)])[ok])
    x,v,w = [np.vstack(a) for a in (design,values,weights)]
    fits = []
    for col,weight in zip(v.T,w.T,strict=True):
        active = ((x!=0.) & (weight[:,None]>0.)).any(axis=0)
        model = np.zeros(x.shape[1])
        fit,_,rank,_ = np.linalg.lstsq(x[:,active]*weight[:,None],col*weight,rcond=None)
        require(rank==int(active.sum()),'underconstrained contour')
        model[active] = fit
        fits.append(model)
    return np.column_stack(fits).tolist()


def calibrate(root,out):
    start = registration()
    slots = read(archive.previous.V1/'fit.json')['fit_runs']
    require(list(slots)==['fit_0','fit_1'] and len(FRAMES)==8,'wrong calibration split')
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    offsets = archive.constants()[0]
    groups = {}
    for name,pin in slots.items():
        folder = root/name
        require(sha(folder/'run.json')==pin,'changed calibration')
        log = read(folder/'run.json')
        group = groups[name] = []
        for key in FRAMES:
            path = folder/(key+'.npz')
            jaw,tcp,_,_ = legacy.labels(folder,log,key,sha(path))
            inputs = legacy.sensor(path)
            initial = legacy.optics.estimate(*inputs,offsets)
            require(jaw==initial['jaw']=='closed','missing closed metal')
            rows = sensor.sections(*inputs,sensor.datum(*inputs,36))
            group.append((rows,tcp*1000.,initial['tip_m']))
    errors = {}
    for name,other in [('fit_0','fit_1'),('fit_1','fit_0')]:
        model = profile(groups[other])
        errors[name] = [archive.distance(sensor.register(model,rows,initial)['tip_m'],tcp*.001)
                        for rows,tcp,initial in groups[name]]
    require(all(len(v)==8 and max(v)<.05 for v in errors.values()),'unstable calibration')
    write(out/'profile.json',profile(groups['fit_0']+groups['fit_1']))
    write(out/'fit.json',dict(inputs=slots,held_out_mm=errors,start=sha(out/'start.json'),
                              profile=sha(out/'profile.json')))
    print('max',max(map(max,errors.values())),'fit',sha(out/'fit.json'),'profile',sha(out/'profile.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.root,args.out)
