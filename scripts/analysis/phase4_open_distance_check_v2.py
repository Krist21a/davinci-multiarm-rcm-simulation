"""Registered revision for the same known WORK shutters. Score with the original auditor."""
import argparse
from pathlib import Path
from unittest.mock import patch
import math

import numpy as np

import phase4_open_distance_check as prior
from phase4_open_distance_check import ROOT, read, sha, require, write, legacy, FRAMES
import phase4_open_distance_v2 as sensor

OLD = ROOT/'validation/task'/prior.ID
SPEC = ROOT/'config/learn/phase4_open_distance_v2.json'
MOUNT = ROOT/'config/endoscope/ecm_plan.json'


def registration():
    plan = read(SPEC)
    failure = read(OLD/'summary.json')
    require(sha(OLD/'summary.json') == plan['failure'] and not failure['passed']
            and failure['lock'] == sha(OLD/'lock.json') and sha(MOUNT) == plan['port']
            and failure['fit'] == sha(OLD/'fit.json') == plan['fit'], 'changed predecessor')
    fit = read(OLD/'fit.json')
    require(all(sha(OLD/(k+'.json')) == fit[k] for k in ('start','scoring','geometry'))
            and all(sha(ROOT/f) == v for f,v in read(OLD/'start.json')['sources'].items()), 'inherited fit')
    dependencies = read(OLD/'start.json')['sources']
    files = [SPEC, Path(__file__), Path(sensor.__file__), MOUNT,
             *[OLD/(k+'.json') for k in ('start','fit','lock','geometry','scoring','summary')]]
    dependencies.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    return dict(protocol=plan, sources=dependencies, frames=FRAMES, slots=prior.SLOTS)


def calibrate(root,out):
    start = registration()
    port = np.asarray(read(MOUNT)['camera_port_world'])
    slots = read(OLD/'fit.json')['inputs']
    require(list(slots) == ['fit_0','fit_1'], 'wrong fit slots')
    pivots, radii, offsets = [],[],[]
    for name,pin in slots.items():
        folder = root/name
        log = read(folder/'run.json')
        require(sha(folder/'run.json') == pin, 'bad calibration')
        for key in FRAMES:
            path = folder/(key+'.npz')
            jaw,_,nodes,_ = legacy.labels(folder,log,key,sha(path))
            require(jaw == 'open', 'bad calibration jaw')
            ref = sensor.datum(*legacy.sensor(path),36)
            pose = log['captures'][key]
            pivot = np.asarray(pose['cam_R']).T@(port-pose['cam_t'])
            point = nodes[-1,11:13].mean(0)
            pivots.append(pivot)
            radii.append(np.linalg.norm(point-pivot))
            x,y = [959.5,719.5]-point[:2]*sensor.FOCAL/point[2]-[ref.x,ref.y]
            c,s = math.cos(ref.angle),math.sin(ref.angle)
            offsets.append([c*x+s*y,s*x-c*y])
    require(len(radii) == 8 and np.ptp(pivots,axis=0).max() < 1.e-6 and np.ptp(radii) < 1.e-6
            and np.ptp(offsets,axis=0).max() < .5, 'not a fixed mount and fixed edge')
    mount = dict(pivot_m=np.mean(pivots,axis=0).tolist(),radius_m=float(np.mean(radii)),
                 centre_px=np.mean(offsets,axis=0).tolist())
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    write(out/'geometry.json',dict(mount=mount,edge=read(OLD/'geometry.json')))
    write(out/'scoring.json',read(OLD/'scoring.json'))
    require(sha(out/'scoring.json') == sha(OLD/'scoring.json'), 'changed margin table')
    write(out/'fit.json',dict(inputs=slots, **{k:sha(out/(k+'.json')) for k in ('start','geometry','scoring')}))
    print('frozen',sha(out/'fit.json'),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('calibrate','predict','score'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fit')
    parser.add_argument('--lock')
    args = parser.parse_args()
    if args.action == 'calibrate':
        calibrate(args.root,args.out)
    else:
        with patch.multiple(prior,registration=registration,sensor=sensor):
            if args.action == 'predict':
                prior.predict(args.root,args.out,args.fit)
            else:
                prior.score(args.root,args.out,args.fit,args.lock)
