"""Fit one metric cross-section model on the two original calibration preparations."""
import argparse
from pathlib import Path

import numpy as np

import phase4_open_flank_replay as old
from phase4_open_flank_replay import ROOT, read, sha, require, write
from phase4_open_flank_fit import FRAMES, legacy
import phase4_open_distance_check as direct
import phase4_blade_profile as sensor

ID = 'phase4_blade_profile_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
HOME = ROOT/'validation/task'/ID


def registration():
    plan = read(SPEC)
    require(plan['id']==ID and old.FIT==plan['flank_fit']==sha(old.HOME/'fit.json')
            and sha(old.HOME/'pilots.json')==plan['flank_lock']
            and old.fit.registration()==read(old.HOME/'start.json')
            and sha(old.fit.OLD/'summary.json')==plan['off_axis'], 'changed optical evidence')
    files = [SPEC,Path(__file__),Path(sensor.__file__),Path(old.__file__),Path(old.camera.__file__),
             *[old.HOME/(k+'.json') for k in ('fit','start','geometry','pilots')]]
    for (name,dest),pin in zip(old.PILOTS.items(),plan['preceding'],strict=True):
        folder = HOME.parent/dest
        report = read(folder/'summary.json')
        require(sha(folder/'summary.json')==pin and report['passed']
                and sha(folder/'scores.json')==report['scores']
                and sha(folder/'lock.json')==report['lock']==read(old.HOME/'pilots.json')[name]
                and sha(folder/'start.json')==read(folder/'lock.json')['start']
                and all(sha(ROOT/k)==v for k,v in read(folder/'start.json')['sources'].items()),
                'changed earlier transfer')
        files.extend(folder/(k+'.json') for k in ('start','lock','scores','summary'))
    return dict(protocol=plan,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                frames=FRAMES,slots=direct.SLOTS)


def profile(examples):
    curves,slopes = [],[]
    for rows,point,_ in examples:
        left,right,y,z,_ = rows.T
        slope = (719.5-y)/sensor.FOCAL
        x = (959.5-np.array([left,right]))*z/sensor.FOCAL-point[0]
        curves.append(np.column_stack([slope*z-point[1],x.T,z-point[2]]))
        slopes.append(slope)
    data = np.vstack(curves)
    height = data[:,0]
    for _ in range(3):
        basis = np.maximum(1.-np.abs(height[:,None]-sensor.LEVELS)/.2,0.)
        require(np.all(basis.sum(axis=1)>0),'height outside calibration')
        basis /= basis.sum(axis=1,keepdims=True)
        model,_,rank,_ = np.linalg.lstsq(basis,data[:,1:],rcond=None)
        require(rank==len(sensor.LEVELS),'missing profile sections')
        height = data[:,0]+((basis@model)[:,2]-data[:,3])*np.concatenate(slopes)
    return np.column_stack([sensor.LEVELS,model]).tolist()


def calibrate(root,out):
    start = registration()
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    slots = read(old.HOME/'fit.json')['inputs']
    require(list(slots)==['fit_0','fit_1'],'unexpected fit slots')
    offsets = direct.archive.constants()[0]
    geometry = old.camera.calibration()
    groups = {}
    for name,pin in slots.items():
        folder = root/name
        require(sha(folder/'run.json')==pin,'calibration drift')
        log = read(folder/'run.json')
        group = groups[name] = []
        for key in FRAMES:
            file = folder/(key+'.npz')
            jaw,tcp,_,_ = legacy.labels(folder,log,key,sha(file))
            inputs = legacy.sensor(file)
            obs = sensor.flanks.observe(*inputs,offsets,geometry)
            require(jaw=='open' and obs['observed'] and obs['jaw']==jaw,'wrong aperture')
            rows = sensor.sections(*inputs,sensor.datum(*inputs,36))
            group.append((rows,tcp*1000.,obs['tip_m']))
    errors = {}
    for name,other in [('fit_0','fit_1'),('fit_1','fit_0')]:
        model = profile(groups[other])
        errors[name] = [float(np.linalg.norm(np.array(sensor.register(model,rows,rough)[0])*1000.-tcp))
                        for rows,tcp,rough in groups[name]]
    require(all(len(v)==4 and max(v)<.05 for v in errors.values()),'cross-check failed')
    model = profile(groups['fit_0']+groups['fit_1'])
    write(out/'geometry.json',dict(flanks=geometry,profile=model))
    write(out/'scoring.json',read(old.fit.OLD/'scoring.json'))
    require(sha(out/'scoring.json')==sha(old.fit.OLD/'scoring.json'),'changed protection table')
    write(out/'fit.json',dict(inputs=slots,held_out_mm=errors,
                               **{k:sha(out/(k+'.json')) for k in ('start','geometry','scoring')}))
    print(errors,'fit',sha(out/'fit.json'),'geometry',sha(out/'geometry.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.root,args.out)
