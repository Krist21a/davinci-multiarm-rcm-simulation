"""Calibrate stock orientation and spacing on two historical closed WORK preparations."""
import argparse
from pathlib import Path

import numpy as np

import phase4_closed_profile_replay as prior
from phase4_closed_profile_replay import ROOT, read, sha, require, write, FRAMES, legacy, archive
import phase4_rim_channel as rim
import phase4_closed_surface as sensor

ID = 'phase4_closed_surface_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
HOME = ROOT/'validation/task'/ID
FAILED = HOME.parent/'phase4_closed_transfer_v1'


def registration():
    plan = read(SPEC)
    earlier = read(FAILED/'summary.json')
    start = read(FAILED/'start.json')
    require(plan['id']==ID and plan['failure']==sha(FAILED/'summary.json') and not earlier['passed']
            and sha(FAILED/'scores.json')==earlier['scores'] and sha(FAILED/'lock.json')==earlier['lock']
            and sha(FAILED/'start.json')==read(FAILED/'lock.json')['start']
            and all(sha(ROOT/k)==v for k,v in start['sources'].items()),'changed closed evidence')
    require(plan['profile']==prior.FIT==sha(prior.HOME/'fit.json')
            and sha(prior.HOME/'profile.json')==prior.camera.PIN
            and read(prior.HOME/'start.json')==prior.fit.registration()
            and sha(prior.fit.opened.HOME/'precision.json')==plan['rim'],'changed calibration')
    with prior.fit.opened.protocol() as study:
        pins = study.sources()
    files = [SPEC,Path(__file__),Path(sensor.__file__),Path(rim.__file__),rim.GEOMETRY,
             Path(sensor.wall.__file__),Path(sensor.contour.__file__),Path(prior.__file__),
             *[FAILED/(k+'.json') for k in ('start','scores','summary','lock')]]
    pins.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(protocol=plan,sources=pins,frames=FRAMES)


def calibrate(root,out):
    start = registration()
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    inputs = read(prior.HOME/'fit.json')['inputs']
    require(list(inputs)==['fit_0','fit_1'],'wrong calibration split')
    geom = rim.calibration()
    mount = geom['blade']['flanks']['mount']
    constants = archive.constants()
    points,angles,design,bias = [],[],[],[]
    for name,pin in inputs.items():
        folder = root/name
        require(sha(folder/'run.json')==pin and
                sha(folder/'support.npz')==read(folder/'result.json')['support_sha256'],'changed calibration')
        log = read(folder/'run.json')
        with np.load(folder/'support.npz',allow_pickle=False) as support:
            u,v = support['u'],support['v']
        for i,key in enumerate(FRAMES):
            path = folder/(key+'.npz')
            jaw,_,nodes,side = legacy.labels(folder,log,key,sha(path))
            if i==0:
                baseline = archive.damage.DamageBaseline(side['edges'])
            arrays = legacy.sensor(path)
            observed = prior.camera.BASE(arrays,constants)
            prefix = observed['landmark']['prefix']
            require(archive.damage.exact_endpoint(baseline.score(side['edges']),prefix)
                    and jaw==observed['jaw']=='closed','wrong optical front')
            pose = (log['aux'] if key.startswith('aux/') else log)['captures'][Path(key).name]
            axes = np.stack([u,v,np.cross(u,v)])@np.array(pose['cam_R'])
            far = nodes[-1,11:13].mean(0)
            direction = axes@sensor.unit(far-mount['pivot_m'])
            angles.append(direction)
            target = prefix+(2 if prefix else 3)
            point = (nodes[target-1,11]+nodes[target,12])*.5
            local = (point-far)@axes.T*1000.
            points.append(local)
            design.append(sensor.design(prefix))
            ref = sensor.datum(*arrays,36)
            anchor,frame,half,_ = sensor.reference_frame(arrays,ref,geom,direction)
            measured = (point-anchor)@frame.T*1000.
            normal,_ = sensor.surface(arrays,ref,anchor,frame,*measured[:2],half)
            bias.append(float(measured[2]-normal))
    basis = np.asarray(design)
    positions = np.asarray(points)
    along,_,rank,_ = np.linalg.lstsq(basis,positions[:,1],rcond=None)
    require(len(points)==16 and rank==3 and np.ptp(angles,axis=0).max()<1.e-5
            and np.max(abs(basis@along-positions[:,1]))<.05
            and np.ptp(positions[:,0])<.05 and max(map(abs,bias))<.05,'unstable calibration')
    geometry = dict(profile=prior.camera.calibration(),rim=geom,along=along.tolist(),
                    lateral=float(positions[:,0].mean()),bias_mm=float(np.mean(bias)),
                    bearing=sensor.unit(np.mean(angles,axis=0)).tolist())
    write(out/'geometry.json',geometry)
    write(out/'fit.json',dict(inputs=inputs,start=sha(out/'start.json'),geometry=sha(out/'geometry.json'),
                               height_errors_mm=bias))
    print('height offset',geometry['bias_mm'],'fit',sha(out/'fit.json'),'geometry',sha(out/'geometry.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.root,args.out)
