"""Calibrate a scalar apparent wall thickness without reading transfer inputs or labels."""
import argparse
from pathlib import Path

import numpy as np

import phase4_blade_profile_fit as previous
from phase4_blade_profile_fit import ROOT, read, sha, require, write, legacy, FRAMES
import phase4_blade_channel as camera
import phase4_rim_profile as sensor

ID = 'phase4_rim_profile_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
OLD = previous.HOME


def registration():
    spec = read(SPEC)
    result = read(OLD/'precision.json')
    lock = read(OLD/'joint.json')
    require(spec['id']==ID and spec['previous']==sha(OLD/'precision.json') and not result['passed']
            and spec['joint']==result['joint']==sha(OLD/'joint.json')
            and spec['blade_fit']==lock['fit']==sha(OLD/'fit.json')
            and read(OLD/'start.json')==previous.registration()
            and sha(OLD/'summary.json')==result['groups']['off_axis']['summary']
            and sha(OLD/'lock.json')==lock['off_axis']
            and all(sha(ROOT/k)==v for k,v in lock['sources'].items()),'changed blade transfer')
    files = [SPEC,Path(__file__),Path(sensor.__file__),*[OLD/(k+'.json') for k in
             ('precision','summary','joint','fit','geometry','scoring','lock','start')]]
    return dict(protocol=spec,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                frames=FRAMES,slots=previous.direct.SLOTS)


def calibrate(root,out):
    start = registration()
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    slots = read(OLD/'fit.json')['inputs']
    require(list(slots)==['fit_0','fit_1'],'wrong fit trials')
    widths = []
    for name,pin in slots.items():
        folder = root/name
        require(sha(folder/'run.json')==pin,'changed calibration fixture')
        log = read(folder/'run.json')
        for key in FRAMES:
            file = folder/(key+'.npz')
            require(sha(file)==log['captures'][key]['sha256'] and not log['captures'][key]['closed'],
                    'wrong calibration image')
            inputs = legacy.sensor(file)
            value,_ = sensor.thickness(*inputs,sensor.datum(*inputs,36))
            widths.append(value)
    require(len(widths)==8 and np.ptp(widths)<.50,'unstable reference')
    write(out/'geometry.json',dict(blade=camera.calibration(),width_px=float(np.mean(widths))))
    write(out/'scoring.json',read(OLD/'scoring.json'))
    require(sha(out/'scoring.json')==sha(OLD/'scoring.json'),'changed distance table')
    write(out/'fit.json',dict(inputs=slots,widths_px=widths,
                               **{k:sha(out/(k+'.json')) for k in ('start','geometry','scoring')}))
    print('width',np.mean(widths),'fit',sha(out/'fit.json'),'geometry',sha(out/'geometry.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.root,args.out)
