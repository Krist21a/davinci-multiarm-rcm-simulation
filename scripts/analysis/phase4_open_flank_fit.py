"""Calibrate one edge depth offset on the original two WORK trials only."""
import argparse
from pathlib import Path

import numpy as np

import phase4_open_channel_replay as previous
from phase4_open_channel_replay import ROOT, OLD, read, sha, require, write
from phase4_open_distance_check_v2 import legacy, FRAMES, registration as original
import phase4_open_flanks as sensor

ID = 'phase4_open_flanks_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
FAILED = ROOT/'validation/task'/previous.ID


def registration():
    spec = read(SPEC)
    rejected = read(FAILED/'summary.json')
    require(spec['id']==ID and sha(FAILED/'summary.json')==spec['failure'] and not rejected['passed']
            and sha(FAILED/'scores.json')==rejected['scores'] and sha(FAILED/'lock.json')==rejected['lock']
            and sha(FAILED/'start.json')==read(FAILED/'lock.json')['start'], 'changed prior failure')
    prior = read(FAILED/'start.json')
    require(prior['protocol']==read(previous.SPEC) and read(OLD/'start.json')==original()
            and sha(OLD/'geometry.json')==previous.optics.PIN, 'changed optical geometry')
    pins = {**prior['sources'],**prior['previous']['sources']}
    require(all(sha(ROOT/f)==v for f,v in pins.items()), 'source drift')
    files = [SPEC,Path(__file__),Path(sensor.__file__),
             *[FAILED/(k+'.json') for k in ('start','lock','scores','summary')]]
    pins.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(protocol=spec,sources=pins,frames=FRAMES)


def calibrate(root,out):
    start = registration()
    slots = read(OLD/'fit.json')['inputs']
    require(list(slots)==['fit_0','fit_1'], 'bad calibration slots')
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    errors = []
    for name,pin in slots.items():
        folder = root/name
        require(sha(folder/'run.json')==pin, 'changed fixture')
        log = read(folder/'run.json')
        for key in FRAMES:
            path = folder/(key+'.npz')
            jaw,_,nodes,_ = legacy.labels(folder,log,key,sha(path))
            require(jaw=='open', 'wrong jaw')
            inputs = legacy.sensor(path)
            ref = sensor.datum(*inputs,36)
            axis,_,_ = sensor.bearing.original.edge(*inputs,ref)
            z,_ = sensor.surface(*inputs,ref,axis)
            errors.append(float(nodes[-1,11:13,2].mean()*1000.-z))
    shift = float(np.mean(errors))
    require(len(errors)==8 and abs(shift)<.25, 'unsupported correction')
    write(out/'geometry.json',dict(read(OLD/'geometry.json'),edge_shift_mm=shift))
    write(out/'fit.json',dict(inputs=slots,errors_mm=errors,start=sha(out/'start.json'),
                               geometry=sha(out/'geometry.json')))
    print('shift_mm',shift,'fit',sha(out/'fit.json'),'geometry',sha(out/'geometry.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.root,args.out)
