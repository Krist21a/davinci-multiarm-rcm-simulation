"""Measure the common height correction on just the original eight open shutters."""
import argparse
from pathlib import Path

import numpy as np

import phase4_work_sequence_replay as sequence
from phase4_work_sequence_replay import ROOT, read, sha, require, write, legacy, archive, prior, optics
import phase4_open_surface as camera

ID = 'phase4_open_surface_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
FRAMES = legacy.MAIN[2::2]
PREVIOUS = sequence.HOME
GEOMETRY = optics.closed.original


def registration():
    plan = read(SPEC)
    docs = read(PREVIOUS/'summary.json')
    require(plan['id']==ID and plan['sequence']==sha(PREVIOUS/'summary.json') and docs['passed']
            and sha(PREVIOUS/'scores.json')==docs['scores'] and sha(PREVIOUS/'lock.json')==docs['lock']
            and sha(PREVIOUS/'start.json')==read(PREVIOUS/'lock.json')['start']
            and read(PREVIOUS/'start.json')['sources']==sequence.sources()
            and plan['closed']==sha(sequence.CLOSED/'summary.json')
            and plan['rim']==sha(prior.fit.opened.HOME/'precision.json')
            and GEOMETRY.calibration()['rim']==prior.fit.opened.camera.calibration(),
            'changed closed or open measurements')
    files = [Path(__file__),Path(camera.__file__),Path(sequence.__file__),SPEC,GEOMETRY.GEOMETRY,
             *[PREVIOUS/(k+'.json') for k in ('summary','lock','scores','start')]]
    return dict(protocol=plan,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                inputs=read(prior.HOME/'fit.json')['inputs'],frames=FRAMES)


def errors(measured,reading,tcp,nodes,axis,station):
    point = (nodes[station-1,11]+nodes[station,12])*.5
    truth = 1000.*(point-tcp)
    tip = reading['tip_m']
    vector = np.asarray(measured['vector_mm'])
    require(archive.close(1000.*np.subtract(measured['diagonal_m'],tip),vector)
            and abs(vector@measured['axes'][1]-measured['distance_mm'])<1.e-8,
            'inconsistent displacement')
    return dict(tip=archive.distance(tip,tcp),diagonal=archive.distance(measured['diagonal_m'],point),
                relative=float(np.linalg.norm(truth-vector)),
                edge=float(np.linalg.norm(1000.*(nodes[-1,11:13].mean(0)-tcp)-reading['vector_mm'])),
                axial=abs(float(axis@truth)-measured['distance_mm']))


def calibrate(views,out):
    start = registration()
    require(list(start['inputs'])==['fit_0','fit_1'] and len(FRAMES)==4,'wrong calibration split')
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    constants = archive.constants()
    geometry = GEOMETRY.calibration()
    data,bias,counts = {},{},{}
    for slot,pin in start['inputs'].items():
        folder = views/slot
        log = read(folder/'run.json')
        require(sha(folder/'run.json')==pin and
                sha(folder/'support.npz')==read(folder/'result.json')['support_sha256'],'calibration drift')
        with np.load(folder/'support.npz',allow_pickle=False) as support:
            v = support['v']
        data[slot] = []
        bias[slot] = []
        counts[slot] = []
        for i,key in enumerate(FRAMES):
            path = folder/(key+'.npz')
            jaw,tcp,nodes,_ = legacy.labels(folder,log,key,sha(path))
            inputs = legacy.sensor(path)
            reading = camera.material.wall.observe(*inputs,constants[0],geometry['rim'])
            obs = camera.observe(inputs,reading,geometry,0.)
            station = (3,5,7,9)[i]
            require(obs['station']==station and jaw=='open','wrong section')
            point = .5*(nodes[station-1,11]+nodes[station,12])
            shift = 1000.*(point-obs['diagonal_m'])@np.array(obs['axes'][2])
            bias[slot].append(float(shift))
            axis = v@np.array(log['captures'][key]['cam_R'])
            data[slot].append((inputs,reading,tcp,nodes,axis,station))
            ref = camera.material.datum(*inputs,36)
            far,axes,half,_ = camera.material.reference_frame(inputs,ref,geometry['rim'],geometry['bearing'])
            _,x,y = camera.sections((far-reading['tip_m'])@axes.T*1000.,geometry)
            try:
                _,n = camera.material.surface(inputs,ref,far,axes,x,y,half)
            except ValueError:
                n = 0
            counts[slot].append(n)
    held = {}
    for a,b in [('fit_0','fit_1'),('fit_1','fit_0')]:
        held[a] = []
        for inputs,reading,tcp,nodes,axis,station in data[a]:
            current = camera.observe(inputs,reading,geometry,float(np.mean(bias[b])))
            held[a].append(errors(current,reading,tcp,nodes,axis,station))
    correction = float(np.mean(list(bias.values())))
    worst = max(max(row.values()) for rows in held.values() for row in rows)
    ok = worst<.05 and abs(correction)<.05
    write(out/'fit.json',dict(start=sha(out/'start.json'),bias_mm=correction,offsets=bias,held_out=held,
                              central_support=counts,worst_mm=worst,passed=ok))
    print('fit',sha(out/'fit.json'),ok,correction,worst,counts)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--views',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.views,args.out)
