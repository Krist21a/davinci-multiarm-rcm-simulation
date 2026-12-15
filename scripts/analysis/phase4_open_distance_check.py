"""Optical distance and retrospective room checks. No motion or new terminal labels."""
import argparse
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_work_channel_replay as archive
from phase4_work_channel_replay import ROOT, read, sha, require, write, legacy, damage
from phase4_plain_read import datum
import phase4_open_distance as sensor

ID = 'phase4_open_distance_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
WORK = ROOT/'validation/task/phase4_work_channel_v1'
TIP = archive.previous.V1/'fit.json'
FRAMES = legacy.MAIN[2::2]
SLOTS = [f'view_{i}' for i in range(8)]


def registration():
    plan = read(SPEC)
    require(plan['id'] == ID and sha(WORK/'summary.json') == plan['work_channel']
            and read(WORK/'summary.json')['passed'] and read(WORK/'summary.json')['lock'] == sha(WORK/'lock.json')
            and sha(WORK/'start.json') == read(WORK/'lock.json')['start']
            and sha(TIP) == read(archive.PROOF/'seal.json')['fit_sha256'], 'historical calibration changed')
    dependencies = read(archive.CHART/'registration.json')['sources']
    dependencies.update(read(WORK/'start.json')['sources'])
    require(all(sha(ROOT/k) == v for k,v in dependencies.items()), 'changed source')
    files = [SPEC, TIP, Path(__file__), Path(sensor.__file__), WORK/'summary.json', WORK/'start.json',
             WORK/'lock.json', archive.PROOF/'summary.json', archive.CHART/'summary.json']
    dependencies.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(protocol=plan, sources=dependencies, frames=FRAMES, slots=SLOTS)


def material(folder):
    path = folder/'support.npz'
    require(sha(path) == read(folder/'result.json')['support_sha256'], 'support changed')
    with np.load(path, allow_pickle=False) as f:
        axes = np.stack((f['u'],f['v']))
    require(axes.shape == (2,3) and np.allclose(axes@axes.T, np.eye(2), atol=1.e-7,rtol=0), 'axes')
    return axes


def tilt(axes):
    u,v = axes
    ray = sensor.unit(np.eye(3)[2]-u*u[2])
    return math.atan2(-float(np.cross(u,ray)@v),float(ray@v))


def calibrate(root, out):
    start = registration()
    slots = read(TIP)['fit_runs']
    require(list(slots) == ['fit_0','fit_1'], 'wrong fit slots')
    angles, measurements = [], []
    span = {k:[] for k in range(1,14)}
    for name,pin in slots.items():
        folder = root/name
        require(sha(folder/'run.json') == pin, 'fit trial changed')
        log = read(folder/'run.json')
        axes = material(folder)
        baseline = damage.DamageBaseline(read(folder/'uncut.json'))
        for key in FRAMES:
            path = folder/(key+'.npz')
            jaw, _, nodes, side = legacy.labels(folder,log,key,sha(path))
            state = baseline.score(side['edges'])
            prefix = state['prefix_rows']
            require(jaw == 'open' and damage.exact_endpoint(state,prefix), 'bad fit pose')
            truth = axes@np.array(log['captures'][key]['cam_R'])
            angles.append(tilt(truth))
            inputs = legacy.sensor(path)
            u,origin,_ = sensor.edge(*inputs,datum(*inputs,36))
            centre = nodes[-1,11:13].mean(0)
            measurements.append((u,(centre-origin)*1000.))
            for j in range(prefix+1,14):
                span[j].append(float(np.max((centre-nodes[j,11:13])@truth[1])*1000.))
    angle = float(np.mean(angles))
    require(len(angles) == 8 and np.ptp(angles) < .01, 'pose outside calibrated view')
    offset = np.mean([sensor.basis(u,angle)@x for u,x in measurements],axis=0)
    require(np.linalg.norm(offset) < .45, 'edge bias too large')
    upper = [max(values) for values in span.values()]
    require(len(upper)==13 and all(.70 < step < 1.05 for step in -np.diff(upper)), 'invalid stations')
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    write(out/'geometry.json',dict(angle_rad=angle, edge_bias_mm=offset.tolist()))
    # Never available through the observation API. Geometry is continuous and target-independent.
    write(out/'scoring.json',dict(upper_mm=upper,counts=[len(v) for v in span.values()]))
    write(out/'fit.json',dict(inputs=slots, **{k:sha(out/(k+'.json')) for k in ('start','geometry','scoring')}))
    print('frozen',sha(out/'fit.json'),flush=True)


def verify(root,out,pin):
    require(sha(out/'fit.json') == pin and read(out/'start.json') == registration(), 'frozen files changed')
    fit = read(out/'fit.json')
    require(fit['inputs'] == read(TIP)['fit_runs'] and
            all(fit[k] == sha(out/(k+'.json')) for k in ('start','geometry','scoring')), 'fit changed')
    archive.setup(root)


def predict(root,out,pin):
    verify(root,out,pin)
    offsets = archive.constants()[0]
    geometry = read(out/'geometry.json')
    history = read(archive.PROOF/'predictions.json')
    write(out/'predict-start.json',dict(fit=pin,input_registration=sha(root/'registration.json')))
    files, unique = {},set()
    for name in SLOTS:
        results = {}
        for key in FRAMES:
            path = root/name/(key+'.npz')
            digest = sha(path)
            require(digest == history[name][key]['sha256'] and digest not in unique, 'changed or reused image')
            unique.add(digest)
            arrays = legacy.sensor(path)
            start = perf_counter_ns()
            obs = sensor.observe(*arrays,offsets,geometry)
            results[key] = dict(sha256=digest,ms=(perf_counter_ns()-start)*1.e-6,observation=obs)
        dest = out/(name+'.json')
        write(dest,results)
        files[name] = sha(dest)
    require(len(unique)==32,'missing input')
    write(out/'lock.json',dict(start=sha(out/'predict-start.json'),files=files))
    print('locked',sha(out/'lock.json'),flush=True)


def station(log, history, charts, index, key):
    # This association is made by the auditor after the 32 unconditioned observations are sealed.
    review_key = legacy.MAIN[2*index+1]
    closed_key = archive.AIM[2*index+1]
    before = charts[closed_key]
    review = history[review_key]['result']
    pose = log['aux']['captures'][Path(closed_key).name]
    require(log['captures'][review_key]['stamp'] < pose['stamp'] < log['captures'][key]['stamp']
            and before['sha256'] == pose['sha256'] and before['review'] == review_key
            and history[review_key]['sha256'] == log['captures'][review_key]['sha256'], 'shutter drift')
    mark = archive.work.chart.landmark(before['chart'], review)
    require(mark == before['estimate'] and mark is not None and mark['cross_checked'], 'no optical prior')
    prefix = mark['prefix']
    require(prefix in (0,3,5,7), 'invalid optical station')
    return prefix, prefix+(2 if prefix else 3)


def score_slot(root, report, history, charts, calls, upper):
    name = report['name']
    folder = root/name
    require(sha(folder/'run.json') == report['run_sha256'] and sha(folder/'result.json') == report['result_sha256']
            and list(calls) == FRAMES, 'slot changed')
    log = read(folder/'run.json')
    rooms = read(folder/'result.json')['room_mm']
    axes = material(folder)
    baseline = damage.DamageBaseline(read(folder/'uncut.json'))
    require(len(rooms) == 4, 'wrong room count')
    records = []
    for i,key in enumerate(FRAMES):
        call = calls[key]
        pose = log['captures'][key]
        jaw,tcp,nodes,side = legacy.labels(folder,log,key,call['sha256'])
        prefix,k = station(log,history,charts,i,key)
        require(jaw == 'open' and not pose['closed'] and damage.exact_endpoint(baseline.score(side['edges']),prefix)
                and k == (3,5,7,9)[i], 'unexpected open hold')
        B = axes@np.array(pose['cam_R'])
        actual = (nodes[-1,11:13].mean(0)-tcp)*1000.
        raw_room = float(1000.*np.min((nodes[k,11:13]-tcp)@B[1])-.30)
        require(0. < rooms[i] <= raw_room+.0001, 'invalid mechanical sweep check')
        obs = call['observation']
        entry = dict(frame=key,station=k,ms=call['ms'],observed=obs['observed'],actual_mm=rooms[i])
        records.append(entry)
        if obs['observed']:
            require(obs['jaw']=='open' and min(obs['support']) >= 80, 'missing material support')
            cosine = np.sum(B*np.array(obs['axes']),axis=1)
            predicted = obs['along_mm']-upper[k-1]-.30
            lower = predicted-.10
            entry.update(tip_mm=archive.distance(tcp,obs['tip_m']),
                         vector_mm=float(np.linalg.norm(obs['vector_mm']-actual)),
                         axis_deg=float(np.degrees(np.arccos(np.clip(cosine,-1.,1.))).max()),
                         longitudinal_error_mm=obs['along_mm']-float(B[1]@actual),
                         predicted_mm=predicted, reserved_mm=lower,
                         adverse_mm=predicted-rooms[i], supported=0. < lower <= rooms[i])
    stats = {k:legacy.stats([r[k] for r in records if r['observed']],4) for k in ('vector_mm','tip_mm')}
    geometry = (all(s['passed'] for s in stats.values()) and
                all(r['observed'] and 0. <= r['ms'] <= 200. and r['axis_deg'] <= 3. for r in records))
    return dict(name=name,band_m=report['band_m'],metrics=stats,calls=records,geometry=geometry,
                passed=geometry and all(r['supported'] for r in records))


def score(root,out,pin,lock):
    verify(root,out,pin)
    record = read(out/'lock.json')
    require(sha(out/'lock.json') == lock and record['start'] == sha(out/'predict-start.json')
            and read(out/'predict-start.json') == dict(fit=pin,input_registration=sha(root/'registration.json'))
            and list(record['files']) == SLOTS
            and all(sha(out/(k+'.json')) == v for k,v in record['files'].items()), 'prediction drift')
    upper = read(out/'scoring.json')['upper_mm']
    history = read(archive.PROOF/'predictions.json')
    charts = read(archive.CHART/'predictions.json')
    rows = []
    for rep in read(archive.PROOF/'summary.json')['slots']:
        name = rep['name']
        rows.append(score_slot(root,rep,history[name],charts[name],read(out/(name+'.json')),upper))
    calls = [c for r in rows for c in r['calls']]
    ok = [c for c in calls if c['observed']]
    require(len(calls)==32 and [r['name'] for r in rows] == SLOTS, 'wrong denominator')
    result = dict(fit=pin, lock=lock, slots=rows, observed=len(ok),
                  above_50um=sum(c['vector_mm']>.05 for c in ok),
                  overestimate=sum(c['reserved_mm']>c['actual_mm'] for c in ok),
                  exhausted=sum(c['reserved_mm']<=0. for c in ok), supported=sum(c['supported'] for c in ok),
                  passed=all(r['passed'] for r in rows), posthoc=True, new_families=0, online=False,
                  qualification=False, closure_authority=False)
    write(out/'summary.json',result)
    print({k:v for k,v in result.items() if k != 'slots'},sha(out/'summary.json'))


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
    elif args.action == 'predict':
        predict(args.root,args.out,args.fit)
    else:
        score(args.root,args.out,args.fit,args.lock)
