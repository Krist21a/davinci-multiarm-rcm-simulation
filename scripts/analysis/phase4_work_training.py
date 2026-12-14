"""Measure WORK transfer on archived training views. No prediction consumes a sidecar."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

from phase4_medial_precision import ROOT, HOME, PLAN, BANDS, read, sha, check, put, pilot
import phase4_work_chart_v3 as chart

SPEC = ROOT/'config/learn/phase4_work_training_v1.json'
CHART = ROOT/'validation/task/phase4_work_chart_v3'
TIP = ROOT/'validation/task/phase4_work_transfer_v1/fit.json'
FRAMES = pilot.delta.SHOTS[::2]


def setup(root):
    spec = read(SPEC)
    reg = read(CHART/'registration.json')
    check(sha(CHART/'summary.json')==spec['chart'] and read(CHART/'summary.json')['passed']
          and sha(CHART/'lock.json')==read(CHART/'summary.json')['lock']
          and all(sha(CHART/key)==h for key,h in read(CHART/'lock.json').items())
          and all(sha(ROOT/key)==h for key,h in reg['sources'].items())
          and reg['calibration']['inputs']==read(TIP)['fit_runs'],'changed WORK optics')
    folder = root/'train'
    finish = read(folder/'finish.json')
    check(sha(folder/'summary.json')==sha(HOME/'train-summary.json')==spec['training']
          and sha(PLAN)==read(folder/'summary.json')['schedule']==spec['plan']
          and sha(folder/'finish.json')==read(folder/'summary.json')['acquisition']
          and sha(folder/'start.json')==finish['start']
          and read(folder/'start.json')==dict(schedule=spec['plan'],part='train',model=None)
          and all(sha(ROOT/path)==h for path,h in read(PLAN)['sources'].items()),'changed training source')
    groups = pilot.inventory(read(PLAN),'train')
    parent = finish['start']
    for name,record in groups.items():
        path = folder/name/'acquired.json'
        manifest = read(path)
        check(manifest['name']==name and manifest['previous']==parent and manifest['schedule']==spec['plan']
              and len(record['jobs'])==8,'invalid training chain')
        parent = sha(path)
    check(len(groups)==48 and parent==finish['chain'],'incomplete training acquisition')
    return groups,read(TIP)['offsets'],reg['calibration']['offsets']


def observe(arrays,offsets,fit):
    """The jaw is inferred optically. Do not route by the shutter name."""
    tip = chart.prior.tip.estimate(*arrays,offsets)
    jaw = tip.get('jaw')
    result = dict(jaw=jaw,tip=tip.get('tip_m'),landmark=None)
    if jaw=='closed':
        frame = chart.calibrated(*arrays,offsets,fit)
        if frame['observed']:
            result.update(landmark=chart.landmark(frame),axes=[frame['u'],frame['v']])
    return result


def predict(root,out):
    groups,offsets,fit = setup(root)
    bg = pilot.delta.dictionary(root/'dictionary')
    out.mkdir(exist_ok=False)
    pins = {}
    for name,record in groups.items():
        folder = root/'train'/name
        doc = read(folder/'acquired.json')
        check(sha(folder/'camera.zip')==doc['camera'],'unbound WORK archive')
        rows = {}
        with ZipFile(folder/'camera.zip') as store:
            for slot,job in record['jobs'].items():
                seq = pilot.delta.Sequence(bg,job['seed'])
                calls = rows[slot] = {}
                for shot in pilot.delta.SHOTS:
                    if shot not in FRAMES:
                        # Independent histories per lens. Only advance the noise stream.
                        seq.step(shot)
                        continue
                    key = slot+'/'+shot
                    pin = doc['frames'][key]
                    arrays = seq.decode(store.read(key),shot,pin)
                    start = perf_counter_ns()
                    estimate = observe(arrays,offsets,fit)
                    elapsed = (perf_counter_ns()-start)/1e6
                    calls[shot] = dict(sha256=pin,ms=elapsed,**estimate)
                check(list(calls)==FRAMES,'missing WORK image')
        path = out/(name+'.json')
        put(path,rows)
        pins[name] = sha(path)
        print('predicted',name,flush=True)
    put(out/'lock.json',dict(spec=sha(SPEC),source=sha(Path(__file__)),files=pins))
    print('locked',sha(out/'lock.json'),flush=True)


def content(archive,doc,key):
    raw = archive.read(key)
    check(sha256(raw).hexdigest()==doc['other'][key],'unbound mechanical evidence')
    return raw


def pose(archive,doc,slot,log,shot,estimate):
    key = shot[:-4]
    capture = log['captures'][key]
    raw = content(archive,doc,slot+'/scoring/'+shot)
    jaw = 'closed' if capture['closed'] else 'open'
    check(sha256(raw).hexdigest()==log['scoring_sidecars'][key]['sha256']
          and doc['frames'][slot+'/'+shot]==capture['sha256']==estimate['sha256'],'wrong sidecar')
    with np.load(BytesIO(raw),allow_pickle=False) as side:
        check(side['frame_sha256'].item()==estimate['sha256'] and side['stamp'].item()==capture['stamp']
              and np.allclose(side['grip'],0. if jaw=='closed' else .5,atol=1e-6,rtol=0),'wrong pose')
        tcp = side['tcp'][:,3]
    return dict(jaw=jaw,stamp=capture['stamp'],tcp=tcp,R=np.asarray(capture['cam_R']),t=np.asarray(capture['cam_t']))


def distance(a,b):
    return float(np.linalg.norm(np.subtract(a,b))*1000.)


def errors(calls,poses,axes):
    check([p['jaw'] for p in poses]==['closed']+['open']*4 and np.all(np.diff([p['stamp'] for p in poses])>0),
          'wrong WORK order')
    measurements = []
    for call,p in zip(calls,poses,strict=True):
        actual = p['R'].T@(p['tcp']-p['t'])
        match = call['jaw']==p['jaw'] and call['tip'] is not None
        measurements.append(dict(ms=call['ms'],missing=call['jaw'] is None or call['tip'] is None,
                                 wrong=call['jaw'] is not None and call['jaw']!=p['jaw'],
                                 tip_mm=distance(actual,call['tip']) if match else None))
    start = poses[0]
    mark = calls[0]['landmark']
    row = dict(measurements=measurements,prefix=None,axis_deg=None,point_mm=None,move_mm=None)
    if mark is not None:
        R = start['R']
        point = R.T@(poses[1]['tcp']-start['t'])
        delta = R.T@(poses[1]['tcp']-start['tcp'])
        cos = np.sum((axes@R)*calls[0]['axes'],axis=1)
        row.update(prefix=mark['prefix'],axis_deg=float(np.degrees(np.arccos(np.clip(cos,-1,1))).max()),
                   point_mm=distance(point,mark['point_m']),move_mm=distance(delta,mark['displacement_m']))
    return row


def distribution(values,limits):
    data = [x for x in values if x is not None]
    check(np.isfinite(data).all(),'invalid diagnostic')
    return dict(n=len(values),available=len(data),p95=float(np.percentile(data,95)) if data else None,
                maximum=max(data,default=None),above={str(t):sum(x>t for x in data) for t in limits})


def too_large(d):
    return d['available']==d['n'] and (d['p95']>.25 or d['maximum']>.40)


def summarize(rows):
    def jaw(calls):
        return dict(missing=sum(c['missing'] for c in calls),wrong=sum(c['wrong'] for c in calls),
                    tip_mm=distribution([c['tip_mm'] for c in calls],[.25,.40]),
                    ms=distribution([c['ms'] for c in calls],[200]))
    spans = [distribution([t['tip_mm'] for t in r['measurements'][1:]],[]) for r in rows]
    return dict(episodes=len(rows),closed=jaw([r['measurements'][0] for r in rows]),
                open=jaw([t for r in rows for t in r['measurements'][1:]]),
                incomplete_open=sum(s['available']<4 for s in spans),open_over_limit=sum(too_large(s) for s in spans),
                missing_entry=sum(r['prefix'] is None for r in rows),
                wrong_prefix=sum(r['prefix'] not in (None,0) for r in rows),
                axis_deg=distribution([r['axis_deg'] for r in rows],[3]),
                **{k:distribution([r[k] for r in rows],[.25,.40]) for k in ('point_mm','move_mm')})

def score(root,out,pin):
    groups,_,_ = setup(root)
    lock = read(out/'lock.json')
    check(sha(out/'lock.json')==pin and lock['spec']==sha(SPEC) and lock['source']==sha(Path(__file__))
          and list(lock['files'])==list(groups) and all(sha(out/(k+'.json'))==v for k,v in lock['files'].items()),
          'incomplete prediction lock')
    rows = {}
    for name,record in groups.items():
        folder = root/'train'/name
        doc = read(folder/'acquired.json')
        check(sha(folder/'mechanical.zip')==doc['mechanical'],'changed mechanical archive')
        calls = read(out/(name+'.json'))
        check(list(calls)==list(record['jobs']),'wrong observations')
        with ZipFile(folder/'mechanical.zip') as store:
            for slot,job in record['jobs'].items():
                log = json.loads(content(store,doc,slot+'/run.json'))
                with np.load(BytesIO(content(store,doc,slot+'/support.npz')),allow_pickle=False) as support:
                    axes = np.stack([support['u'],support['v']])
                check(list(calls[slot])==FRAMES and axes.shape==(2,3) and
                      np.allclose(axes@axes.T,np.eye(2),atol=1e-7,rtol=0),'bad frames or axes')
                poses = [pose(store,doc,slot,log,shot,calls[slot][shot]) for shot in FRAMES]
                entry = errors(list(calls[slot].values()),poses,axes)
                rows[name+'/'+slot] = dict(guide_m=job['band'],**entry)
    bands = [dict(guide_m=b,**summarize([r for r in rows.values() if r['guide_m']==b])) for b in BANDS]
    check(len(rows)==384 and all(v['episodes']==96 for v in bands),'wrong training counts')
    put(out/'errors.json',rows)
    report = dict(spec=sha(SPEC),source=sha(Path(__file__)),training=sha(HOME/'train-summary.json'),
                  lock=pin,errors=sha(out/'errors.json'),posthoc=True,online=False,qualification=False,
                  episodes=len(rows),views=len(rows)*len(FRAMES),bands=bands,total=summarize(list(rows.values())))
    put(out/'summary.json',report)
    print('WORK geometry',sha(out/'summary.json'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['predict','score'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lock')
    args = p.parse_args()
    if args.action=='predict':
        predict(args.root,args.out)
    else:
        score(args.root,args.out,args.lock)
