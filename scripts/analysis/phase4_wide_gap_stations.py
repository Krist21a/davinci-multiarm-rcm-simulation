"""Challenge the unchanged wide binary surface observation at every recorded optical pose."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import phase4_wide_axis_replay as base
from phase4_wide_axis_replay import (ROOT,RAW,rig,read,emit,sha,require,STATION,STATION_PIN,
                                     control,prior,observation)
import phase4_wide_bias as labels

ID = 'phase4_wide_gap_stations_v1'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'/control.ID
OLD = ROOT/'validation/task/phase4_wide_landmarks_v1'
PIN = 'f11d4c2ad5360f0a6b2d5e1eda747d2f3da687ee8f58ee6a516d254a203c8b57'
NAMES = prior.paired.NAMES


def registration():
    plan = read(STATION)
    first = read(HOME/'summary.json')
    require(sha(STATION)==STATION_PIN and list(plan['ledger'])==NAMES
            and sha(HOME/'summary.json')==base.PIN and sha(HOME/'scores.json')==first['scores']
            and first['surface_passed'] and not first['metric_passed']
            and sha(OLD/'summary.json')==PIN and sha(OLD/'offsets.json')==read(OLD/'summary.json')['offsets'],
            'changed prior evidence')
    poses = plan['criteria']['poses']
    require(len(poses)==9 and len({tuple(v) for v in poses})==9,'wrong pose count')
    for n,rec in plan['ledger'].items():
        require(len(rec['views'])==5,'wrong stop count')
        for stop in rec['views']:
            require([r['pose'] for r in stop['views']]==poses and all(r['K']==list(prior.trial.host.K)
                    and sha(RAW/n/'station'/r['file'])==r['sha256'] for r in stop['views']),
                    'different wide shutter')
    files = [Path(__file__),Path(labels.__file__),Path(base.__file__),STATION,
             OLD/'summary.json',OLD/'offsets.json',HOME/'summary.json',HOME/'scores.json']
    sources = dict(read(HOME/'start.json')['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files})
    require(all(sha(ROOT/k)==v for k,v in sources.items()),'changed optical method')
    return dict(id=ID,sources=sources,poses=poses,names=NAMES,control=base.PIN,
                design='Four old unmarked P1 sequences at nine actual camera positions and five stops. '
                       'All native wide independent exposures. Use the unchanged single-frame curved '
                       'surface reader alone, reset for each image. No metadata or history in the worker. '
                       'All poses are separate diagnostics; never select a pose that rescues a refused '
                       'observation. Pose zero was used in design; other poses are perturbations of the '
                       'same mechanical histories. No new families, training, progress or certificates.',
                gates='For each position all 4 initial continuous and all 16 gaps including partial ends. '
                      'Zero false continuous, zero false gaps, no unknowns. Mask all depth beyond 170 mm '
                      'as a separate adverse control per image and require unknown. All measured calls '
                      '<=200 ms, including hashing and transmission. After locking verify structural '
                      'changes, source time and repeatability. Report altered poses separately.')


def readout(camera,inputs):
    camera.reset()
    answer = observation(camera,inputs)
    r = answer['result']
    return dict(digest=r['digest'],surface=r.get('surface','UNKNOWN'),timely=prior.valid(answer),
                ms=answer['elapsed_ms'],bound=r['bound'])


def capture():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    files = {}
    with control.sensor.channel() as camera:
        for n,record in read(STATION)['ledger'].items():
            rows = []
            for frame in record['views']:
                items = []
                for view in frame['views']:
                    path = RAW/n/'station'/view['file']
                    require(sha(path)==view['sha256'],'different raw pixels')
                    with np.load(path,allow_pickle=False) as z:
                        rgb,d,valid = z['rgb'],z['native_independent'],z['independent_valid']
                    require(np.array_equal(d>0,valid),'incorrect validity')
                    current = readout(camera,(rgb,d,valid))
                    keep = valid&(d<=.17)
                    negative = readout(camera,(rgb,np.where(keep,d,np.float32(0)),keep))
                    items.append(dict(current,stamp=frame['stamp'],shutter=view['sha256'],adverse=negative))
                rows.append(items)
            dest = OUT/(n+'.json')
            emit(dest,rows)
            files[dest.name] = sha(dest)
    require(start==registration(),'changed registration')
    emit(OUT/'lock.json',dict(files=files,start=sha(OUT/'start.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def tally(rows):
    require(len(rows)==20 and len({r['digest'] for r in rows})==20
            and [r['broken'] for r in rows].count(0)==4 and sum(r['broken']==17 for r in rows)==2,
            'incomplete camera group')
    times = [s['ms'] for r in rows for s in (r,r['adverse'])]
    def valid(r):
        return r['bound'] and r['timely'] and 0.<=r['ms']<=200.
    good = [r for r in rows if valid(r)]
    initial = sum(not r['broken'] and r['surface']=='CONTINUOUS' for r in good)
    opened = sum(r['broken']>0 and r['surface']=='GAP' for r in good)
    negative = sum(valid(r['adverse']) and r['adverse']['surface']=='UNKNOWN' for r in rows)
    return dict(initial=initial,gaps=opened,adverse=negative,worst_ms=max(times),
                unknown=sum(r['surface']=='UNKNOWN' for r in rows),
                false_continuous=sum(r['broken']>0 and r['surface']=='CONTINUOUS' for r in rows),
                false_gap=sum(not r['broken'] and r['surface']=='GAP' for r in rows),
                passed=(initial,opened,negative)==(4,16,20))


def summarize(rows):
    require(len(rows)==180 and len({r['digest'] for r in rows})==180
            and len({r['shutter'] for r in rows})==180,'missing or repeated shutters')
    scores = [tally([r for r in rows if r['pose']==i]) for i in range(9)]
    totals = {k:sum(p[k] for p in scores[1:]) for k in
              ('initial','gaps','unknown','false_gap','false_continuous','adverse')}
    return dict(poses=scores,perturbations=totals,worst_ms=max(r['worst_ms'] for r in scores),
                passed=all(r['passed'] for r in scores),authority=False,new_families=0,qualification=False)


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and lock['start']==sha(OUT/'start.json')
            and registration()==read(OUT/'start.json') and list(lock['files'])==[n+'.json' for n in NAMES]
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'unverified photos')
    cases = []
    for name,record in read(STATION)['ledger'].items():
        history = labels.material(RAW/name,record)
        for (_,broken),items,stop in zip(history,read(OUT/(name+'.json')),record['views'],strict=True):
            for i,(item,meta) in enumerate(zip(items,stop['views'],strict=True)):
                require(item['shutter']==meta['sha256'] and item['stamp']==stop['stamp']
                        and item['digest']!=item['adverse']['digest'],'shifted or ineffective control')
                cases.append(dict(item,pose=i,name=name,broken=broken))
    stats = summarize(cases)
    emit(OUT/'scores.json',cases)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        capture()
