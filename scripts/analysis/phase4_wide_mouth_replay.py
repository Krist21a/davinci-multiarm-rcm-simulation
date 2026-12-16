"""First-shot comparison of two native strip centres. Raw wide only, no reference promotion."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import phase4_wide_gap_stations as control
from phase4_wide_gap_stations import (RAW,ROOT,rig,require,read,sha,emit,NAMES,STATION,readout,base,labels)
import phase4_wide_mouth as sensor

ID = 'phase4_wide_mouth_v1'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'/control.ID
PIN = '4b4d31ed3ea55b3680a18b83e3907d0f4319bbf70e02e5568f98c2f309861ae1'
CURVED = control.HOME


def registration():
    lock = read(HOME/'lock.json')
    summary = read(HOME/'summary.json')
    require(sha(HOME/'summary.json')==PIN==sha(control.OUT/'summary.json')
            and summary['lock']==sha(HOME/'lock.json') and summary['scores']==sha(HOME/'scores.json')
            and lock['start']==sha(HOME/'start.json') and control.registration()==read(HOME/'start.json')
            and all(sha(control.OUT/k)==v for k,v in lock['files'].items())
            and summary['perturbations']['unknown']==33 and not summary['passed'],'unknown prior')
    base.prior.trial.verify(base.prior.entry.TRIPLET)
    plan = read(HOME/'start.json')
    paths = [Path(__file__),Path(control.__file__),Path(sensor.__file__),
             *(HOME/k for k in ('start.json','lock.json','scores.json','summary.json'))]
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(plan,id=ID,previous=PIN,triplets=rig.NAMES,
                amendment='After observing the prior 34 unknowns, change only the centre of the 4 px '
                          'transect. Measure the median front in three central bins. At 25 px or deeper '
                          'require continuous stock at the original coordinate. Otherwise locate a mouth '
                          'on the 3 px transverse section starting 1 px beyond the front. Require both '
                          'walls, width 4..24 px and at most 2 px shift. One observation, no search, '
                          'no fallback. Retain all original fit, depth and width limits; require GAP on '
                          'the re-centred strip. No per-image selection and no change to the old scores.',
                additional='Require all nine positions and all controls as before, plus the original 40 '
                           'triplet stops and 40 background suppressions with no losses. Report every '
                           'gained, lost, incorrect and unavailable observation; missing is not success. '
                           'All are reused development images. No metric, authority or new families.')


def one(camera,data,stamp,digest):
    a = readout(camera,data)
    rgb,d,valid = data
    keep = valid&(d<=.17)
    b = readout(camera,(rgb,np.where(keep,d,np.float32(0)),keep))
    return dict(a,adverse=b,stamp=stamp,shutter=digest)


def acquire():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    files = {}
    with sensor.channel() as camera:
        for name,record in read(STATION)['ledger'].items():
            rows = []
            for frame in record['views']:
                for view in frame['views']:
                    path = RAW/name/'station'/view['file']
                    require(sha(path)==view['sha256'],'changed image')
                    with np.load(path,allow_pickle=False) as z:
                        values = z['rgb'],z['native_independent'],z['independent_valid']
                    rows.append(one(camera,values,frame['stamp'],view['sha256']))
            path = OUT/(name+'.json')
            emit(path,rows)
            files[path.name] = sha(path)
        refs = read(base.RECORD/'start.json')['frames']
        for name in rig.NAMES:
            rows = []
            for key in base.KEYS:
                meta = refs[name][key]
                rows.append(one(camera,base.load(name,key,meta),meta['stamp'],meta['sha256']))
            path = OUT/('triplet_'+name+'.json')
            emit(path,rows)
            files[path.name] = sha(path)
    require(plan==registration(),'source drift')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def compare(item,old,expected):
    require(item['digest']==old['digest'] and item['stamp']==old['stamp']
            and item['bound'] and item['adverse']['bound'] and item['adverse']['digest']!=item['digest'],
            'unbound or changed original shutter')
    ok = item['surface']==expected and item['timely']
    return dict(item,expected=expected,previous=old['surface'],correct=ok,
                gained=ok and old['surface']!=expected,lost=not ok and old['surface']==expected)


def tally(rows):
    times = [x['ms'] for r in rows for x in (r,r['adverse'])]
    return dict(n=len(rows),correct=sum(r['correct'] for r in rows),
                gained=sum(r['gained'] for r in rows),lost=sum(r['lost'] for r in rows),
                unknown=sum(r['surface']=='UNKNOWN' for r in rows),
                errors=sum(r['surface'] not in ('UNKNOWN',r['expected']) for r in rows),
                adverse=sum(r['adverse']['surface']=='UNKNOWN' and r['adverse']['timely'] for r in rows),
                worst_ms=max(times))


def summarize(report):
    poses,triplets = report['poses'],report['triplets']
    require(len(poses)==180 and len(triplets)==40
            and len({r['digest'] for r in poses+triplets})==220,'wrong population')
    stats = control.summarize(poses)
    summary = tally(triplets)
    require(sum(x['expected']=='CONTINUOUS' for x in triplets)==8,'unbalanced triplets')
    return dict(stations=tally(poses),triplets=summary,by_position=stats['poses'],
                passed=stats['passed'] and summary['correct']==summary['adverse']==40
                       and summary['worst_ms']<=200.,authority=False,new_families=0,qualification=False)


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
            and read(OUT/'start.json')==registration() and len(lock['files'])==12
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'changed optical evidence')
    originals = read(HOME/'scores.json')
    result = dict(poses=[],triplets=[])
    for name,record in read(STATION)['ledger'].items():
        truths = labels.material(RAW/name,record)
        prior = [x for x in originals if x['name']==name]
        for j,(row,old) in enumerate(zip(read(OUT/(name+'.json')),prior,strict=True)):
            broken = truths[j//9][1]
            require(row['shutter']==old['shutter'] and broken==old['broken'] and j%9==old['pose']
                    and row['adverse']['digest']==old['adverse']['digest'],'different station')
            item = compare(row,old,'GAP' if broken else 'CONTINUOUS')
            result['poses'].append(dict(item,pose=j%9,name=name,broken=broken))
    previous = read(CURVED/'scores.json')
    for name in rig.NAMES:
        for row,old in zip(read(OUT/('triplet_'+name+'.json')),previous[name],strict=True):
            result['triplets'].append(dict(compare(row,old,old['expected']),name=name,state=old['state']))
    stats = summarize(result)
    emit(OUT/'scores.json',result)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats['stations'],stats['triplets'],stats['passed'],flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
