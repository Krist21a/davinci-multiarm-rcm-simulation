"""Check locked RGB contour measurements against the entire HOLD development history."""
from pathlib import Path
import sys

import numpy as np

import phase4_hold_local as control
import phase4_hold_visible_v2 as fit
from phase4_hold_local import HOME,ROOT,DATA,read,sha,check,emit,source,previous,STEPS,NEAR,NAMES,sensor

ID = 'phase4_hold_contour_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_hold_contour_worker.py'
OPTICAL = ROOT/'scripts/vision/phase4_hold_contour_fit.py'
PIN = '38324910e21f78a418928a00f375399f4825309fab7933f48eb887e8e436d188'
BASE = HOME/fit.ID


def registration():
    trained = read(BASE/'summary.json')
    files = [Path(__file__),Path(control.__file__),Path(fit.__file__),WORKER,OPTICAL,
             control.WORKER,control.WORKER.with_name('phase4_hold_flow.py'),
             control.WORKER.with_name('s2u3a_outboard_reader_v2.py'),Path(previous.__file__)]
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==fit.registration()
          and trained==dict(fit.summarize(read(BASE/'scores.json')),start=sha(BASE/'start.json'),
                              profile=sha(BASE/'profile.json'),scores=sha(BASE/'scores.json'))
          and trained['used']==[[1920]]*4,'changed training')
    parent = HOME/control.ID
    check(read(parent/'start.json')==control.registration()
          and read(parent/'summary.json')==dict(control.summarize(read(parent/'scores.json')),
            scores=sha(parent/'scores.json'),lock=sha(parent/'lock.json')),'changed baseline')
    for study,names in ((fit,('start','profile','summary','scores')),(control,('start','lock','summary','scores'))):
        for k in names:
            p = HOME/study.ID/(k+'.json')
            check(sha(p)==sha(study.OUT/p.name),'different archive')
            files.append(p)
    return dict(id=ID,model=PIN,parent=sha(parent/'summary.json'),
                files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Reuse the same 36 development histories with both interruptions and 452 calls. '
                       'Detect column 14 in both images by full-window normalized correlation of '
                       'four training-only surface masks. Require interior peak >=0.80 and no competitor '
                       'within 0.03 beyond 4 px. No changes to visibility gates, flow, 1.5 px cycle, '
                       '4 px agreement, depth, width or timing. Reject missing points. Require every '
                       'physical observation in band and verified in 200 ms and all absent depths '
                       'refused in time. First failure ends continuity. After prediction lock compare '
                       'detected centres with the independent contemporaneous mechanical projection. '
                       'Report all rejection counts. Check for complete near coverage and smaller median '
                       'error than the original paired detector separately from width. No new motion, '
                       'holdout, authority, qualification or online timing credit.')


def residuals(points,expected):
    check(len(points)==4 and expected.shape==(4,2),'missing row')
    values = []
    for point,truth in zip(points,expected,strict=True):
        if point is None:
            values.append(None)
        else:
            p = np.asarray(point)
            check(p.shape==(2,) and np.isfinite(p).all() and (p>=0.).all()
                  and (p<=np.array(control.SHAPE[::-1])-1).all(),'bad optical point')
            values.append(float(np.linalg.norm(p-truth)))
    return values


def evidence(name,events,original):
    check(list(events)==list(original),'changed frame set')
    row = source.one(name,events)
    pose = sensor.validate_camera(read(HOME/name.split('/')[0]/'registration.json')['station'])
    nodes = source.support(name)
    for key,sample in row.items():
        reply = events[key]['reply']
        check(events[key]['ids']==original[key]['ids'],'changed exposure')
        if key not in ('arrival','absent'):
            check(reply['points']==events['arrival']['reply']['points'],'reference drift')
            sample['counts'] = reply['filter']
        if key in STEPS:
            current = reply if key=='arrival' else reply['current']
            sample['errors_px'] = residuals(current['points'],previous.locations(nodes[STEPS[key]-1],pose))
    return row


def errors(items):
    check(all(len(it)==4 for it in items),'missing row')
    vals = [v for it in items for v in it if v is not None]
    check(all(type(v) is float and np.isfinite(v) and v>=0. for v in vals),'invalid residual')
    return dict(valid=len(vals),missing=4*len(items)-len(vals),
                median=float(np.median(vals)) if vals else None,maximum=max(vals,default=None))


def summarize(rows):
    report = control.summarize(rows)
    by_tag = {tag:errors([r[tag]['errors_px'] for r in rows.values() if tag in r]) for tag in STEPS}
    near = errors([r[tag]['errors_px'] for r in rows.values() for tag in NEAR if tag in r])
    before = read(HOME/previous.ID/'summary.json')['near']['errors_px']['peak']['median']
    return dict(report,errors_px=by_tag,near_px=near,
                improved=near['valid']==828 and near['median']<before)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    original = read(control.ORIGIN/'predictions.json')
    check(list(predictions)==list(original)==NAMES,'incomplete trials')
    rows = {name:evidence(name,predictions[name],original[name]) for name in NAMES}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['endpoint'],report['first_stop'],report['near_verified'],report['column14'],report['near_px'])
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        registration()
        control.smoke(WORKER)
        print('verified',ID,flush=True)
    elif sys.argv[1:]==['--predict']:
        control.predict(sys.modules[__name__])
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
