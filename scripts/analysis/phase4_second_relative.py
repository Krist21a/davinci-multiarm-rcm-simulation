"""Paired sensitivity to tool anchoring and blade angle. Never continue a halted history."""
from pathlib import Path
import sys

import numpy as np

import phase4_second_restage as prior
from phase4_second_restage import HOME,ROOT,DATA,read,sha,check,emit,exp,live,SLOTS,review,native,previous
import phase4_second_landmark as optics
import phase4_second_bisector as pose

ID = 'phase4_second_relative_v1'
OUT = DATA/ID
BASE = HOME/prior.ID
PIN = '299c8976ac9df1cb221d55af42daba8833944aaa4eb85326430f862efff405e5'
LENS = HOME/optics.ID
RECENT = [exp.ID+'/'+n for n in SLOTS]
NAMES = optics.NAMES+RECENT
KINDS = ('absolute','relative')


def registration():
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==prior.registration()
          and read(BASE/'lock.json')==previous.replay.lock(prior.OUT)
          and read(BASE/'summary.json')==dict(prior.summarize(read(BASE/'scores.json')),
              scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')),'changed projection')
    check(sha(LENS/'summary.json')=='bc7ace99c16102e5f1937ca401907c7683795cb6378991069046e3c3a0dc8512'
          and read(LENS/'lock.json')==previous.replay.lock(optics.OUT)
          and read(LENS/'summary.json')==dict(optics.summarize(read(LENS/'scores.json')),
              lock=sha(LENS/'lock.json'),scores=sha(LENS/'scores.json')),'changed history')
    files = [Path(__file__),Path(pose.__file__),Path(prior.__file__),Path(optics.__file__),
             Path(pose.stage.previous.__file__),Path(pose.kinematics.__file__),review.reach.DESIGN]
    files += [folder/(k+'.json') for folder in (BASE,LENS) for k in ('summary','lock','scores','start')]
    return dict(id=ID,parent=PIN,files={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Keep 52 previous histories and four recent histories separate. On all original pairs and '
               'all available near pairs, compare fixed calibrated camera coordinates to current encoder '
               'tip plus the optical target-to-tip displacement. Verify the original absolute measure and '
               'retain both individual errors and agreement at 0.05 mm. No per-slot choice or replacement. '
               'Separately change the 4.75 degree setting to the nominal bisector used on the first stroke, '
               'holding full-span centring, start/end checks and the 2 mm cap fixed. Evaluate both existing '
               'near pairs after the lock using the same native restoration, damage and independent pose '
               'checks and retain the original absolute precision criterion for the combined count. '
               'Known histories, no new samples or controls, no actuation or qualification.')


def predict():
    setup = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',setup)
    original = read(optics.OUT/'predictions.json')
    other = read(exp.OUT/'continuation/predictions.json')
    model,limits,protocol = review.reach.constants()
    rows = {}
    for name in NAMES:
        group,slot = name.split('/')
        current = name in RECENT
        frames = other[slot]['landmarks'] if current else original[name]
        expect = ([] if name in optics.MISSING else list(optics.TAGS))
        if current and slot in SLOTS[:2]:
            expect += list(live.EXTENSION)
        check(list(frames)==expect,'extra or missing image')
        path = DATA/name/'run.json'
        check(sha(path)==read(HOME/group/'lock.json')[slot+'/run.json'],'changed event')
        log = read(path)
        station = read(HOME/group/'registration.json')['station']
        item = rows[name] = dict(observed={},proposal=None,reason=None)
        for tag,frame in frames.items():
            item['observed'][tag] = pose.measure(frame,log[tag],station,model)
        if len(frames)>2:
            views = [frames[k] for k in live.EXTENSION]
            readings = [log[k] for k in live.EXTENSION]
            try:
                item['proposal'] = pose.project(log['continuation']['plan'],views,readings,station,
                                                model,limits,protocol)
            except ValueError as exc:
                item['reason'] = str(exc)
    check(setup==registration(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',previous.replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def accuracy(events,tags,nodes,start,reference):
    result = {}
    for kind in KINDS:
        points = [pose.geo.array(events[k][kind],(3,)) for k in tags]
        errors = []
        for i,key in enumerate(tags):
            node = nodes[start+i-1]
            truth = (node[4,11]+node[5,12])*.5
            error = pose.distance(points[i],truth)
            check(reference[key]['digest']==events[key]['digest']
                  and (kind!='absolute' or abs(error-reference[key]['error_mm'])<1.e-9),
                  'unmatched control')
            errors.append(error)
        result[kind] = dict(errors_mm=errors,repeat_mm=pose.distance(*points))
    return result


def stats(pairs,kind):
    values = [p[kind] for p in pairs]
    errors = [x for p in values for x in p['errors_mm']]
    check(len(errors)==len(values)*2 and all(len(v['errors_mm'])==2 for v in values)
          and all(np.isfinite(v) and v>=0. for v in errors+[p['repeat_mm'] for p in values]),'invalid error')
    return dict(pairs=len(values),median_mm=float(np.median(errors)),max_mm=max(errors),
                stable=sum(p['repeat_mm']<=.05 for p in values),
                precise=sum(p['repeat_mm']<=.05 and max(p['errors_mm'])<.05 for p in values))


def summarize(rows):
    check(list(rows)==NAMES and [n for n,v in rows.items() if v is None]==list(optics.MISSING)
          and [n for n,v in rows.items() if v and v.get('near')]==RECENT[:2],'changed observations')
    groups = dict(history=[rows[n]['parked'] for n in optics.NAMES if rows[n]],
                  new=[rows[n]['parked'] for n in RECENT],near=[rows[n]['near'] for n in RECENT[:2]])
    counts = {k:{mode:stats(items,mode) for mode in KINDS} for k,items in groups.items()}
    check(counts['history']['absolute']['precise']==15 and counts['history']['absolute']['stable']==39
          and counts['near']['absolute']['precise']==1,'changed control scores')
    trial = read(BASE/'scores.json')
    for name,slot in zip(RECENT[:2],SLOTS[:2],strict=True):
        trial[slot]['projected'] = rows[name]['projected']
    assessed = prior.summarize(trial)
    return dict(histories=len(rows),interrupted=len(optics.MISSING),frames=sum(len(v)*2 for v in groups.values()),
                comparison=counts,sweep=assessed,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==previous.replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    proposals = read(OUT/'predictions.json')
    history = read(LENS/'scores.json')
    fresh = read(HOME/exp.ID/'continuation/scores.json')
    runtime = native.initial.LuaRuntime()
    model,_,_ = review.reach.constants()
    rows = {}
    for name,item in proposals.items():
        group,slot = name.split('/')
        events = item['observed']
        if not events:
            check(name in optics.MISSING and not history[name],'missing successful view')
            rows[name] = None
            continue
        source = fresh[slot]['targets'] if name in RECENT else history[name]
        folder = DATA/name
        path = folder/'support.npz'
        check(sha(path)==read(HOME/group/'lock.json')[slot+'/support.npz'],'changed mechanical archive')
        with np.load(path,allow_pickle=False) as z:
            axes = pose.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
            nodes = z['nodes']
        row = rows[name] = dict(parked=accuracy(events,optics.TAGS,nodes,248,source))
        if len(events)==2:
            continue
        row.update(near=accuracy(events,live.EXTENSION,nodes,264,source),reason=item['reason'],projected=[])
        if item['proposal']:
            baseline = native.base.DamageBaseline(read(folder/'uncut.json'))
            edges = read(folder/'final.json')
            for i,target in enumerate(item['proposal']['projections']):
                check(target['digest']==events[live.EXTENSION[i]]['digest'],'changed target')
                row['projected'].append(prior.assess(runtime,model,axes,nodes[263+i],edges,baseline,target))
    report = summarize(rows)
    check(read(OUT/'start.json')==registration(),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),lock=pin))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction digest')
        score(sys.argv[2])
