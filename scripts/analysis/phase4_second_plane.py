"""Locked same-history working-plane comparison including every unavailable and refused image."""
from pathlib import Path
import sys

import numpy as np

import phase4_second_relative as previous
from phase4_second_relative import (HOME,ROOT,DATA,read,sha,check,emit,exp,live,SLOTS,review,native,
    prior,optics,NAMES,RECENT,stats)
from phase4_second_replay import lock
import phase4_second_reference as surface

ID = 'phase4_second_plane_v1'
OUT = DATA/ID
BASE = HOME/previous.ID
PIN = '230a10bf6f07d88d06cb88f12e6087bdba35c851e1f61160c376a3bd3b21c7bb'


def registration():
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==previous.registration()
          and read(BASE/'lock.json')==lock(previous.OUT)
          and read(BASE/'summary.json')==dict(previous.summarize(read(BASE/'scores.json')),
              scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')),'changed experiment')
    files = [Path(__file__),Path(surface.__file__),Path(previous.__file__),Path(prior.__file__),
             Path(surface.stage.__file__),review.reach.DESIGN]
    files += [BASE/(k+'.json') for k in ('summary','lock','scores','start')]
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Use the measured near uncut optical diagonal at the original eighth WORK exposure as '
               'a plane datum. Never substitute a missing current point. Remove the normal component only '
               'from the measured next centre if the axes agree within two degrees, the correction is no '
               'larger than 0.15 mm and the measured slit is consistent. Retain the previous absolute '
               'errors, original stops, unadjusted interlocks, 0.05 mm position and repeatability tests. '
               'Keep the existing full-span 4.75 degree projection with the 2 mm cap. Test feasibility '
               'on both reference and current axes. Lock before grading. Compare all historical and new '
               'measurements, count each refusal. No motion, selection, new families or qualification.')


def predict():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    predictions = read(previous.OUT/'predictions.json')
    original,other = read(optics.OUT/'predictions.json'),read(exp.OUT/'continuation/predictions.json')
    model,limits,protocol = review.reach.constants()
    rows = {}
    for name in NAMES:
        group,slot = name.split('/')
        frames = other[slot]['landmarks'] if name in RECENT else original[name]
        check(list(frames)==list(predictions[name]['observed']),'different images')
        path = DATA/name/'run.json'
        check(sha(path)==read(HOME/group/'lock.json')[slot+'/run.json'],'changed event')
        log = read(path)
        station = read(HOME/group/'registration.json')['station']
        row = rows[name] = dict(observed={},proposal=None,reason=None)
        if not frames:
            continue
        ref = surface.reference(log['observations']['settled'],station)
        for tag,frame in frames.items():
            try:
                result = surface.constrain(ref,frame,log[tag],station,model)
            except ValueError as exc:
                result = dict(plane=None,reason=str(exc))
            else:
                check(result['absolute']==predictions[name]['observed'][tag]['absolute'],'changed point')
            row['observed'][tag] = result
        if len(frames)>2:
            keys = live.EXTENSION
            values = [row['observed'][k] for k in keys]
            if any(v['plane'] is None for v in values):
                row['reason'] = 'missing plane'
                continue
            try:
                row['proposal'] = surface.pair(ref,log['continuation']['plan'],[frames[k] for k in keys],
                                  [log[k] for k in keys],values,station,model,limits,protocol)
            except ValueError as exc:
                row['reason'] = str(exc)
    check(start==registration(),'changed source')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def pair(events,keys,nodes,start,control):
    points,errors,changes = [],[],[]
    for i,key in enumerate(keys):
        item = events[key]
        if item['plane'] is None:
            return dict(plane=None,reason=item['reason'])
        node = nodes[start+i-1]
        truth = (node[4,11]+node[5,12])*.5
        check(surface.distance(np.asarray(item['absolute']),truth)==control['absolute']['errors_mm'][i],
              'different original geometry')
        points.append(np.asarray(item['plane']))
        errors.append(surface.distance(points[-1],truth))
        changes.append(item['correction_mm'])
    return dict(plane=dict(errors_mm=errors,repeat_mm=surface.distance(*points)),changes_mm=changes)


def summarize(rows):
    check(list(rows)==NAMES and [n for n,v in rows.items() if v is None]==list(optics.MISSING)
          and [n for n,v in rows.items() if v and v.get('near')]==RECENT[:2],'changed coverage')
    groups = dict(history=[rows[n]['parked'] for n in optics.NAMES if rows[n]],
                  new=[rows[n]['parked'] for n in RECENT],near=[rows[n]['near'] for n in RECENT[:2]])
    result = {}
    for group,items in groups.items():
        valid = [p for p in items if p['plane']]
        check(all(len(p['changes_mm'])==2 and max(map(abs,p['changes_mm']))<=.15 for p in valid),
              'excess plane correction')
        numbers = stats(valid,'plane') if valid else dict(pairs=0,stable=0,precise=0)
        result[group] = dict(numbers,total=len(items),refused=len(items)-len(valid))
    roster = read(previous.BASE/'scores.json')
    for name,slot in zip(RECENT[:2],SLOTS[:2],strict=True):
        roster[slot]['projected'] = rows[name]['projected']
    sweep = prior.summarize(roster)
    return dict(histories=len(rows),interrupted=len(optics.MISSING),frames=sum(len(v)*2 for v in groups.values()),
                plane=result,sweep_original_precision=sweep,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    proposals = read(OUT/'predictions.json')
    controls = read(BASE/'scores.json')
    runtime = native.initial.LuaRuntime()
    model,_,_ = review.reach.constants()
    rows = {}
    for name,item in proposals.items():
        group,slot = name.split('/')
        events = item['observed']
        if not events:
            check(name in optics.MISSING and not controls[name],'missing view')
            rows[name] = None
            continue
        folder = DATA/name
        path = folder/'support.npz'
        check(sha(path)==read(HOME/group/'lock.json')[slot+'/support.npz'],'changed support')
        with np.load(path,allow_pickle=False) as z:
            axes = surface.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
            nodes = z['nodes']
        row = rows[name] = dict(parked=pair(events,optics.TAGS,nodes,248,controls[name]['parked']))
        if len(events)==2:
            continue
        row.update(near=pair(events,live.EXTENSION,nodes,264,controls[name]['near']),
                   reason=item['reason'],projected=[])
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
