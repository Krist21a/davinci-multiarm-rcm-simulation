"""Post hoc left-motion and warning specificity audit. No controller or model change."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import phase4_aperture_state_screen as parent
from phase4_aperture_state_screen import (ROOT,HOME,DATA,read,sha,emit,check,lock,KEYS,base,schedule,
    PARK,KINDS,ROWS,images)
import phase4_support_opportunities as support
import phase4_left_motion as eye
from phase4_left_motion import UNKNOWN,MODES

ID = 'phase4_left_motion_v1'
OUT = DATA/ID
PIN = '79547dfb29f9d0ad67accf0a71839e02dcf04dc941225a113440b01b1b3a6982'
WARN = support.THRESHOLD


def plan():
    p = HOME/parent.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==parent.plan()
          and s==dict(parent.summarize(read(p/'scores.json')),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
          and not s['eligible'] and WARN==.075,'changed paired evidence')
    files = [Path(m.__file__) for m in (parent,support,eye)]+[Path(__file__)]
    return dict(id=ID,parent=PIN,warning_mm=WARN,methods=list(MODES),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Retrospective, after seeing the seven abstentions. Reuse all sealed jaw and corner '
          'measurements, including occlusions. No aperture input. Compare the original projection '
          'with two independent measured corner depths on the same visual axis. Require agreement '
          'of jaw and corner direction beyond 0.12 mm or both inside it and separation <=0.30 mm. '
          'Count artificial missing or opposite jaw and corner evidence separately. At fixed pair '
          'times compare the actual left TCP and median rows 4..7 column 1 transverse motion. Require '
          'both labels correct. Count asymmetry separately using right TCP and column 22. Compare '
          'absolute projected residual above the prior half slip limit with left monitor drift at '
          'the shutter and ideal tangent patch movement between endpoints separately. These are '
          'different quantities. No slip label inferred from the corner. No tuning, motion, clearance '
          'or qualification. Keep direction only as a diagnostic if all recovery pairs are identified '
          'with no errors or accepted conflicts. Keep warnings for further study only with both signs '
          'of each physical proxy, no false alarms and no misses.')


def replay(key,raw):
    p,files,d = base.history(key)
    check((raw is None)==(PARK not in d),'missing anchor')
    if not raw:
        return None
    axis = np.asarray(d['observations']['arrival']['call']['result']['u'],float)
    order = schedule(d)
    check(list(order)==list(raw['observations']) and raw['park']==d[PARK]['digest']
          and d['observations']['arrival']['digest']==raw['loaded'],'changed optical data')
    entries = {}
    prev = None
    for tag,(kind,tick) in order.items():
        r = raw['observations'][tag]
        check((kind,tick)==(r['kind'],r['tick']),'wrong order')
        item = entries[tag] = dict(kind=kind,tick=tick)
        def optical(source,first):
            a = raw['reference'] if first==PARK else raw['observations'][first]
            ids = [d[first]['digest'],d[tag]['digest']]
            obs = eye.observe(a['skin']['corner'],r['skin']['corner'],r[source]['track'],images.K,axis,ids)
            ref = r[source]['measurements']['skin']
            check(ref['ids']==ids and (obs['jaw'] is None or obs['jaw']==ref['jaw_mm'])
                  and (obs['values']['projected'] is None or obs['values']['projected']==ref['delta']['corner_mm']),
                  'different pixel movement')
            return obs
        item['net'] = optical('net',PARK)
        if kind=='recovery':
            if prev:
                item['adjacent'] = optical('adjacent',prev)
            prev = tag
    return entries


def predict():
    spec = plan()
    check(not OUT.exists() and sha(parent.OUT/'lock.json')==sha(HOME/parent.ID/'lock.json')
          and read(parent.OUT/'lock.json')==lock(parent.OUT),'already registered or wrong input')
    previous = read(parent.OUT/'predictions.json')
    check(list(previous)==KEYS,'incomplete comparison')
    OUT.mkdir()
    emit(OUT/'start.json',spec)
    rows = {k:replay(k,v) for k,v in previous.items()}
    check(plan()==spec,'changed registration')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade_one(key,raw):
    p,files,d = base.history(key)
    order = schedule(d)
    check((raw is None)==(PARK not in d),'missing trajectory')
    if raw is None:
        return None
    check(list(order)==list(raw) and all(sha(p/t)==files[p.name+'/'+t]
          for t in ('support.npz','result.json')),'changed trace')
    with np.load(p/'support.npz',allow_pickle=False) as data:
        nodes,tcp,u = data['nodes'],data['tcp'],data['u']
    monitor = read(p/'result.json')['monitor']
    check(nodes.shape==(len(monitor),14,24,3) and np.isfinite(nodes).all()
          and tcp.shape==(len(nodes),2,3,4) and np.isfinite(tcp).all()
          and u.shape==(3,) and abs(np.linalg.norm(u)-1.)<1.e-6
          and ((nodes[352,4:8,22]-nodes[352,4:8,1])@u>0.).all(),'changed support layout')
    prev = None
    results = {}
    for tag,(kind,tick) in order.items():
        i = tick-1
        item = raw[tag]
        check((kind,tick)==(item['kind'],item['tick']) and monitor[i]['time_s']==d[tag]['stamp']
              and ('adjacent' in item)==(kind=='recovery' and prev is not None),'changed time')
        def assess(source,origin,j):
            obs = item[source]
            check(obs['ids']==[d[origin]['digest'],d[tag]['digest']] and j<i
                  and monitor[j]['time_s']==d[origin]['stamp'],'wrong optical pair')
            tool = 1000.*((tcp[i,:,:,3]-tcp[j,:,:,3])@u)*[1.,-1.]
            sheet = [(1.-2.*arm)*float(np.median(1000.*(nodes[i,ROWS,col]-nodes[j,ROWS,col])@u))
                     for arm,col in enumerate((1,22))]
            patch = support.relative(nodes[i],tcp[i],0)-support.relative(nodes[j],tcp[j],0)
            check(np.isfinite(tool).all() and np.isfinite(sheet).all(),'bad motion')
            return dict(jaw=obs['jaw'],values=obs['values'],states=obs['states'],tcp=tool.tolist(),outer=sheet,
                patch_mm=float(1000.*np.median(np.linalg.norm(patch,axis=1))),
                drift_mm=monitor[i]['health']['psm1']['drift_mm'])
        r = results[tag] = dict(kind=kind,tick=tick,net=assess('net',PARK,352))
        if kind=='recovery':
            if prev:
                r['adjacent'] = assess('adjacent',prev,order[prev][1]-1)
            prev = tag
    return results


def stats(records,mode):
    errors = Counter()
    states = Counter()
    truth = Counter()
    mismatched = 0
    controls = []
    jaw_error,corner_error,residuals = [],[],[]
    for v in records:
        j,c = v['jaw'],v['values'][mode]
        decision = v['states'][mode]
        check(decision==eye.jointly(j,c),'different vote')
        a,b = map(eye.direction,(v['tcp'][0],v['outer'][0]))
        truth[a if a==b else 'conflict'] += 1
        mismatched += int((a,b)!=(eye.direction(v['tcp'][1]),eye.direction(v['outer'][1])))
        states[decision] += 1
        if decision!=UNKNOWN:
            if decision!=a or decision!=b:
                errors[a+'/'+b+'->'+decision] += 1
            controls.extend([eye.jointly(j,None),eye.jointly(None,c),
                eye.jointly(j,-c if decision!='quiet' else .6),eye.jointly(-j if decision!='quiet' else -.6,c)])
        if j is not None:
            jaw_error.append(abs(j-v['tcp'][0]))
        if c is not None:
            corner_error.append(abs(c-v['outer'][0]))
        if j is not None and c is not None:
            residuals.append((abs(c-j),v))
    def alarms(field):
        fp = sum(x>WARN and v[field]<=WARN for x,v in residuals)
        fn = sum(x<=WARN and v[field]>WARN for x,v in residuals)
        n = sum(v[field]>WARN for v in records)
        return dict(positive=n,false_alarm=fp,missed=fn,absent=len(records)-len(residuals),
                    supported=bool(0<n<len(records) and len(records)==len(residuals) and not fp and not fn))
    def percentile(x):
        return float(np.percentile(x,95)) if x else None
    return dict(total=len(records),actual=dict(truth),asymmetric=mismatched,states=dict(states),
        errors=dict(errors),correct=len(records)-sum(errors.values())-states[UNKNOWN],
        controls=len(controls),accepted=sum(v!=UNKNOWN for v in controls),jaw_p95_mm=percentile(jaw_error),
        corner_p95_mm=percentile(corner_error),residual_p95_mm=percentile([x for x,v in residuals]),
        warnings=sum(x>WARN for x,v in residuals),patch=alarms('patch_mm'),drift=alarms('drift_mm'))


def summarize(rows):
    check(list(rows)==KEYS,'wrong cohort')
    frames = [v for r in rows.values() if r for v in r.values()]
    check(all(v['kind'] in KINDS for v in frames),'wrong phase')
    groups = {k:[v['net'] for v in frames if v['kind']==k] for k in KINDS}
    groups['adjacent'] = [v['adjacent'] for v in frames if 'adjacent' in v]
    groups['all'] = groups['adjacent']+[v['net'] for v in frames]
    sections = {k:{m:stats(values,m) for m in MODES} for k,values in groups.items()}
    diagnostics = [m for m in MODES if not sections['all'][m]['errors'] and not sections['all'][m]['accepted']
                   and all(sections[k][m]['correct']==len(groups[k])>0 for k in ('recovery','adjacent'))]
    warnings = [m for m in MODES if all(sections['all'][m][k]['supported'] for k in ('patch','drift'))]
    return dict(histories=len(rows),frames=len(frames),sections=sections,direction_only=diagnostics,
                warning_candidates=warnings,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed or scored')
    records = read(OUT/'predictions.json')
    check(list(records)==KEYS,'omitted data')
    rows = {k:grade_one(k,v) for k,v in records.items()}
    result = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print({k:v for k,v in result.items() if k!='sections'},flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score SEAL')
        score(sys.argv[2])
