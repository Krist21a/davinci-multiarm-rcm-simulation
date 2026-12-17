"""Inward rasterization at the very first station, preserving thresholds and measured depths."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_intact_trace as evidence
import phase4_vertical_tie as prior
from phase4_vertical_tie import (HOME,ROOT,trial,study,host,base,previous,SETTING,REFERENCE,SLOTS,
                                 check,read,sha,emit)
from phase4_surface_reference import native,challenge,challenge_grade

ID = 'phase4_entry_raster_v1'
OUT = trial.DATA/ID
BASE = HOME/evidence.ID
PIN = '3878a4e18160dcf2897b1d8226b2c70a4926daecf38f4e55d99a1e108f599558'
WORKER = ROOT/'scripts/learn/phase4_entry_raster_worker.py'
TAP = WORKER.with_name('phase4_entry_raster_trace.py')
LATEST = evidence.current
GROUPS = (*prior.GROUPS,LATEST.ID)
NAMES = [(k,n) for k in GROUPS for n in SLOTS]
MISSING = (*prior.MISSING,(LATEST.ID,SLOTS[-1]))


def control(k,n):
    return GROUPS[(GROUPS.index(k)+1)%len(GROUPS)],n


def images(k,n):
    if k!=LATEST.ID:
        return prior.images(k,n)
    with (patch.object(trial.camera,'VIEWS',native.camera.VIEWS),
          patch.object(previous.prior,'MISSING',MISSING[-1])):
        return previous.prior.history(k,n)


def registration():
    r = read(BASE/'summary.json')
    plan = read(BASE/'start.json')
    check(sha(BASE/'summary.json')==PIN and r['scores']==sha(BASE/'scores.json')
          and r['lock']==sha(BASE/'lock.json') and plan==evidence.registration()
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                            predictions=sha(evidence.OUT/'predictions.json'))
          and r['matched']==8 and r['failed']==1,'changed ray trace')
    earlier = HOME/prior.ID
    proof = read(earlier/'summary.json')
    check(sha(earlier/'summary.json')==read(LATEST.SPEC)['vertical_tie'] and proof['passed']
          and proof['scores']==sha(earlier/'scores.json') and proof['lock']==sha(earlier/'lock.json')
          and len(set(NAMES))==48 and len(set(MISSING))==4 and set(MISSING)<=set(NAMES),'changed history')
    sources = dict(plan['sources'])
    files = [Path(__file__),WORKER,TAP,Path(evidence.__file__),Path(prior.__file__),prior.WORKER,
             study.WORKER,WORKER.with_name('s2u3b1_slit_reader_v5_1.py')]
    for folder in (BASE,earlier):
        files.extend(folder/(f+'.json') for f in ('start','lock','scores','summary'))
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    return dict(id=ID,sources=sources,source=PIN,names=[list(t) for t in NAMES],missing=[list(t) for t in MISSING],
                controls=[list(control(*t)) for t in NAMES],authority=False,new_families=0,qualification=False,
                design='Development only, including the exposed failure. On the intact wide first station '
                       'only, select the nearest of the four bracketing pixel centres on the forward side '
                       'of the projected tangent if within half the pixel diagonal. If no such centre '
                       'exists keep the ordinary nearest centre. Select using coordinates only, never '
                       'depth or label. Do not change any depth, threshold, projection, remaining pixel, '
                       'segment count, network, history, veto, exposure, physical evidence or qualification. '
                       'Evaluate every sealed non-overlapping P1 mount, before and after a genuine first '
                       'cut if available and versus another intact mount of the same kind. Challenge both '
                       'versions with each genuine cut as a new intact image. No synthetic replacement. '
                       'Require 96/96 intact decisions, 44/44 eligible accurate joint post-bite readings '
                       'covering 3 mm within 0.80 mm, zero false progress on 48 controls and zero mistaken '
                       'intact calls on 44 cut challenges. Require all 276 calls within 200 ms and no '
                       'inference errors. Preserve four missing post images. No full-trip latency claim.')


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    model,limits,_ = trial.grade.audit.reach.constants()
    models,selection = host.parameters()
    records = {}
    with study.channel(prior.WORKER)() as pipe:
        for k,n in NAMES:
            records[k+'/'+n] = dict(old_cut=challenge(pipe,images(k,n)))
    with study.channel(TAP)() as pipe,patch.multiple(previous,SETTINGS=[REFERENCE,SETTING],compact=base.response):
        for k,n in NAMES:
            main = images(k,n)
            intact = images(*control(k,n))
            station = read(HOME/k/'registration.json')['station']
            row = records[k+'/'+n]
            for label,other in (('observed',None),('uncut',intact)):
                row[label] = previous.series(pipe,models,selection,station,(model,limits),main,SETTING,other)
            row['cut'] = challenge(pipe,main)
            print(k,n,flush=True)
    check(registration()==plan,'changed protocol')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def validate(row):
    line = np.asarray(row['line'],float)
    check(line.shape==(3,2) and np.isfinite(line).all(),'invalid endpoint')
    p,q,_ = line
    u,v = q-p
    check(u*u+v*v>0.,'zero tangent')
    regular = np.rint(p).tolist()
    candidates = []
    for x in (int(np.floor(p[0])),int(np.floor(p[0]))+1):
        for y in (int(np.floor(p[1])),int(np.floor(p[1]))+1):
            dx,dy = x-p[0],y-p[1]
            if dx*u+dy*v>=0. and dx*dx+dy*dy<=.5:
                candidates.append((dx*dx+dy*dy,[x,y]))
    chosen = regular
    if candidates and not any(c==regular for _,c in candidates):
        chosen = min(candidates)[1]
    check(chosen==row['chosen'],'different geometric rounding')
    return regular!=chosen

def summary(rows):
    check(list(rows)==[k+'/'+n for k,n in NAMES],'wrong denominator')
    refs,post,controls,calls,touched,tests = [],[],[],[],[],[]
    for (k,n),(key,pair) in zip(NAMES,rows.items(),strict=True):
        check(list(pair)==['observed','uncut','old_cut','cut'],'missing challenge')
        for label in ('observed','uncut'):
            seq = pair[label]
            first = seq[0]
            endpoint = first['endpoint']
            check(len(seq) in (1,2) and len(endpoint)<=1 and (len(seq)==1 or first['accepted'])
                  and (not first['accepted'] or first['raw']=='UNCUT' and len(endpoint)==1),'wrong reference')
            if endpoint and validate(endpoint[0]) and label=='observed':
                touched.append(key)
            check(endpoint==pair['observed'][0]['endpoint'],'inconsistent rasterization')
            calls.extend(seq)
            refs.append(first)
            if len(seq)==2:
                if label=='uncut':
                    check(seq[1]['accepted'] is None,'false authority')
                    controls.append(seq[1])
                else:
                    check((k,n) not in MISSING,'invented observation')
                    post.append(seq[1])
        old,new = pair['old_cut'],pair['cut']
        if (k,n) in MISSING:
            check(old is None and new is None,'invented challenge')
        else:
            check(old and new and old['digest']==new['digest'],'unmatched challenge')
            tests.append((old,new))
            calls.extend([old,new])
    accepted = sum(r['accepted'] for r in refs)
    joint = sum(r['accepted'] and r['accurate'] and r['raw']=='BELOW_CERT' and
                r['interval'][0]<=3.<=r['interval'][1] and abs(r['mm']-3.)<=.80 for r in post)
    false = sum(r['raw'] not in ('UNKNOWN','UNCUT') for r in controls)
    errors = sum(r['reason'] in ('unexpected_inference_error','read_inference_error') for r in calls)
    invalid = sum(not a['valid'] or not b['valid'] for a,b in tests)
    late = sum(not r['timely'] or not 0.<r['ms']<=200. for r in calls)
    hits = [sum(t[i]['raw']=='UNCUT' for t in tests) for i in range(2)]
    return dict(accepted=accepted,posts=len(post),joint=joint,controls=len(controls),false_progress=false,
                different=touched,missing=len(MISSING),calls=len(calls),late=late,errors=errors,
                challenges=len(tests),false_intact=hits,invalid=invalid,max_ms=max(r['ms'] for r in calls),
                authority=False,new_families=0,qualification=False,
                passed=accepted==96 and len(post)==joint==44 and len(controls)==48 and not false
                       and len(tests)==44 and not any(hits) and len(calls)==276 and not errors and not late
                       and not invalid)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed observations')
    records = read(OUT/'predictions.json')
    check(list(records)==[k+'/'+n for k,n in NAMES],'missing slot')
    rows = {}
    with patch.object(previous,'compact',base.response):
        for (k,n),(key,pair) in zip(NAMES,records.items(),strict=True):
            main = images(k,n)
            proof = read(HOME/k/'audit/scores.json')[n]
            check(('second' not in main[1])==((k,n) in MISSING),'changed exposure availability')
            if (k,n) in MISSING:
                check(not proof['bite'] and not proof['second'],'missing closure record')
            else:
                check(proof['bite']['exact_three'] and proof['bite']['passed'],'invalid physical witness')
            row = rows[key] = {}
            for label,other in (('observed',None),('uncut',images(*control(k,n)))):
                seq = pair[label]
                tap = seq['pair']['row'].pop('endpoint')
                data = row[label] = previous.grade(seq,SETTING,main,other)
                data[0]['endpoint'] = tap
            for label in ('old_cut','cut'):
                row[label] = challenge_grade(pair[label],main)
    report = summary(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
