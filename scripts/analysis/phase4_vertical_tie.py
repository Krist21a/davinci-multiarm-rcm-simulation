"""One tie convention on existing wide post-bite images. Development replay only."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_frontier_trace as trace
from phase4_frontier_trace import (HOME,ROOT,trial,study,live,host,base,previous,SETTING,REFERENCE,
                                   SLOTS,check,read,sha,emit)

ID = 'phase4_vertical_tie_v1'
OUT = trial.DATA/ID
WORKER = ROOT/'scripts/learn/phase4_vertical_tie_worker.py'
TAP = WORKER.with_name('phase4_vertical_trace_worker.py')
BASE = HOME/trace.ID
PIN = '6f8a7a4268b3a55093156af84041e13da3e927cc3aafe06822c93a73a98669df'
GROUPS = (*study.GROUPS,live.ID)
NAMES = [(k,n) for k in GROUPS for n in SLOTS]
MISSING = study.MISSING


def control(k,n):
    return GROUPS[(GROUPS.index(k)+1)%len(GROUPS)],n


def images(k,n):
    return trace.images(k,n) if k==live.ID else study.images(k,n)


def registration():
    r = read(BASE/'summary.json')
    plan = read(BASE/'start.json')
    check(sha(BASE/'summary.json')==PIN and r['scores']==sha(BASE/'scores.json')
          and r['lock']==sha(BASE/'lock.json') and plan==trace.registration()
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                            predictions=sha(trace.OUT/'predictions.json'))
          and r['traced']==22 and r['conflicts']==[r['largest_change']],'changed frontier study')
    sources = dict(plan['sources'])
    earlier = HOME/study.ID
    check(sha(earlier/'summary.json')==read(live.SPEC)['surface_replay']
          and read(earlier/'summary.json')['passed'] and read(earlier/'summary.json')['scores']==sha(earlier/'scores.json')
          and len(set(NAMES))==44 and len(set(MISSING))==3 and set(MISSING)<=set(NAMES),'different sample')
    files = [Path(__file__),WORKER,TAP,Path(trace.__file__),Path(study.__file__),study.WORKER,
             WORKER.with_name('phase4_wide_confirm_worker.py'),WORKER.with_name('phase4_wide_stride_worker.py')]
    for p in (BASE,earlier):
        files.extend(p/(f+'.json') for f in ('start','scores','summary','lock'))
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'source changes')
    return dict(id=ID,sources=sources,source=PIN,names=[list(t) for t in NAMES],
                missing=[list(p) for p in MISSING],controls=[list(control(*t)) for t in NAMES],
                authority=False,new_families=0,qualification=False,
                design='Development data including the exposed failure. Change only the equal-distance '
                       'vertical tie on the stride-four lattice for a 0.20 m post-bite wide frame. Use '
                       'increasing row on a vertical tie. Unchanged columns, phases, full reference, '
                       'model, genuine narrow and WORK witnesses, original interval, interlocks and clocks. '
                       'Expose only the raw localizer and chosen tile in a passive tap. No frame lookup, '
                       'new trial, replacement, additional motion, second stroke, holdouts or qualification. '
                       'Each of 44 histories is replayed on actual and same-mount intact controls with fresh '
                       'resets. Preserve 3 missing second views. Require 88/88 references, 41/41 actual '
                       'paired BELOW_CERT decisions covering 3 mm within 0.80 mm, zero false progress on '
                       '44 intact controls, no optical faults and no read over 200 ms. Require unchanged '
                       'post-bite measurements and intervals on every non-tie. No excursion time claim.')


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = {}
    model,limits,_ = trial.grade.audit.reach.constants()
    models,selection = host.parameters()
    with (study.channel(TAP)() as pipe,
          patch.multiple(previous,SETTINGS=[REFERENCE,SETTING],compact=base.response)):
        for k,n in NAMES:
            main = images(k,n)
            intact = images(*control(k,n))
            station = read(HOME/k/'registration.json')['station']
            records[k+'/'+n] = {label:previous.series(pipe,models,selection,station,(model,limits),main,SETTING,other)
                                for label,other in (('observed',None),('uncut',intact))}
            print(k,n,flush=True)
    check(registration()==plan,'changed experiment')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def lattice(row):
    raw,chosen = row['raw'],row['chosen']
    check(len(raw)==len(chosen)==2 and all(type(x) is int and 0<=x<=384 for x in (*raw,*chosen)),
          'invalid window')
    x,y = raw
    old = [x+(1-x+2)%4-2,y+(1-y+2)%4-2]
    check(chosen==[old[0],y+(1-y+1)%4-1] and abs(chosen[1]-y)==abs(old[1]-y),'wrong lattice')
    return chosen!=old


def summary(rows):
    check(list(rows)==[k+'/'+n for k,n in NAMES],'wrong denominator')
    refs,post,controls,calls,changes,other = [],[],[],[],[],[]
    for (k,n),(key,pair) in zip(NAMES,rows.items(),strict=True):
        check(list(pair)==['observed','uncut'],'missing control')
        for label,seq in pair.items():
            ref = seq[0]
            check(len(seq) in (1,2) and (not ref['accepted'] or ref['raw']=='UNCUT')
                  and (len(seq)==1 or ref['accepted']),'uncommitted reading')
            refs.append(ref)
            calls.extend(seq)
            if len(seq)==1:
                continue
            r = seq[1]
            changed = lattice(r['lattice'])
            if label=='uncut':
                check(r['accepted'] is None,'control granted authority')
                controls.append(r)
                if changed:
                    other.append(key)
            else:
                check((k,n) not in MISSING,'fabricated observation')
                post.append(r)
                if changed:
                    changes.append(key)
    accepted = sum(r['accepted'] for r in refs)
    joint = sum(r['accepted'] and r['accurate'] and r['raw']=='BELOW_CERT' and
                r['interval'][0]<=3.<=r['interval'][1] and abs(r['mm']-3.)<=.80 for r in post)
    drift = sum(not lattice(r['lattice']) and (r['mm']!=r['original_mm'] or r['interval']!=r['original_interval'])
                for r in post)
    false = sum(r['raw'] not in ('UNKNOWN','UNCUT') for r in controls)
    errors = sum(r['reason'] in ('unexpected_inference_error','read_inference_error') for r in calls)
    late = sum(not r['timely'] or not 0.<r['ms']<=200. for r in calls)
    return dict(accepted=accepted,posts=len(post),joint=joint,controls=len(controls),false_progress=false,
                missing=len(MISSING),calls=len(calls),late=late,errors=errors,max_ms=max(r['ms'] for r in calls),
                post_ties=changes,control_ties=other,drift=drift,authority=False,new_families=0,qualification=False,
                passed=accepted==88 and len(post)==joint==41 and len(controls)==44 and not false
                       and not errors and not late and not drift)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed replay')
    records = read(OUT/'predictions.json')
    check(list(records)==[k+'/'+n for k,n in NAMES],'missing slot')
    earlier = read(HOME/study.ID/'scores.json')
    rows = {}
    with patch.object(previous,'compact',base.response):
        for (k,n),(key,pair) in zip(NAMES,records.items(),strict=True):
            main = images(k,n)
            check(('second' not in main[1])==((k,n) in MISSING),'changed history')
            result = rows[key] = {}
            for label,other in (('observed',None),('uncut',images(*control(k,n)))):
                seq = pair[label]
                data = result[label] = previous.grade(seq,SETTING,main,other)
                if len(data)==2:
                    tap, = seq['second']['row']['lattice']
                    data[1]['lattice'] = tap
                    if other is None:
                        if k==live.ID:
                            item = read(trace.BASE/'audit/scores.json')[n]
                            check(item['bite']['passed'] and item['bite']['exact_three'],'unverified post')
                            q = item['second']
                            values = q['wide_mm'],q['interval_mm']
                        else:
                            q = earlier[key]['observed'][1]
                            values = q['mm'],q['interval']
                        data[1].update(original_mm=values[0],original_interval=values[1])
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
