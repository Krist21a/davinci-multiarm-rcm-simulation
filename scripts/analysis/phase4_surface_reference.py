"""Prespecified intact-reference depth experiment. Optical development data only, no commands."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import phase4_route_depth as evidence
import phase4_reference_canonical as former
from phase4_reference_horizontal import (ROOT,HOME,SLOTS,trial,host,check,read,sha,emit,previous,base,
                                         SETTING,REFERENCE,native)
from phase4_reference_canonical import prior

ID = 'phase4_surface_reference_v1'
OUT = trial.DATA/ID
WORKER = ROOT/'scripts/learn/phase4_surface_reference_worker.py'
SOURCE = HOME/evidence.ID
PIN = '3c3adea4dc008417aace73a2116bc911b75c25c7c0c10d4b9589729db89da3f6'
BASE = HOME/former.ID
CONTROL = '10472dcca7275449806033dd6b7f96e1b777edfaa08773f8bcc42a9aafb979c9'
GROUPS = (*prior.GROUPS,*(m.ID for m in evidence.STUDIES))
NAMES = [(k,n) for k in GROUPS for n in SLOTS]
MISSING = (*prior.MISSING,(GROUPS[-1],SLOTS[-1]))
LIMIT = 200.


def control(k,n):
    return GROUPS[(GROUPS.index(k)+1)%len(GROUPS)],n


def images(k,n):
    if k in prior.GROUPS:
        return prior.images(k,n)
    check((k,n) in NAMES,'unlisted slot')
    with (patch.object(trial.camera,'VIEWS',native.camera.VIEWS),
          patch.object(previous.prior,'MISSING',MISSING[-1])):
        return previous.prior.history(k,n)


def registration():
    a = read(SOURCE/'summary.json')
    study = read(SOURCE/'start.json')
    history = read(BASE/'summary.json')
    old = read(BASE/'start.json')
    check(sha(SOURCE/'summary.json')==PIN and a['start']==sha(SOURCE/'start.json')
          and a['scores']==sha(SOURCE/'scores.json') and study==evidence.registration()
          and a['exact_frames']==0 and a['matched_rays']==a['rays']==197,'wrong depth witness')
    check(sha(BASE/'summary.json')==CONTROL and history['passed'] and history['accepted']==64
          and history['joint']==30 and history['scores']==sha(BASE/'scores.json')
          and history['lock']==sha(BASE/'lock.json')==sha(former.OUT/'lock.json')
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),predictions=sha(former.OUT/'predictions.json'))
          and old==former.registration() and old['names']==[list(p) for p in prior.NAMES],
          'wrong optical reference')
    check(len(NAMES)==len(set(NAMES))==40 and len(set(MISSING))==3 and set(MISSING)<=set(NAMES),
          'incorrect denominator')
    files = [Path(__file__),WORKER,Path(evidence.__file__),Path(former.__file__),former.WORKER,
             Path(prior.__file__),Path(previous.__file__),Path(previous.prior.__file__),
             WORKER.with_name('s2u3b1_slit_reader_v5_1.py'),WORKER.with_name('s2u3b1_planes.py'),
             WORKER.with_name('s1b_reader_v4_1.py')]
    for p,keys in ((SOURCE,('start','summary','scores')),(BASE,('start','lock','scores','summary'))):
        files.extend(p/(key+'.json') for key in keys)
    sources = dict(old['sources'])
    sources.update(study['sources'])
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed sources')
    return dict(id=ID,sources=sources,trace=PIN,previous=CONTROL,names=[list(t) for t in NAMES],
                missing=[list(p) for p in MISSING],controls=[list(control(*t)) for t in NAMES],
                design='Ten exposed, non-independent P1 cohorts. On the intact wide reference alone, '
                       'use one bounded cross-neighbour depth estimate after the original neural forward '
                       'and local tile calibration. Only class zero with nine valid non-gap labels, '
                       'identical RGB on the five-point cross, centre strictly nearer than every axial '
                       'neighbour and cross depth range <=2 mm. Move no farther than the nearest neighbour '
                       'or 0.5 mm. Never fill missing or more distant pixels. No change to the 2 mm '
                       'depth test, banks, aperture, reference token, narrow channel, history or vetoes. '
                       'Fresh history for each real sequence and each intact challenge. Separately '
                       'present every available genuine post-bite image to each wide reader as a fresh '
                       'reference and discard all of these probes. No re-exposure, fabrication, retry, '
                       'qualification, new family, movement, use of clean depth or site lookup.',
                criteria='Require 80/80 intact references, 37/37 observed post-bite joint BELOW_CERT '
                         'within 0.80 mm and covering 3 mm, zero progress on 40 intact challenges, '
                         'zero UNCUT on 37 actual cut-as-reference challenges for the candidate, '
                         'no spurious terminal certificate or reader errors on either set of cut probes, '
                         'and all calls and processing charges <=200 ms. Report old challenges too. '
                         'No inference on full excursion time. Retain every failure and all three '
                         'unavailable post-bite frames. No substitutes.',
                authority=False,qualification=False,new_families=0)


def channel(worker):
    with patch.object(base,'WORKER',worker):
        return base.channel()


def challenge(pipe,main):
    log,frames = main
    if 'second' not in frames:
        return None
    check(pipe.request(dict(reset=True))==dict(reset=True),'stale reader')
    R,t = trial.sensor.validate_camera(log['second'])
    start = perf_counter_ns()
    raw = base.response(*frames['second'],REFERENCE)
    digest = host.optics.fingerprint(raw)
    row = host.wide_read(pipe,raw,(0,4),True,dict(R=R,t=t))
    check(pipe.request(dict(commit=False,tick=4,state='READ'))==dict(committed=False),'failed discard')
    return dict(row=row,ms=(perf_counter_ns()-start)*1.e-6,digest=digest)


def predict():
    spec = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    model,limits,_ = trial.grade.audit.reach.constants()
    models,selection = host.parameters()
    records = {}
    with channel(former.WORKER)() as pipe:
        for k,n in NAMES:
            records[k+'/'+n] = dict(old_cut=challenge(pipe,images(k,n)))
    with (channel(WORKER)() as pipe,
          patch.multiple(previous,SETTINGS=[REFERENCE,SETTING],compact=base.response)):
        for k,n in NAMES:
            main = images(k,n)
            intact = images(*control(k,n))
            station = read(HOME/k/'registration.json')['station']
            row = records[k+'/'+n]
            for case,other in (('observed',None),('uncut',intact)):
                row[case] = previous.series(pipe,models,selection,station,(model,limits),main,SETTING,other)
            row['cut'] = challenge(pipe,main)
            print(k,n,flush=True)
    check(registration()==spec,'different protocol')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def challenge_grade(event,main):
    log,frames = main
    if 'second' not in frames:
        check(event is None,'invented cut')
        return None
    raw = base.response(*frames['second'],REFERENCE)
    row = event['row']
    check(event['digest']==host.optics.fingerprint(raw) and row['state']=='READ' and row['reference'] is True
          and (row['epoch'],row['tick'])==(0,4) and row['attempt_at_pause']==1 and row['retry_cause'] is None
          and row['R']==log['second']['cam_R'] and row['t']==log['second']['cam_t']
          and row['focal']==base.window.FOCAL,'invalid cut challenge')
    valid = row['action'] in ('BELOW_CERT','UNKNOWN','UNCUT') and row['reason'] not in (
        'unexpected_inference_error','read_inference_error')
    values = (event['ms'],row['ready_to_reply_ms'],row['wall_ms'])
    return dict(raw=row['raw_action'],valid=valid,reason=row['reason'],digest=event['digest'],
                timely=all(0.<v<=LIMIT for v in values),ms=max(values))


def summary(rows):
    check(list(rows)==[k+'/'+n for k,n in NAMES],'changed slots')
    first,post,controls,cut,old,times = [],[],[],[],[],[]
    rejected = []
    for (k,n),item in zip(NAMES,rows.values(),strict=True):
        check(list(item)==['observed','uncut','old_cut','cut'],'missing test')
        for mode in ('observed','uncut'):
            seq = item[mode]
            check(len(seq) in (1,2) and (not seq[0]['accepted'] or seq[0]['raw']=='UNCUT'),
                  'unverified initial reading')
            first.append(seq[0])
            times.extend(seq)
            if not seq[0]['accepted']:
                rejected.append([k,n,mode])
            if len(seq)==2:
                check(seq[0]['accepted'],'uncommitted observation')
                if mode=='uncut':
                    check(seq[1]['accepted'] is None,'fabricated permission')
                    controls.append(seq[1])
                else:
                    check((k,n) not in MISSING,'invented second observation')
                    post.append(seq[1])
        a,b = item['old_cut'],item['cut']
        if (k,n) in MISSING:
            check(a is None and b is None,'fabricated challenge')
        else:
            check(a and b and a['digest']==b['digest'],'cut packet mismatch')
            old.append(a)
            cut.append(b)
            times.extend([a,b])
    late = sum(not r['timely'] or not 0.<r['ms']<=LIMIT for r in times)
    accepted = sum(r['accepted'] for r in first)
    joint = sum(r['accepted'] and r['raw']=='BELOW_CERT' and r['accurate'] and
                r['interval'][0]<=3.<=r['interval'][1] and abs(r['mm']-3.)<=.8 for r in post)
    false = sum(r['raw'] not in ('UNCUT','UNKNOWN') for r in controls)
    filled = sum(r['raw']=='UNCUT' for r in cut)
    errors = sum(not r['valid'] for r in cut+old)
    return dict(errors=errors,references=len(first),accepted=accepted,rejected=rejected,posts=len(post),joint=joint,
                controls=len(controls),false_progress=false,missing=len(MISSING),challenges=len(cut),
                cut_as_intact=filled,baseline_cut_as_intact=sum(r['raw']=='UNCUT' for r in old),
                calls=len(times),late=late,max_ms=max(r['ms'] for r in times),
                passed=accepted==80 and len(post)==joint==37 and len(controls)==40 and not false
                       and len(cut)==37 and not filled and not late and not errors,
                authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed replay')
    raw = read(OUT/'predictions.json')
    check(list(raw)==[k+'/'+n for k,n in NAMES],'missing optical input')
    rows = {}
    with patch.object(previous,'compact',base.response):
        for k,n in NAMES:
            main,intact = images(k,n),images(*control(k,n))
            if k in prior.GROUPS:
                prior.verify(k,n,main)
            elif (k,n) in MISSING:
                proof = read(HOME/k/'audit/scores.json')[n]
                check(not proof['bite'] and not proof['second'] and not proof['binding']['accepted']
                      and 'second' not in main[1],'changed stop')
            else:
                base.development.prior.prior.baseline.physical(k,n,main[0])
            name = k+'/'+n
            r = raw[name]
            rows[name] = dict(observed=previous.grade(r['observed'],SETTING,main),
                              uncut=previous.grade(r['uncut'],SETTING,main,intact),
                              old_cut=challenge_grade(r['old_cut'],main),cut=challenge_grade(r['cut'],main))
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
