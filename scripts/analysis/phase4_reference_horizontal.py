"""Archived optical replay only. No new motion, qualification or authority."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_resident_reference as diag
import phase4_reference_rounding as rounding
import phase4_wide_confirm as base
from phase4_wide_confirm import (ROOT,trial,previous,host,read,sha,check,emit,window,HOME,native,
                                 SLOTS,REFERENCE,SETTING)

ID = 'phase4_reference_horizontal_v1'
OUT = trial.DATA/ID
WORKER = ROOT/'scripts/learn/phase4_reference_horizontal_worker.py'
ROUND = '14969b6aad5f2f514852d7a482d0c67bb9022d6fe679712af603ab16e966c2ce'
CONFIRM = '23eed07b73abe38e39c07553fb05bfdb6b9be9dcd480ff8f6d4b1863277c0f8c'
ALIGNED = 'phase4_aligned_review_v1'
ALIGN = 'c7f52e5053d2985bc454c0d35777a289b00f74eea0483199861f4d6741713368'
GROUPS = (*base.GROUPS,ALIGNED,*(m.ID for m in diag.STUDIES))
NAMES = [(k,n) for k in GROUPS for n in SLOTS]
REJECTED = (diag.live.ID,'probe_3_0')
MISSING = (base.MISSING,REJECTED)


def control(k,n):
    return GROUPS[(GROUPS.index(k)+1)%len(GROUPS)],n


def images(k,n):
    if k in base.GROUPS:
        return base.images(k,n)
    with (patch.object(trial.camera,'VIEWS',native.camera.VIEWS),
          patch.object(previous.prior,'MISSING',REJECTED)):
        return previous.prior.history(k,n)


def verify(k,n,main):
    proof = read(HOME/k/'audit/scores.json')[n]
    check(proof['binding']['matched'] and proof['binding']['accepted']==((k,n)!=REJECTED),
          'changed original reference')
    if (k,n) in MISSING:
        check(not proof['bite'] and not proof['second'] and 'second' not in main[1],'changed interruption')
    else:
        base.development.prior.prior.baseline.physical(k,n,main[0])


def registration():
    files = [Path(__file__),WORKER,Path(base.__file__),base.WORKER,Path(rounding.__file__),
             WORKER.with_name('phase4_wide_stride_worker.py')]
    sources = {}
    for m,pin in ((base,CONFIRM),(rounding,ROUND)):
        folder = HOME/m.ID
        proof = read(folder/'summary.json')
        spec = base.registration() if m is base else rounding.plan()
        check(sha(folder/'summary.json')==pin and sha(folder/'scores.json')==proof['scores']
              and sha(folder/'lock.json')==proof['lock']==sha(m.OUT/'lock.json')
              and read(folder/'start.json')==spec and all(sha(m.OUT/(k+'.json'))==v
              for k,v in read(folder/'lock.json').items()),'unsealed previous study')
        sources.update(spec['sources'])
        files.extend(folder/(f+'.json') for f in ('start','lock','scores','summary'))
    folder = HOME/ALIGNED
    report = read(folder/'audit/summary.json')
    check(sha(folder/'audit/summary.json')==ALIGN and sha(folder/'audit/scores.json')==report['scores']
          and sha(folder/'lock.json')==report['physical']==sha(trial.DATA/ALIGNED/'lock.json')
          and sha(folder/'registration.json')==read(folder/'lock.json')['registration.json'],'changed aligned study')
    files.extend(folder/(f+'.json') for f in ('registration','lock','audit/scores','audit/summary'))
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    return dict(id=ID,sources=sources,parents=[CONFIRM,ROUND,ALIGN],names=[list(x) for x in NAMES],
                missing=[list(x) for x in MISSING],controls=[list(control(*x)) for x in NAMES],
                design='Exactly one change to the wide confirmation reader. For intact READ references '
                       'snap the optical tile origin x to the nearest 3 modulo 4, lower on ties. Keep y, '
                       'raw rays, projection, network, depth gate, post reader and both vetoes. All eight '
                       'archived cohorts excluding the known seed conflict. Repeat each reference on '
                       'fresh state for a same-slot intact challenge from the next cohort. Preserve both '
                       'interrupted trajectories. No fabricated WORK, retry, phase search or commands.',
                criteria='All 64 original intact presentations accepted on first try. Both formerly '
                         'refused presentations must recover, all other joint decisions unchanged. '
                         'All 30 available first bites jointly accepted with BELOW_CERT, 3 mm within '
                         'the interval and error <=0.80 mm. No progress on 32 intact challenges. '
                         'All measured reader and processing times <=200 ms. No excursion inference.',
                authority=False,qualification=False,new_families=0)


def predict():
    spec = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    model,limits,_ = trial.grade.audit.reach.constants()
    models,selection = host.parameters()
    rows = {}
    with (patch.object(base,'WORKER',WORKER),base.channel()() as pipe,
          patch.multiple(previous,SETTINGS=[REFERENCE,SETTING],compact=base.response)):
        for k,n in NAMES:
            main = images(k,n)
            intact = images(*control(k,n))
            station = read(HOME/k/'registration.json')['station']
            rows[k+'/'+n] = {case:previous.series(pipe,models,selection,station,(model,limits),main,SETTING,other)
                            for case,other in (('observed',None),('uncut',intact))}
            print('read',k,n,flush=True)
    check(spec==registration(),'changed experiment')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{s:sha(OUT/(s+'.json')) for s in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def summary(rows):
    check(list(rows)==[k+'/'+n for k,n in NAMES],'wrong input list')
    refs,posts,controls,times = [],[],[],[]
    recovered = 0
    for key,pair in rows.items():
        check(list(pair)==['observed','uncut'],'unpaired trial')
        for case,seq in pair.items():
            check(len(seq) in (1,2),'invalid replay')
            first = seq[0]
            refs.append(first)
            check(not first['accepted'] or first['raw']=='UNCUT','non-intact reference')
            times.extend(seq)
            if key=='/'.join(REJECTED):
                recovered += first['accepted']
            if len(seq)==2:
                check(first['accepted'],'uncommitted reference')
                post = seq[1]
                if case=='uncut':
                    check(post['accepted'] is None,'fabricated joint response')
                    controls.append(post)
                else:
                    check(tuple(key.split('/')) not in MISSING,'invented exposure')
                    posts.append(post)
    late = sum(not r['timely'] or not 0.<r['ms']<=200. for r in times)
    accepted = sum(r['accepted'] for r in refs)
    good = sum(r['accepted'] and r['raw']=='BELOW_CERT' and r['accurate'] and
               r['interval'][0]<=3.<=r['interval'][1] and abs(r['mm']-3.)<=.80 for r in posts)
    false = sum(r['raw'] not in ('UNCUT','UNKNOWN') for r in controls)
    return dict(references=len(refs),accepted=accepted,recovered=recovered,posts=len(posts),joint=good,
                intact=len(controls),false_progress=false,controls=dict(Counter(r['raw'] for r in controls)),
                refused=[k for k,v in rows.items() if any(not s[0]['accepted'] for s in v.values())],
                missing=len(MISSING),late=late,max_ms=max(r['ms'] for r in times),
                passed=accepted==64 and recovered==2 and good==30 and len(controls)==32 and not false and not late,
                authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed experiment')
    raw = read(OUT/'predictions.json')
    check(list(raw)==[k+'/'+n for k,n in NAMES],'different slots')
    rows = {}
    with patch.object(previous,'compact',base.response):
        for k,n in NAMES:
            main,intact = images(k,n),images(*control(k,n))
            verify(k,n,main)
            ident = k+'/'+n
            check(list(raw[ident])==['observed','uncut'],'changed order')
            rows[ident] = dict(observed=previous.grade(raw[ident]['observed'],SETTING,main),
                               uncut=previous.grade(raw[ident]['uncut'],SETTING,main,intact))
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
