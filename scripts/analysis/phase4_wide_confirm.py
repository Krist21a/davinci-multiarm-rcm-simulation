"""Full first-bite replay and intact challenges with one locked candidate, no simulator commands."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_wide_color_stride as development
from phase4_wide_color_stride import ROOT,HOME,trial,read,sha,check,emit,window,host,SLOTS,TRAIN,previous
import run_phase4_dual_window as native

ID = 'phase4_wide_confirm_v1'
OUT = trial.DATA/ID
BASE = HOME/development.ID
PIN = 'b7d8318215343437f887ada5016325816bde61ce5bdb886399cbc2454f0cbcae'
LATEST = 'a30be0fa5749143924ab8c63e327a5076ae44c747dfca244ee1a22537e6787bc'
WORKER = ROOT/'scripts/learn/phase4_wide_confirm_worker.py'
REFERENCE = previous.REFERENCE
COLOR = (.41,.41,.37)
SETTING = (COLOR,.20)
GROUPS = (*previous.GROUPS,native.ID)
NAMES = [(k,n) for k in GROUPS for n in SLOTS]
MISSING = previous.prior.MISSING


def control(key,name):
    return GROUPS[(GROUPS.index(key)+1)%len(GROUPS)],name


def registration():
    plan = development.registration()
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report['selection']==list(COLOR) and report['eligible']==5
          and plan['phase']=='p11' and plan['far']==SETTING[1] and plan['reference']==list(REFERENCE)
          and read(BASE/'start.json')==plan and sha(BASE/'scores.json')==report['scores']
          and sha(BASE/'lock.json')==report['lock']==sha(development.OUT/'lock.json')
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),predictions=sha(development.OUT/'predictions.json')),
          'different selection')
    confirm = HOME/native.ID
    proof = read(confirm/'audit/summary.json')
    batch = read(confirm/'registration.json')
    check(sha(confirm/'audit/summary.json')==LATEST and proof['pipeline']['matched']==8
          and proof['verified_bites']==4 and proof['second_accepted']==0
          and sha(confirm/'audit/scores.json')==proof['scores'] and sha(confirm/'audit/lock.json')==proof['lock']
          and sha(confirm/'lock.json')==proof['physical']==sha(native.OUT/'lock.json')
          and sha(confirm/'registration.json')==read(confirm/'lock.json')['registration.json']
          and batch['binding']['views']=={k:list(v) for k,v in native.camera.VIEWS.items()},'different live set')
    files = [Path(__file__),Path(development.__file__),Path(native.__file__),WORKER,window.WORKER,
             *(BASE/(k+'.json') for k in ('start','lock','summary','scores')),
             *(confirm/(k+'.json') for k in ('registration','lock','audit/lock','audit/summary','audit/scores'))]
    sources = plan['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,parent=PIN,sources=sources,latest=LATEST,reference=list(REFERENCE),phase='p11',
                color=list(COLOR),far=SETTING[1],names=[list(p) for p in NAMES],missing=list(MISSING),
                controls=[list(control(*p)) for p in NAMES],
                design='Single preselected sensor setting and stride phase. Replay original conditional '
                       'reference, authentic full forward, partial head, projection, working view, '
                       'conservative proposal and joint veto, including all refusals. Compare first '
                       'four development pairs, eleven later full-frame pairs and four native-window '
                       'pairs separately. One pre-bite interruption stays missing. Also challenge '
                       'each original intact image using a fresh reference, next batch intact image '
                       'of the same band and no fabricated WORK or motion. No fallback, corrections, '
                       'extra closures, new families, qualification or simulation commands. Same '
                       'mechanical mounts, not independent qualification. Seal before scoring.',
                criteria='Require all 40 reference attempts exactly reproduced and accepted, all 19 '
                         'available measurements jointly accepted, BELOW_CERT within 0.80 mm with '
                         '3 mm in the interval, and no false progress on 20 intact exposures. '
                         'Every first shot timely under 200 ms including historical conversion and '
                         'narrow readiness for real pairs. Compare all four development outputs to '
                         'the locked grid. No claim about camera excursion or release to move.',
                authority=False,qualification=False,new_families=0)


def images(key,name):
    if key!=native.ID:
        return previous.images(key,name)
    with patch.object(trial.camera,'VIEWS',native.camera.VIEWS):
        return previous.prior.history(key,name)


def response(rgb,z,setting):
    check(setting in (REFERENCE,SETTING),'different candidate')
    return development.worker.response(rgb,z,COLOR if setting==SETTING else REFERENCE)


def channel():
    with patch.object(window,'WORKER',WORKER):
        return window.channel(previous.ORIGINAL)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    model,limits,_ = trial.grade.audit.reach.constants()
    models,selection = host.parameters()
    rows = {}
    with channel()() as pipe,patch.multiple(previous,SETTINGS=[REFERENCE,SETTING],compact=response):
        for k,n in NAMES:
            main = images(k,n)
            intact = images(*control(k,n))
            station = read(HOME/k/'registration.json')['station']
            rows[k+'/'+n] = {case:previous.series(pipe,models,selection,station,(model,limits),main,SETTING,negative)
                            for case,negative in (('observed',None),('uncut',intact))}
            print('read',k,n,flush=True)
    check(plan==registration(),'changed experiment')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{s:sha(OUT/(s+'.json')) for s in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def values(records):
    refs,observed,intact,all_rows = [],[],[],[]
    for key,pair in records.items():
        check(list(pair)==['observed','uncut'],'missing challenge')
        for role,sequence in pair.items():
            check(len(sequence) in (1,2),'incorrect observation count')
            all_rows.extend(sequence)
            ref = sequence[0]
            check(not ref['accepted'] or ref['raw']=='UNCUT','invalid reference')
            refs.append(ref)
            if len(sequence)>1:
                check(ref['accepted'] and (role=='uncut' or key!='/'.join(MISSING)),'impossible second shot')
                post = sequence[1]
                if role=='uncut':
                    check(post['accepted'] is None,'intact challenge has no WORK')
                    intact.append(post)
                else:
                    check((not post['accepted'] or post['raw']=='BELOW_CERT') and
                          post['accurate']==(post['raw']=='BELOW_CERT' and post['interval'][0]<=3.<=post['interval'][1]
                          and abs(post['mm']-3.)<=.80),'inconsistent progress')
                    observed.append(post)
    matched = sum(r['accepted'] and r['matched'] for r in refs)
    late = sum(not r['timely'] or not 0.<r['ms']<=200. for r in all_rows)
    false = sum(r['raw'] not in ('UNCUT','UNKNOWN') for r in intact)
    joint = sum(r['accepted'] and r['accurate'] for r in observed)
    expected = len(records)-int('/'.join(MISSING) in records)
    return dict(references=matched,available=expected,posts=len(observed),intact=len(intact),false_progress=false,
                raw=dict(Counter(r['raw'] for r in observed)),challenge=dict(Counter(r['raw'] for r in intact)),
                accepted=sum(r['accepted'] for r in observed),accurate=sum(r['accurate'] for r in observed),
                joint=joint,late=late,max_ms=max(r['ms'] for r in all_rows),
                passed=not late and not false and len(intact)==len(records) and matched==2*len(records)
                       and joint==len(observed)==expected)


def summary(rows):
    check(list(rows)==[k+'/'+n for k,n in NAMES],'wrong set of inputs')
    development_rows = read(BASE/'scores.json')
    index = development.COLORS.index(COLOR)
    reproduced = 0
    for n in SLOTS:
        seq = rows[TRAIN+'/'+n]['observed']
        if len(seq)==2:
            r = seq[1]
            reproduced += [r['reason'] or r['raw'],r['mm'],r['interval']]==development_rows[n][index]
    groups = {g:values({k:v for k,v in rows.items() if k.startswith(g+'/')}) for g in GROUPS}
    total = values(rows)
    return dict(total=total,groups=groups,reproduced=reproduced,missing=1,passed=total['passed'] and reproduced==4,
                authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed confirmations')
    raw = read(OUT/'predictions.json')
    check(list(raw)==[k+'/'+n for k,n in NAMES],'different slots')
    rows = {}
    with patch.object(previous,'compact',response):
        for k,n in NAMES:
            proof = read(HOME/k/'audit/scores.json')[n]
            check(proof['binding']['matched'] and proof['binding']['accepted'],'unverified reference')
            main,intact = images(k,n),images(*control(k,n))
            if (k,n)==MISSING:
                check(not proof['bite'] and not proof['second'] and 'second' not in main[1],'changed interruption')
            else:
                development.prior.prior.baseline.physical(k,n,main[0])
            ident = k+'/'+n
            check(list(raw[ident])==['observed','uncut'],'changed order')
            rows[ident] = dict(observed=previous.grade(raw[ident]['observed'],SETTING,main),
                               uncut=previous.grade(raw[ident]['uncut'],SETTING,main,intact))
    report = summary(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
