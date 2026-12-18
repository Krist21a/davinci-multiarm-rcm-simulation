"""Measure whether changing reference sampling changed intact decisions on V14 itself."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_entry_interpolation as optical
import run_phase4_visual_resume_v14 as trial
from phase4_entry_interpolation import HOME,DATA,ROOT,sha,read,check,emit,lock,VISITS,SLOTS

ID = 'phase4_reference_effect_v1'
OUT = DATA/ID
PIN = 'a9a09d0f25a7e2c52f54b3ec6f4d6db7814b503d9d9057f1dbd49c7ecc17666b'
SOURCE = HOME/trial.ID


def plan():
    summary = read(SOURCE/'resume/summary.json')
    previous = HOME/optical.ID/'summary.json'
    check(sha(SOURCE/'resume/summary.json')==PIN and summary['scores']==sha(SOURCE/'resume/scores.json')
          and summary['physical']==sha(SOURCE/'lock.json') and summary['slots']==4
          and trial.PIN==sha(trial.SPEC) and sha(previous)==read(trial.SPEC)['reference_sampling']
          and read(previous)['chosen']=='axis','unbound V14 comparison')
    files = [Path(__file__),Path(optical.__file__),Path(optical.prior.__file__),optical.WORKER,
             optical.prior.WORKER,previous,SOURCE/'resume/summary.json',SOURCE/'lock.json',
             SOURCE/'resume/scores.json',trial.SPEC]
    return dict(id=ID,slots=SLOTS,source=PIN,stages=list(VISITS),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Post-hoc paired replay after V14. Apply the archived initial-ray comparison to all '
               'available wide exposures as if intact, including known cuts. Only report original '
               'nearest and deployed axis, no selection. Confirm new counts and original frame '
               'identity against live evidence on the four intact calls. No inference of subsequent '
               'motion under a different decision. No new cuts or qualification.')


def predict():
    with patch.multiple(optical,TRIAL_NAMES=[trial.ID],OUT=OUT,plan=plan):
        optical.predict()


def summarize(rows):
    check(list(rows)==[trial.ID+'/'+s for s in SLOTS],'incomplete attempts')
    prior = read(SOURCE/'resume/scores.json')
    seen = set()
    for key,visits in rows.items():
        original = prior[key.split('/')[1]]
        check(list(visits)==list(original['visits'])==list(VISITS[:len(visits)])
              and 'pair' in visits,'incomplete record')
        for i,(name,v) in enumerate(visits.items()):
            check(v['digest'] not in seen and len(v['digest'])==64,'duplicate exposure')
            seen.add(v['digest'])
            for m in ('nearest','axis'):
                test = v['tests'][m]
                check(0<=test['changed']<=v['rays'] and
                      test['intact']==bool(v['rays'] and not test['bad']),'bad ray decision')
            if i:
                check(v['prefix']==original['damage']['events'][i-1]['edges']['prefix_rows']>0,
                      'invalid challenge')
                continue
            p = original['visits']['pair']
            check(v['digest']==p['reference_hash'] and v['prefix']==0
                  and v['tests']['axis']['intact']==(p['wide']=='UNCUT')
                  and v['rays']==p['sampling']['rays']
                  and v['tests']['axis']['changed']==p['sampling']['changed'],'unmatched live reference')
    first = [v['pair']['tests'] for v in rows.values()]
    posts = [a['tests'] for row in rows.values() for k,a in row.items() if k!='pair']
    methods = {m:dict(accepted=sum(v[m]['intact'] for v in first),
                       false_intact=sum(v[m]['intact'] for v in posts)) for m in ('nearest','axis')}
    return dict(initial=len(first),post=len(posts),methods=methods,
                gained=sum(v['axis']['intact'] and not v['nearest']['intact'] for v in first),
                lost=sum(not v['axis']['intact'] and v['nearest']['intact'] for v in first),
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed predictions')
    rows = {k:optical.grade(k,v,{}) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
