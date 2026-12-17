"""Remeasure the original closed sequence. No simulated action or imputed next frame."""
from copy import copy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_progress_review as exp
import phase4_progress_audit as prior
import phase4_stationary_entry as entry
from phase4_second_replay import lock
from run_phase4_progress_review import HOME,DATA,ROOT,read,emit,sha,check,SLOTS

ID = 'phase4_stationary_entry_v1'
OUT = DATA/ID
SOURCE = HOME/exp.ID/'progress'
PIN = '76206274ae2e8d3f5f9bc72ab653c648d0d2431d300b5358a0324367eaaa2f82'


def registration():
    report = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and sha(SOURCE/'lock.json')==report['lock']
          and sha(SOURCE/'scores.json')==report['scores'] and sha(SOURCE.parent/'lock.json')==report['physical']
          and report['scorer']==sha(Path(prior.__file__)),'unverified source')
    files = [Path(m.__file__) for m in (entry,entry.original,entry.original.stage,entry.near,entry.near.stage,
                                       entry.bind,entry.paired.gate,prior,prior.replay)]
    return dict(id=ID,prior=PIN,slots=SLOTS,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in [*files,Path(__file__)]},
                design='Use all recorded pre-cut closed images. Keep first-read optics, camera transport, '
                       'encoders and all original geometric guards. Consume each measurement only at its '
                       'unchanged instant. Record complete elapsed time and 200 ms comparison separately. '
                       'Reproduce all issued poses, and opening tickets wherever a full sequence exists. '
                       'Require refusals on time shift, moved tool, open jaws, missing timer and reused '
                       'measurement. Never impute subsequent images or execute any simulated command.')


def attempt(seq,request):
    try:
        seq.consume(*request)
    except ValueError:
        return True
    return False


def predict():
    plan = registration()
    batch,initial,_,_ = prior.replay.verify(exp,read(SOURCE/'summary.json')['lock'])
    model,limits,_ = exp.first.reach.constants()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    for name in SLOTS:
        d = read(exp.OUT/name/'run.json')
        observations = d['observations']
        cases = rows[name] = dict(frames={},ticket=False)
        stream = entry.Sequence(model,limits,batch['station'])
        for tag,row in observations.items():
            fresh = initial[name]['work'][tag]
            check(fresh['result']==row['call']['result'] and row['digest']==fresh['result']['digest']
                  and row['shutter']['stamp']==row['stamp'] and row['shutter']['serial']==stream.index+1
                  and row['shutter']['sensor']==observations['reference']['shutter']['sensor']
                  and row['jaws']==[0.,0.] and row['steps']==entry.STEPS[stream.index],
                  'missing or changed closed picture')
            metrics = entry.timing(row)
            q,stamp = np.asarray(row['q']),row['stamp']
            answer = stream.observe(tag,stamp,q,row['digest'],fresh)
            check(answer==row['decision'] and metrics['functional'],'different measurement')
            invalid = [(stamp+.05,q,True,row['ms']),(stamp,q+.001,True,row['ms']),
                       (stamp,q,False,row['ms']),(stamp,q,True,None)]
            denied = 0
            for request in invalid:
                # Only the final pending state is needed for the negative controls.
                denied += int(attempt(copy(stream),request))
            request = stamp,q,True,row['ms']
            command = stream.consume(*request)
            check((command is not None)==('goal_q' in answer)
                  and (command is None or command.tolist()==answer['goal_q']),'different closed pose')
            denied += int(attempt(copy(stream),request))
            cases['frames'][tag] = dict(clock=metrics,reader_ms=row['call']['ms'],accepted=row['consumed'],
                refusal=row.get('refusal'),pose=command is not None,negatives=denied)
        if list(observations)==list(entry.PREFIX):
            ticket = entry.proposal(d['pair'],observations,stamp,q)
            check(ticket==d['opening']['ticket'],'different opening ticket')
            cases['ticket'] = True
    check(registration()==plan,'changed input')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print(sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==SLOTS,'incomplete cohort')
    source = read(SOURCE/'scores.json')
    events = []
    for name,r in rows.items():
        previous = source[name]['observations']
        check(list(r['frames'])==list(previous) and r['ticket']==bool(source[name]['opening']),
              'changed sequence')
        for k,event in r['frames'].items():
            ref = previous[k]
            check(ref['replay'] and ref['accepted']==event['accepted'] and event['negatives']==5
                  and event['reader_ms']==ref['reader_ms'] and ref['reason']==event['refusal']
                  and event['clock']==entry.paired.clock.assess(True,ref['ms'])
                  and event['pose']==(k in entry.original.stage.MOVES)
                  and (event['accepted'] or (not event['clock']['strict'] and
                  event['refusal']=='late or missing observation' and k==list(previous)[-1])),
                  'unverified timing interpretation')
            events.append(event)
    return dict(slots=len(rows),exposures=len(events),functional=sum(v['clock']['functional'] for v in events),
                original=sum(v['accepted'] for v in events),timely_200_ms=sum(v['clock']['strict'] for v in events),
                negatives=sum(v['negatives'] for v in events),tickets=sum(v['ticket'] for v in rows.values()),
                new_commands=0,new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'unverified proposals')
    rows = read(OUT/'predictions.json')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
