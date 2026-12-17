"""One post-response for the late wide view. Never use a label or a second shot to tune an exposure."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','learn','vision')]
import run_phase4_visual_chain_v4 as exp
from run_phase4_visual_chain_v4 import ROOT,HOME,DATA,read,sha,emit,check,SLOTS
import phase4_chain_visible_audit as audit
import phase4_wide_color_stride as base
import phase4_late_wide_worker as worker
from phase4_chain_replay import lock,paired

ID = 'phase4_late_wide_v1'
OUT = DATA/ID
BASE = HOME/exp.ID/'chain'
PIN = '043c9b5f9532b9b8587c80f96ef8c8e752903abe2bcdc80420fe5ff92bd5b245'
PHASE = worker.grid.PHASE
COLORS = worker.COLORS


def registration():
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'lock.json')==report['lock']
          and sha(BASE/'scores.json')==report['scores'] and sha(BASE.parent/'lock.json')==report['physical'],
          'changed preceding experiment')
    modules = (worker,worker.grid,worker.track,worker.track.optics,worker.grid.stride,base,audit.replay,exp)
    files = [Path(__file__),*(Path(m.__file__) for m in modules)]
    return dict(id=ID,parent=PIN,slots=SLOTS,phase=PHASE,colors=list(map(list,COLORS)),
          sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
          design='Known rejected or accepted late images, development only. Compare the original uniform '
                 'RGB response and a six by six by six fixed grid on all available fourth paired visits '
                 'and matching intact controls. Preserve the 200 mm depth cutoff, p11 tile, reference '
                 'and detector. Same parameters for all visits. Lock before joining the physical scores. '
                 'Require the original online estimates reproduced. A candidate must give BELOW_CERT '
                 'with upper <9 on all genuine seven-row images, within 0.8 mm of the measured prefix, '
                 'both WORK readings and narrow midpoint, no false advance or withdrawal on intact '
                 'controls. Rank by coverage, worst absolute error, distance from original and lexical '
                 'order. No qualification, decisions, motion or edits to previously issued readings.')


def sources():
    batch,_,_,_ = audit.replay.verify(exp,read(BASE/'summary.json')['lock'])
    files = read(exp.OUT/'lock.json')
    with patch.object(exp.sensor,'OUT',exp.OUT),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
        for j,name in enumerate(SLOTS):
            folder = exp.OUT/name
            d = read(folder/'run.json')
            if 'fourth' not in d:
                continue
            def take(n,key,role,i):
                row = read(exp.OUT/n/'run.json')[key]
                return exp.sensor.load(exp.OUT/n,role,i,'wide',row['frames'],files)[:2]
            ref = take(name,'pair','arrival',1)
            post = take(name,'fourth','park',3)
            intact = take(SLOTS[(j+1)%len(SLOTS)],'pair','arrival',1)
            check(np.array_equal(paired.bind.response.mapped(ref[0]),worker.grid.NATIVE(*ref,(.60,.30))[0])
                  and d['fourth']['stamp']>d['pair']['stamp'],'unbound intact reference')
            yield name,d,(ref,post,intact)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    sensor = base.trial.sensor
    rows = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for name,_,(ref,post,intact) in sources():
            pins = list(map(paired.host.optics.fingerprint,(ref,post,intact)))
            rows[name] = dict(pins=pins,measurements=[ask(base.window.FOCAL,[ref,x])[0] for x in (post,intact)])
            check(len(set(pins))==3 and pins==list(map(paired.host.optics.fingerprint,(ref,post,intact))),
                  'changed or duplicate image')
            print('read',name,flush=True)
    check(plan==registration(),'changed design')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    physical = read(BASE/'scores.json')
    expected = [name for name in SLOTS if 'fourth' in physical[name]['visits']]
    check(expected and list(rows)==expected and all(len(x['candidates'])==len(COLORS) for x in rows.values()),
          'missing development observations')
    eligible = []
    for i,setting in enumerate(COLORS):
        valid,covered,errors = True,0,[]
        for name,record in rows.items():
            row = physical[name]
            visit = row['visits']['fourth']
            event = row['damage']['events'][2]
            check(event['exact'] and event['passed'] and event['target']==7 and visit['prefix']==7,
                  'wrong actual prefix')
            status,estimate,interval,control = record['candidates'][i]
            if i==0:
                check([status,estimate,interval]==[visit['wide'],visit['measurements'][2],visit['interval']],
                      'original response not reproduced')
            if status!='BELOW_CERT' or control in ('BELOW_CERT','TARGET_CERT'):
                valid = False
                continue
            low,high = interval
            delta = [abs(estimate-mm) for mm in (*visit['measurements'][:2],7.,record['midpoint'])]
            valid &= 0.<=low<=estimate<=high<9. and max(delta)<=.8
            covered += int(low<=7.<=high)
            errors.append(abs(estimate-7.))
        if valid:
            eligible.append((-covered,max(errors),sum(abs(a-b) for a,b in zip(setting,COLORS[0],strict=True)),setting))
    chosen = min(eligible) if eligible else None
    return dict(observations=len(rows),cases=len(SLOTS),settings=len(COLORS),eligible=len(eligible),
                selected=list(chosen[-1]) if chosen else None,covered=-chosen[0] if chosen else 0,
                worst_mm=chosen[1] if chosen else None,passed=bool(chosen),new_cuts=0,
                authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'invalid predictions')
    records = read(OUT/'predictions.json')
    rows = {}
    for name,d,images in sources():
        raw = records[name]
        check(raw['pins']==list(map(paired.host.optics.fingerprint,images)),'wrong source pixels')
        post,negative = raw['measurements']
        check(post['before']==negative['before'] and post['before']['event']['status']=='UNCUT',
              'different reference')
        trials = []
        for setting,a,b in zip(COLORS,post['after'],negative['after'],strict=True):
            for trial,source in ((a,images[1]),(b,images[2])):
                data = trial[PHASE]
                event = data['event']
                check(list(trial)==[PHASE] and data['origins'][0]==data['origins'][1] and
                      all(v%4==1 for v in data['origins'][0]) and event['setting']==list(setting)
                      and event['digest']==paired.host.optics.fingerprint(worker.grid.response(*source,setting)),
                      'unverified sensor setting')
            event = a[PHASE]['event']
            trials.append([event['status'],event['mm'],event['interval'],b[PHASE]['event']['status']])
        rows[name] = dict(candidates=trials,midpoint=sum(d['fourth']['narrow']['result']['bounds_mm'])/2.)
    check(list(rows)==list(records),'different exposure list')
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
