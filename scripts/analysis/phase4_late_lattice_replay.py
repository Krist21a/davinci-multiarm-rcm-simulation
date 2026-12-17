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
import phase4_late_lattice_worker as worker
import phase4_late_wide_replay as original
from phase4_chain_replay import lock,paired

ID = 'phase4_late_lattice_v1'
OUT = DATA/ID
BASE = HOME/exp.ID/'chain'
PIN = '043c9b5f9532b9b8587c80f96ef8c8e752903abe2bcdc80420fe5ff92bd5b245'
PARENT = HOME/original.ID
SOURCE = 'a4d7ae34d09891f4f245bce7deed4ac54ba2f10cab27c3a0fe598b14b5f68893'
COLORS = tuple((*pair,mode) for pair in worker.SETTINGS for mode in worker.MODES)


def registration():
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'lock.json')==report['lock']
          and sha(BASE/'scores.json')==report['scores'] and sha(BASE.parent/'lock.json')==report['physical'],
          'changed preceding experiment')
    summary = read(PARENT/'summary.json')
    check(sha(PARENT/'summary.json')==SOURCE and not summary['passed'] and summary['eligible']==0
          and sha(PARENT/'lock.json')==summary['lock'] and sha(PARENT/'scores.json')==summary['scores']
          and read(PARENT/'start.json')==original.registration(),'different prior grid')
    modules = (original,worker,worker.track,worker.track.optics,worker.stride,base,audit.replay,exp)
    files = [Path(__file__),*(Path(m.__file__) for m in modules)]
    return dict(id=ID,parent=PIN,slots=SLOTS,previous=SOURCE,settings=list(map(list,COLORS)),
          sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
          design='Known rejected or accepted late images, development only. Compare the existing stride '
                 'alignment on all sixteen phases, ten neutral gains and 195 or 205 mm ranges on all fourth paired visits '
                 'and matching intact controls. Preserve the native reference '
                 'and detector. Same parameters for all visits. Lock before joining the physical scores. '
                 'Require each real and intact packet to match its predeclared transform. A candidate must give BELOW_CERT '
                 'with upper <9 on all genuine seven-row images, within 0.8 mm of the measured prefix, '
                 'both WORK readings and narrow midpoint, no false advance or withdrawal on intact '
                 'controls. Rank by coverage, worst absolute error, gain distance from 0.43 and lexical '
                 'order. No qualification, decisions, motion or edits to previously issued readings.')


sources = original.sources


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
            if status!='BELOW_CERT' or control in ('BELOW_CERT','TARGET_CERT'):
                valid = False
                continue
            low,high = interval
            delta = [abs(estimate-mm) for mm in (*visit['measurements'][:2],7.,record['midpoint'])]
            valid &= 0.<=low<=estimate<=high<9. and max(delta)<=.8
            covered += int(low<=7.<=high)
            errors.append(abs(estimate-7.))
        if valid:
            eligible.append((-covered,max(errors),abs(setting[0]-.43),setting))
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
        for setting,a,b in zip(worker.SETTINGS,post['after'],negative['after'],strict=True):
            check(list(a)==list(b)==list(worker.MODES),'missing lattice phases')
            for trial,source in ((a,images[1]),(b,images[2])):
                expected = paired.host.optics.fingerprint(worker.track.optics.response(*source,setting))
                for mode,data in trial.items():
                    event = data['event']
                    check(data['origins'][0]==data['origins'][1] and all(v%4==int(q) for v,q in zip(
                          data['origins'][0],mode[1:],strict=True)) and event['setting']==list(setting)
                          and event['digest']==expected,'unverified phase or response')
            for mode in worker.MODES:
                event = a[mode]['event']
                trials.append([event['status'],event['mm'],event['interval'],b[mode]['event']['status']])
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
