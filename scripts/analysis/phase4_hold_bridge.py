"""Development screen on all four terminal missing-HOLD images. Never resume old motion."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_second_bite as exp
import phase4_second_bite_audit as audit
import phase4_hold_adjacent as bridge
from run_phase4_second_bite import HOME,DATA,ROOT,read,sha,check,emit,SLOTS
from phase4_second_bite_audit import old,live,control
from phase4_second_replay import lock

ID = 'phase4_hold_bridge_v1'
OUT = DATA/ID
BASE = HOME/exp.ID
PIN = 'aefe6678667bb763121e70318911f2b7c391a61588a327d0e1d9a8d6ed158900'


def registration():
    folder = BASE/'continuation'
    report = read(folder/'summary.json')
    check(sha(folder/'summary.json')==PIN and sha(folder/'lock.json')==report['lock']
          and sha(BASE/'lock.json')==report['physical'] and report['scorer']==sha(Path(audit.__file__))
          and report==dict(audit.summarize(read(folder/'scores.json')),lock=report['lock'],
            physical=report['physical'],scores=sha(folder/'scores.json'),scorer=report['scorer']),
          'unverified two-stroke evidence')
    files = [Path(__file__),Path(bridge.__file__),Path(audit.__file__),Path(control.__file__),
             Path(live.__file__),live.hold.WORKER,ROOT/'scripts/learn/s2u3a_outboard_reader_v2.py']
    return dict(id=ID,baseline=PIN,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                references=bridge.REFERENCES,slots=SLOTS,
                design='Post hoc development only. Inspect all terminal missing support decisions. '
                       'Keep the original arrival span. Match the current image to a prior closed near '
                       'image at next_near, or the immediately preceding opening at second_arrival. '
                       'Keep HD flow, depth, min three rows, dispersion and width gates. Require both '
                       'the local comparison and the original anchored width to be in band. Never '
                       'replace an observed alarm. Check fresh optical tip or prefix, reject missing '
                       'current depth and grade anchored agreement independently. No motion or retries.')


def predict():
    plan = registration()
    files = read(BASE/'lock.json')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    predictions = {}
    with patch.dict(old.host.packet.VIEWS,work=old.window.VIEW),live.instruments() as (ask,eye):
        for n in SLOTS:
            folder = exp.OUT/n
            check(sha(folder/'run.json')==files[n+'/run.json'],'changed optical history')
            log = read(folder/'run.json')
            tag = list(log['hold'])[-1]
            prev = bridge.REFERENCES[tag]
            def frame(key):
                x = old.frame(folder,key,files[n+'/'+key+'.npz'])
                for a in x:
                    a.flags.writeable = False
                return x
            grid = live.source.axes(live.CHOICE)
            anchor,earlier = [live.source.select(frame(k)[:2],grid) for k in ('arrival',prev)]
            current = frame(tag)
            _,_,event = bridge.read(ask,anchor,earlier,current,True)
            check('adjacent' in event and event['initial_reply']==log['hold'][tag]['reply']
                  and event['ids']==log['hold'][tag]['ids'],'different primary response')
            blank = current[0],np.zeros_like(current[1]),np.zeros_like(current[2])
            _,_,negative = bridge.read(ask,anchor,earlier,blank,True)
            eye.reset()
            call = live.eyes.capture(eye,current)
            predictions[n] = dict(tag=tag,prior=prev,event=event,call=call,
                                   absent=negative['timing']['functional'])
    check(registration()==plan,'changed input')
    emit(OUT/'predictions.json',predictions)
    emit(OUT/'lock.json',lock(OUT))
    print(sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==SLOTS,'incomplete histories')
    for n,row in rows.items():
        check(not row['absent'] and row['prior']==bridge.REFERENCES[row['tag']]
              and row['verified']==bool(row['accepted'] and row['image'] and
              row['physical'] and row['physical']['agrees']),'unverified substitution')
    return dict(slots=4,accepted=sum(v['accepted'] for v in rows.values()),
                verified=sum(v['verified'] for v in rows.values()),
                false_acceptance=sum(v['accepted'] and not v['verified'] for v in rows.values()),
                missing_depth=sum(not v['absent'] for v in rows.values()),
                timing=audit.clocks(v['ms'] for v in rows.values()),authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==registration(),'different bridge proposals')
    files = read(BASE/'lock.json')
    station = read(BASE/'registration.json')['station']
    model = exp.first.reach.constants()[0]
    rows = {}
    for n,p in read(OUT/'predictions.json').items():
        folder = exp.OUT/n
        tag,entry = p['tag'],p['event']
        for f in ('run.json','support.npz'):
            check(sha(folder/f)==files[n+'/'+f],'changed original packet')
        log = read(folder/'run.json')
        with np.load(folder/'support.npz',allow_pickle=False) as f:
            nodes = f['nodes']
        row = log[tag]
        call = p['call']
        check(call['result']['digest']==row['digest'] and len(nodes)==row['steps'],'unbound frame')
        measured = entry['reply']['current']['measurement']
        physical = live.source.review.grade(measured,nodes[143],nodes[-1])
        try:
            if tag=='second_arrival':
                optical = control.inspect_image(row,call,log['follow']['proof'],1,station,model)
            else:
                R,t = exp.sensor.validate_camera(station)
                obs = live.path.reading(call,row,R,t,model)
                optical = dict(prefix=call['result']['landmark']['prefix'],encoder_mm=obs['encoder_mm'])
        except ValueError:
            optical = None
        accepted = entry['timing']['functional']
        rows[n] = dict(tag=tag,prior=p['prior'],accepted=accepted,image=optical,physical=physical,
                       absent=p['absent'],measurement=measured,ms=entry['timing']['ms'],
                       verified=bool(accepted and optical and physical and physical['agrees']))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected locked predictions')
        score(sys.argv[2])
