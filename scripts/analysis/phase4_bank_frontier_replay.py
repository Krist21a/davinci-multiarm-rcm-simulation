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
import phase4_bank_frontier_worker as worker
import phase4_late_wide_replay as previous
import phase4_late_lattice_replay as lattice
from phase4_chain_replay import lock,paired

ID = 'phase4_bank_frontier_v1'
OUT = DATA/ID
BASE = HOME/exp.ID/'chain'
PIN = '043c9b5f9532b9b8587c80f96ef8c8e752903abe2bcdc80420fe5ff92bd5b245'
PHASE = worker.grid.PHASE
MODES = worker.bank.MODES
PARENTS = ('a4d7ae34d09891f4f245bce7deed4ac54ba2f10cab27c3a0fe598b14b5f68893','a3d80fe0a0bb179787b1827b598425ce5a1773f4fb6fb879cfd3c0f378129466')


def registration():
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'lock.json')==report['lock']
          and sha(BASE/'scores.json')==report['scores'] and sha(BASE.parent/'lock.json')==report['physical'],
          'changed preceding experiment')
    for m,pin in zip((previous,lattice),PARENTS,strict=True):
        p = HOME/m.ID
        status = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and status['selected'] is None and not status['passed']
              and status['scores']==sha(p/'scores.json') and status['lock']==sha(p/'lock.json')
              and read(p/'start.json')==m.registration(),'changed comparison')
    modules = (worker,worker.grid,worker.track,worker.track.optics,worker.grid.stride,base,audit.replay,exp,
               previous,lattice,worker.bank,worker.bank.curve,worker.bank.curve.first,worker.bank.mouth)
    files = [Path(__file__),ROOT/'scripts/learn/phase4_vertical_tie_worker.py',*(Path(m.__file__) for m in modules)]
    return dict(id=ID,parent=PIN,prior=list(PARENTS),slots=SLOTS,modes=list(MODES),
          sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
          design='Four known fourth visits and shifted intact pairs, never an extra shot. One network pass. '
                 'Preserve every prior wide category and raw measurement in the records. Compare direct '
                 'localization at the visible face, wall centre and rim on the original centre strip and '
                 'at the measured mouth centre. Re-evaluate the original detector geometry, no changes '
                 'to aperture, supported banks, projection, interval or gates. Refuse missing background, '
                 'missing depth and intact controls. The raw wide category must be BELOW_CERT before '
                 'consideration and remain so. Require interval upper below 9, 0.8 mm agreement with '
                 'both WORK readings, measured narrow midpoint and actual prefix for every image. Rank '
                 'by coverage then smallest worst error then listed order. No final-state claims or motion.')


sources = previous.sources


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
            failed = []
            for test in (np.zeros_like(post[1]),np.where(post[1]<.17,post[1],np.float32(0.))):
                try:
                    worker.bank.locate(post[0],test)
                except (worker.bank.Unreadable,np.linalg.LinAlgError):
                    failed.append(True)
                else:
                    failed.append(False)
            rows[name]['missing'] = failed
            check(len(set(pins))==3 and pins==list(map(paired.host.optics.fingerprint,(ref,post,intact))),
                  'changed or duplicate image')
            print('read',name,flush=True)
    check(plan==registration(),'changed design')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    physical = read(BASE/'scores.json')
    check(list(rows)==SLOTS and all(list(record['modes'])==list(MODES) for record in rows.values()),
          'missing bank comparison')
    ranks = {}
    for mode in MODES:
        covered,good,errors = 0,0,[]
        for name,record in rows.items():
            row = physical[name]
            visit = row['visits']['fourth']
            event = row['damage']['events'][2]
            check(event['exact'] and event['passed'] and event['target']==7 and visit['prefix']==7
                  and record['raw']==[visit['wide'],visit['measurements'][2],visit['interval']]
                  and record['raw'][0]=='BELOW_CERT' and record['rejected']==3,'wrong origin or controls')
            value = record['modes'][mode]
            if value is None or value['status']!='BELOW_CERT':
                continue
            mm = value['mm']
            lo,hi = value['interval']
            check(lo<=mm<=hi<9.,'invalid interval')
            delta = [abs(mm-t) for t in (*visit['measurements'][:2],7.,record['midpoint'])]
            good += int(max(delta)<=.80)
            covered += int(lo<=7.<=hi)
            errors.append(abs(mm-7.))
        ranks[mode] = dict(good=good,covered=covered,worst=max(errors,default=None))
    valid = [k for k,v in ranks.items() if v['good']==len(SLOTS)]
    winner = min(valid,key=lambda k:(-ranks[k]['covered'],ranks[k]['worst']),default=None)
    return dict(cases=len(rows),rejected=sum(x['rejected'] for x in rows.values()),ranks=ranks,selected=winner,
                passed=bool(winner),new_cuts=0,authority=False,qualification=False)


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
        a,b = [trial['after'][0][PHASE] for trial in (post,negative)]
        for trial,source in ((a,images[1]),(b,images[2])):
            check(trial['event']['digest']==paired.host.optics.fingerprint(
                  worker.grid.response(*source,worker.SETTING)),'different setting')
        event = a['event']
        check(a['front']==worker.bank.locate(*images[1]),'unverified sensor location')
        rows[name] = dict(raw=[event['status'],event['mm'],event['interval']],front=a['front'],lips=a['lips'],
                          modes=a['results'],midpoint=sum(d['fourth']['narrow']['result']['bounds_mm'])/2.,
                          rejected=sum(raw['missing'])+int(b['front'] is None and not b['results']))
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
