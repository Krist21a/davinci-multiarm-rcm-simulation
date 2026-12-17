"""Re-evaluate the entire masked and real HOLD history with a separate current-image localizer."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_hold_association as previous
from phase4_hold_association import (HOME,DATA,ROOT,sha,read,check,emit,NAMES,STEPS,NEAR,source,io,transmit,
                                     sensor,SHAPE,CHOICE,FILTERS)

ID = 'phase4_hold_local_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_hold_local_worker.py'
BASE = HOME/previous.ID
PIN = 'd2aeecec915c36a1827ce0a68fc51b0b65743b3107086161e52cd65e1def811c'
ORIGIN = source.OUT


def registration():
    control = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==previous.registration()
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                              predictions=sha(previous.OUT/'predictions.json'))
          and control==dict(previous.summarize(read(BASE/'scores.json')),lock=sha(BASE/'lock.json'),
                            scores=sha(BASE/'scores.json')) and control['near']['counts']['agreement']==0
          and control['near']['finite']==828 and source.registration()==read(ORIGIN/'start.json'),
          'changed baseline')
    files = [Path(__file__),Path(previous.__file__),WORKER]
    for key in ('start','lock','scores','summary'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(previous.OUT/p.name),'different evidence')
        files.append(p)
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Development only. Same 36 known histories and original 452 calls including all '
                       'controls. On the current image compute a separate heat map using no reference '
                       'token. Require both original and current-only visibility, original optical flow '
                       'and paired mask, 1.5 px cycle, 4 px agreement, original lift and width rules. '
                       'Reproduce every reference and pair of input digests. No frame selection. '
                       'Require every available measurement in band and physically consistent, each '
                       'control with missing depth refused and every call <=200 ms including the '
                       'additional forward pass. Keep both early interruptions in the original 36 '
                       'trajectory denominator. No motion, new families, qualification or online claim.')


def smoke(path):
    rgb = np.zeros((*SHAPE,3),np.uint8)
    z = np.zeros(SHAPE,np.float32)
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=transmit),io.channel(sensor.ADAPTER.v.optical.PY,path) as ask:
        for second in (rgb,rgb+1):
            reply = ask(CHOICE,[(rgb,z),(second,z)])
            check(reply['alignment']==CHOICE and reply['measurement']['action']=='missing'
                  and (reply['current'] is None if second is rgb else
                       reply['current']['measurement']['action']=='missing'),'zero depth accepted')


def predict(exp):
    registration = exp.registration
    plan = registration()
    base = source.registration
    def verified():
        with patch.multiple(source,registration=base,WORKER=source.alignment.WORKER,OUT=ORIGIN):
            check(registration()==plan,'changed method')
        return plan
    with patch.multiple(source,registration=verified,WORKER=exp.WORKER,OUT=exp.OUT):
        source.predict()


def evidence(name,events,original):
    check(list(events)==list(original),'changed frame set')
    for key,event in events.items():
        reply,old = event['reply'],original[key]
        check(event['ids']==old['ids'] and all(reply[k]==old['reply'][k] for k in ('facts','measurement')),
              'changed reference or source')
    row = source.one(name,events)
    for key,sample in row.items():
        if key not in ('arrival','absent'):
            sample['counts'] = events[key]['reply']['filter']
    return row


def summarize(rows):
    result = source.summarize(rows)
    surviving = {k:0 for k in FILTERS}
    for row in rows.values():
        for tag,sample in row.items():
            if tag in ('arrival','absent'):
                continue
            counts = sample['counts']
            check(list(counts)==list(FILTERS) and counts['depth']==sample['depth'],'wrong checks')
            prev = [4]*4
            for role,levels in counts.items():
                check(len(levels)==4 and all(type(x) is int and 0<=x<=y for x,y in zip(levels,prev)),
                      'invalid filter count')
                prev = levels
                if tag in NEAR:
                    surviving[role] += levels[2]
    near = sum(result['stages'][k]['verified'] for k in NEAR)
    return dict(result,near_verified=near,near_samples=sum(result['stages'][k]['n'] for k in NEAR),
                column14=surviving,available=all(s['verified']==s['n'] for s in result['stages'].values()),
                complete_possible=len(rows)-len(source.SHORT))


def score(exp,pin):
    folder = exp.OUT
    check(sha(folder/'lock.json')==pin and read(folder/'lock.json')==
          {k:sha(folder/(k+'.json')) for k in ('start','predictions')}
          and read(folder/'start.json')==exp.registration(),'changed predictions')
    predictions = read(folder/'predictions.json')
    original = read(ORIGIN/'predictions.json')
    check(list(predictions)==list(original)==NAMES,'incomplete trials')
    rows = {name:evidence(name,predictions[name],original[name]) for name in NAMES}
    report = exp.summarize(rows)
    emit(folder/'scores.json',rows)
    emit(folder/'summary.json',dict(report,lock=pin,scores=sha(folder/'scores.json')))
    print(report['endpoint'],report['first_stop'],report['near_verified'],report['column14'],flush=True)
    print('seal',sha(folder/'summary.json'),flush=True)


def run(exp,args):
    if args==['--check']:
        exp.registration()
        smoke(exp.WORKER)
        print('verified',exp.ID,flush=True)
    elif args==['--predict']:
        predict(exp)
    else:
        check(len(args)==2 and args[0]=='--score','expected --check, --predict or --score PIN')
        score(exp,args[1])


if __name__=='__main__':
    run(sys.modules[__name__],sys.argv[1:])
