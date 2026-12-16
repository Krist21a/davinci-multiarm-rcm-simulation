"""Replay all closed decisions and stop at each original last frame. No actuator."""
from copy import deepcopy
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_span_plane_replay as study
from phase4_span_plane_replay import ROOT,HOME,DATA,read,sha,check,emit,live,audit,sensor,SLOTS
import phase4_span_control as observer

ID = 'phase4_span_sequence_v1'
OUT = DATA/ID
PRIOR = HOME/study.ID
PIN = '28cfe82199b6ed74d60353043227fcb2522bb7c25172aa0979f3adde0e36ce26'
STAGE = audit.stage.control
BAD = ('duplicate','late','missing','motion_left','motion_right')


def registration():
    parent = study.registration()
    previous = read(PRIOR/'summary.json')
    check(parent==read(PRIOR/'start.json') and previous['passed'] and sha(PRIOR/'summary.json')==PIN
          and previous['lock']==sha(PRIOR/'lock.json')==sha(study.OUT/'lock.json')
          and previous['scores']==sha(PRIOR/'scores.json')
          and read(PRIOR/'lock.json')==dict(start=sha(PRIOR/'start.json'),
                                           predictions=sha(study.OUT/'predictions.json')),
          'different locked optical study')
    paths = [Path(__file__),Path(observer.__file__),Path(STAGE.__file__),Path(audit.reach.__file__),
             *(PRIOR/(k+'.json') for k in ('start','lock','summary','scores'))]
    for name in study.PINS:
        file = HOME/name/'registration.json'
        check(sha(file)==read(HOME/name/'lock.json')['registration.json'],'changed station')
        paths.append(file)
    sources = parent['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(id=ID,sources=sources,previous=PIN,slots=SLOTS,batches=list(study.PINS),controls=list(BAD),
                design='Replay each original closed sequence through the existing first-reserve controller '
                       'using fresh isolated processing of the sealed raw WORK images. Change only the '
                       '12 measured border depths. Never simulate a missing frame. Stop on any refusal '
                       'or the end of the archive. A frame originally refused may be evaluated once but '
                       'its decision cannot be consumed. No open, bite, motion or success authority.',
                gates='Require 223 freshly processed frames with unchanged image binding and exact agreement '
                      'with the sealed alternative coordinates. Require all 222 originally consumed '
                      'decisions unchanged except reported drift, all their move or hold results identical, '
                      'and all 27 previously aligned sequences still aligned. The last refused adjusted '
                      'image must yield a held-position observation without any issued command. '
                      'Observe and solve within 200 ms, with original stored 200 ms consumption clock '
                      'also checked. No inference about live exposure latency. For each of the 28 sequences '
                      'independently inject a duplicate, late, unbound, left and right displacement on '
                      'the second packet. All must stop before a command and reject re-entry.',
                authority=False,qualification=False,new_families=0)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    groups = {}
    with (patch.dict(audit.host.packet.VIEWS,work=sensor.window.VIEW),
          observer.channel(audit.archive.constants()) as reader):
        for name in study.PINS:
            group = groups[name] = {}
            for slot in SLOTS:
                folder,lock,log = study.manifest(name,slot)
                seq = group[slot] = {}
                reader.reset()
                for tag in log['captures']:
                    pin = lock[slot+'/'+tag+'.npz']
                    check(pin==log['captures'][tag]['sha256'],'mismatched frame ledger')
                    inputs = audit.frame(folder,tag,pin)
                    call = seq[tag] = reader.read(inputs)
                    if call['late'] or not call['result']['bound']:
                        break
            print('sealed frames',name,flush=True)
    check(plan==registration(),'changed reader')
    emit(OUT/'predictions.json',groups)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def observe(sequence,tag,row,call):
    start = perf_counter_ns()
    decision = sequence.observe(tag,row['stamp'],row['q'],row['digest'],call)
    total = call['ms']+(perf_counter_ns()-start)*1.e-6
    check(not call['late'] and 0.<=call['ms']<=total<=200.,'late observation or solution')
    return decision,total


def adverse(factory,records,calls,kind):
    seq = factory()
    first,second = records['reference'],records['stage']
    seq.observe('reference',first['stamp'],first['q'],first['digest'],calls['reference'])
    check(seq.consume(first['stamp'],first['q'],True,first['ms']) is None,'unexpected motion')
    call = deepcopy(calls['stage'])
    item = call['result']
    token = second['digest']
    if kind=='duplicate':
        item['digest'] = token = first['digest']
    elif kind=='late':
        call['ms'] = 200.01
    elif kind=='missing':
        item['bound'] = False
    else:
        i = ('motion_left','motion_right').index(kind)
        for point in item['borders'][i]:
            point[2] += .00065
    def refused(request,digest):
        try:
            seq.observe('stage',second['stamp'],second['q'],digest,request)
        except ValueError:
            return seq.stopped and seq.pending is None
        return False
    return refused(call,token) and refused(calls['stage'],second['digest'])


def same_geometry(before,after):
    return ('drift' in before and 'drift' in after
            and {k:v for k,v in before.items() if k!='drift'}=={k:v for k,v in after.items() if k!='drift'})


def evaluate(factory,calls,prior,records):
    check(list(records)==list(prior)==study.TAGS[:len(records)]
          and list(calls)==list(records)[:len(calls)],'unexpected sequence')
    seq = factory()
    events = {}
    controls = {k:False for k in BAD}
    for tag,row in records.items():
        previous = prior[tag]
        call = calls.get(tag)
        event = events[tag] = dict(original=row['consumed'],same=False,matched=False,consumed=False,
                                   held=False,command=False,ms=None)
        if not call or not call['result']['bound'] or call['late']:
            event.update(reason='missing or late')
            break
        expected = observer.replace_borders(previous['control'],previous['span'])
        event['matched'] = (call['result']==expected and expected['digest']==row['digest']
                            and row['call']['result']==previous['control'])
        if not event['matched']:
            break
        try:
            decision,elapsed = observe(seq,tag,row,call)
        except ValueError as exc:
            event['reason'] = str(exc)
            break
        event.update(ms=elapsed,worst_mm=decision['drift']['worst_mm'])
        if not row['consumed']:
            check(tag==list(records)[-1] and row['refusal']=='visible support drift','unknown historical stop')
            event['held'] = tag=='adjusted' and 'goal_q' not in decision and seq.pending[-1] is None
            # Discard this local sequence, never consume the new observation or request another frame.
            break
        old = row['decision']
        if not same_geometry(old,decision):
            break
        q = seq.consume(row['stamp'],row['q'],True,row['ms'])
        same = (q is not None and np.array_equal(q,old['goal_q'])) if tag in STAGE.stage.MOVES else q is None
        event.update(same=same,command=q is not None,consumed=True)
        if not same:
            break
    if len(events)>=2 and all(events[t]['consumed'] for t in ('reference','stage')):
        controls = {k:adverse(factory,records,calls,k) for k in BAD}
    return dict(events=events,aligned=seq.aligned,controls=controls)


def summary(groups):
    check(list(groups)==list(study.PINS) and all(list(g)==SLOTS for g in groups.values()),'missing series')
    sequences = [seq for group in groups.values() for seq in group.values()]
    frames = [e for seq in sequences for e in seq['events'].values()]
    controls = [seq['controls'] for seq in sequences]
    check(all(list(c)==list(BAD) for c in controls),'lost controls')
    stats = dict(frames=len(frames),matched=sum(e['matched'] for e in frames),
                 consumed=sum(e['consumed'] for e in frames),same=sum(e['same'] for e in frames),
                 commands=sum(e['command'] for e in frames),holds=sum(e['consumed'] and not e['command'] for e in frames),
                 aligned=sum(seq['aligned'] for seq in sequences),unissued=sum(e['held'] for e in frames),
                 worst_ms=max((e['ms'] for e in frames if e['ms'] is not None),default=None),
                 negatives=sum(sum(c.values()) for c in controls))
    ok = (stats['frames']==stats['matched']==223 and stats['consumed']==stats['same']==222
          and stats['commands']==stats['holds']==111 and stats['aligned']==27
          and stats['unissued']==1 and stats['negatives']==140
          and stats['worst_ms']<=200.)
    return dict(stats,passed=ok,new_families=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'invalid prediction lock')
    prior = read(study.OUT/'predictions.json')
    groups = read(OUT/'predictions.json')
    model,limits,_ = audit.reach.constants()
    scores = {}
    for name,group in groups.items():
        station = read(HOME/name/'registration.json')['station']
        def factory():
            return STAGE.Sequence(model,limits,station)
        scores[name] = {slot:evaluate(factory,seq,prior[name][slot],study.manifest(name,slot)[2]['observations'])
                        for slot,seq in group.items()}
    stats = summary(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
