"""Apply one fixed HD field to nine earlier, disjoint noise cohorts, without changing the controller."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase4_hold_alignment_v2 as alignment
from phase4_hold_alignment_v2 import ROOT,HOME,DATA,sha,read,check,io,sensor,SHAPE,transmit,axes,worker,WORKER
from phase4_hold_alignment import select,emit,review,prior


ID = 'phase4_hold_transfer_v1'
OUT = DATA/ID
BASE = HOME/alignment.ID
PIN = '1d46c24924afbec0642cb2f60180ec956376e2b2e80528684be03b7041f10d39'
CHOICE = 10
COHORTS = {
    'phase4_first_review_v2':'938a688a18d7ca2d6ac0248a4cd5c1ecfa97c9fc1bcc5f11beab4dc7d44958d9',
    'phase4_review_pipeline_v1':'d1ab1074a69ea43a4619f491567cec573fba95f80910e512fefbb0c86a88a54a',
    'phase4_span_live_v1':'4c31ae6a8d5cc768d380f0373a3acc94e7b5857bca49df2d810a74f306c786fc',
    'phase4_station_packet_v1':'c1bf70b009a233e21b841063e613255377a97af73dfa3efaaf2e571fbd6fe3e2',
    'phase4_dual_window_v1':'a30be0fa5749143924ab8c63e327a5076ae44c747dfca244ee1a22537e6787bc',
    'phase4_aligned_review_v1':'c7f52e5053d2985bc454c0d35777a289b00f74eea0483199861f4d6741713368',
    'phase4_guard_cost_v1':'9a5d906f59161b1aa84a35d65bb81c88f3d4ce8418af1b4651e6af55baf7654e',
    'phase4_resident_review_v1':'31959b0c6b64ca7eb32ac75e60e62335c3c26bd0437d19edc05ec2513d727c27',
    'phase4_canonical_review_v1':'85d65c75a57166b21620b45a4582c62cbdb16fac32a6360400e03c5856677d99',
}
NAMES = [group+'/'+name for group in COHORTS for name in review.SLOTS]
STEPS = dict(arrival=144,confirm=145,near=160,verify=161,adjusted=176,settled=177,open=180,
             advanced=195,post=248,park=249)
SHORT = {NAMES[4]:176,NAMES[31]:144}
ENDPOINTS = ('arrival','park','uncut','absent','lost')


def registration():
    plan = alignment.registration()
    result = read(BASE/'summary.json')
    check(plan==read(BASE/'start.json') and sha(BASE/'summary.json')==PIN
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                              predictions=sha(alignment.OUT/'predictions.json'))
          and result==dict(alignment.summarize(read(BASE/'scores.json')),lock=sha(BASE/'lock.json'),
                           scores=sha(BASE/'scores.json')) and result['eligible']==[CHOICE]
          and result['choice']==CHOICE and worker.OFFSETS[CHOICE]==(-1,-1),'changed selection')
    sources = dict(plan['sources'])
    files = [Path(__file__),Path(alignment.__file__)]
    for key in ('start','lock','summary','scores'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(alignment.OUT/p.name),'changed control')
        files.append(p)
    streams = set()
    for group,pin in COHORTS.items():
        folder = HOME/group
        proof = read(folder/'audit/summary.json')
        lock = read(folder/'lock.json')
        seed = read(folder/'registration.json')['binding']['seed_base']
        check(sha(folder/'audit/summary.json')==pin and proof['scores']==sha(folder/'audit/scores.json')
              and proof['physical']==sha(folder/'lock.json') and proof['lock']==sha(folder/'audit/lock.json')
              and lock['registration.json']==sha(folder/'registration.json'),'unbound transfer cohort')
        for index,slot in enumerate(review.SLOTS):
            name = group+'/'+slot
            check(seed+index not in streams and seed+index<4241012 and name not in plan['names'],
                  'overlapping streams')
            streams.add(seed+index)
            for tag,step in STEPS.items():
                check((slot+'/'+tag+'.npz' in lock)==(step<=SHORT.get(name,249)),'missing or added frame')
        for key in ('registration','lock','audit/lock','audit/summary','audit/scores'):
            p = folder/(key+'.json')
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'changed trial')
            files.append(p)
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,parent=PIN,choice=CHOICE,names=NAMES,short=SHORT,seeds=sorted(streams),sources=sources,
                design='Freeze offset (-1,-1) before opening nine earlier P1 development noise cohorts '
                       'for this comparison. These were not used for offset selection. No new mechanical '
                       'families, holdouts or online calls. Keep both prior interruptions. At the two '
                       'parked views, require 36 readable references, 36 next-cohort uncut controls and '
                       '34 post-cut readings, all in band and consistent with the measured widths. '
                       'Refuse all 70 absent-depth controls. All calls <=200 ms including sampling, '
                       'hashing and inference. Separately require uninterrupted chronological HOLD '
                       'with the same immutable reference through all ten exposures, including the '
                       'approach and open blades. Count all 36 histories, no credit after a failure. '
                       'Lock all optical decisions before structural comparison. No action, permission, '
                       'acquisition-time credit or qualification.')


def frames(name):
    group,slot = name.split('/')
    folder = DATA/group/slot
    lock = read(HOME/group/'lock.json')
    check(sha(folder/'run.json')==lock[slot+'/run.json'],'changed log')
    log = read(folder/'run.json')
    session = SimpleNamespace(ID=group,OUT=DATA/group)
    first,pose,stamp = prior.prior.frame(session,slot,False)
    raw = dict(arrival=first)
    for tag,step in list(STEPS.items())[1:]:
        if step>SHORT.get(name,249):
            continue
        event = log['observations'][tag] if tag in log['observations'] else log[tag]
        source = folder/(tag+'.npz')
        check(event['steps']==step and event['shutter']['stamp']==event['stamp']
              and abs(event['stamp']-stamp-.05*(step-144))<1.e-7
              and event['shutter']['sensor']==log['pair']['sensor']
              and sha(source)==lock[slot+'/'+source.name],'unbound shutter')
        with np.load(source,allow_pickle=False) as f:
            check(f.files==['rgb','depth','valid'],'extra input')
            rgb,z,valid = arrays = tuple(f[k] for k in f.files)
        check(np.array_equal(z>0.,valid) and valid.any() and event['digest']==sensor.optics.fingerprint(arrays),
              'different pixels')
        raw[tag] = rgb,z
    k = list(COHORTS)
    next_group = k[(k.index(group)+1)%len(k)]
    uncut,other,t = prior.prior.frame(SimpleNamespace(ID=next_group,OUT=DATA/next_group),slot,False)
    check(abs(t-stamp)<1.e-7 and all(np.allclose(a,b,rtol=0.,atol=1.e-8)
                                      for a,b in zip(pose,other,strict=True)),'wrong uncut pose')
    return dict(raw,uncut=uncut)


def packets(name):
    raw = frames(name)
    ref = raw['arrival']
    cases = {key:(ref,image) for key,image in raw.items()}
    cases['absent'] = ((ref[0],np.zeros_like(ref[1])),)*2
    if 'park' in raw:
        rgb,z = raw['park']
        cases['lost'] = ref,(rgb,np.zeros_like(z))
    return cases


def predict():
    plan = registration()
    grid = axes(CHOICE)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=transmit),io.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for name in NAMES:
            row = rows[name] = {}
            for tag,raw in packets(name).items():
                t0 = perf_counter_ns()
                pair = tuple(select(p,grid) for p in raw)
                ids = [sensor.optics.fingerprint(p) for p in pair]
                reply = ask(CHOICE,pair)
                check(reply.pop('alignment')==CHOICE,'wrong field')
                row[tag] = dict(reply=reply,ids=ids,ms=(perf_counter_ns()-t0)*1.e-6)
    check(plan==registration(),'different files')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)

def support(name):
    group,slot = name.split('/')
    path = DATA/group/slot/'support.npz'
    check(sha(path)==read(HOME/group/'lock.json')[slot+'/support.npz'],'changed mechanical trace')
    audit = read(HOME/group/'audit/scores.json')[slot]
    with np.load(path,allow_pickle=False) as data:
        nodes = data['nodes']
    check(nodes.shape==(SHORT.get(name,249),14,24,3) and np.isfinite(nodes).all()
          and audit['support']['steps']==len(nodes)
          and all(audit['support'][a]['deepest_mm']>=2.5 for a in ('psm1','psm3'))
          and (not audit['bite'] if name in SHORT else audit['bite']['exact_three'] and audit['closures']==1),
          'unverified cut or support')
    return nodes


def one(name,records):
    raw = packets(name)
    check(list(raw)==list(records),'missing exposure')
    nodes,grid = support(name),axes(CHOICE)
    origin = records['arrival']['reply']
    out = {}
    for tag,pair in raw.items():
        event = records[tag]
        reply = event['reply']
        ids = [sensor.optics.fingerprint(select(p,grid)) for p in pair]
        single = tag in ('arrival','absent')
        check(ids==event['ids'] and (ids[0]==ids[1])==single and (reply['current'] is None)==single
              and np.isfinite(event['ms']) and event['ms']>0.,'inconsistent capture')
        if not single:
            check(all(origin[k]==reply[k] for k in ('facts','measurement')),'reference changed')
        item = reply if single else reply['current']
        reading = sensor.visibility.inspect(item)
        measurement = item['measurement']
        if tag in ('lost','absent'):
            check(not reading['lifted'] and reading['action']=='missing','missing depth accepted')
            physical = None
        else:
            actual = support(NAMES[(NAMES.index(name)+4)%len(NAMES)])[143] if tag=='uncut' else nodes[STEPS[tag]-1]
            physical = review.grade(measurement,nodes[143],actual)
        out[tag] = dict(action=reading['action'],error=reading['error'],mad=reading['mad'],rows=reading['rows'],
                        pair=measurement['pair'],depth=reading['by_column'],physical=physical,ms=event['ms'],ids=ids)
    return out


def accepted(sample):
    return (sample['action']=='in_band' and sample['physical']['agrees'] and sample['ms']<=200.)


def summarize(rows):
    check(list(rows)==NAMES,'different histories')
    stops = []
    for k,(name,record) in enumerate(rows.items()):
        tags = [t for t,n in STEPS.items() if n<=SHORT.get(name,249)]
        check(list(record)==tags+['uncut','absent']+([] if name in SHORT else ['lost']),'missing comparison')
        initial = record['arrival']['ids'][0]
        check(record['arrival']['ids']==[initial,initial] and len({record[t]['ids'][1] for t in tags})==len(tags)
              and all(v['ids'][0]==initial for t,v in record.items() if t!='absent')
              and record['uncut']['ids'][1]==rows[NAMES[(k+4)%len(NAMES)]]['arrival']['ids'][0],
              'different reference or control')
        for tag,sample in record.items():
            p = sample['physical']
            check((p is None)==(sample['action']=='missing') and np.isfinite(sample['ms']) and sample['ms']>0.
                  and (p is None or p['agrees']==(p['action']==sample['action'])),'bad score')
        stops.append(next((t for t in tags if not accepted(record[t])),
                          'interrupted' if name in SHORT else 'complete'))
    report = {}
    for tag in (*STEPS,'uncut','absent','lost'):
        subset = [row[tag] for row in rows.values() if tag in row]
        negative = tag in ('absent','lost')
        good = sum((v['action']=='missing' and v['ms']<=200.) if negative else accepted(v) for v in subset)
        errors = [abs(v['physical']['error_mm']) for v in subset if v['physical']]
        report[tag] = dict(n=len(subset),actions=dict(Counter(v['action'] for v in subset)),
                           verified=good,max_error_mm=max(errors,default=None),max_ms=max(v['ms'] for v in subset),
                           mismatches=sum(not v['physical']['agrees'] for v in subset if v['physical']))
    endpoint = all(report[k]['verified']==report[k]['n'] for k in ENDPOINTS)
    return dict(stages=report,endpoint=endpoint,first_stop=dict(Counter(stops)),complete=stops.count('complete'),
                passed=endpoint and stops.count('complete')==36,calls=sum(v['n'] for v in report.values()),
                qualification=False,authority=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    check(list(predictions)==NAMES,'incomplete trials')
    rows = {name:one(name,predictions[name]) for name in NAMES}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['endpoint'],report['first_stop'],report['calls'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        plan = registration()
        print('verified',plan['id'],sum(len(packets(name)) for name in NAMES),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
