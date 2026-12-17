"""Time two isolated narrow optical workers on identical sealed development packets."""
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import numpy as np

import phase4_narrow_datum_replay as prior
from phase4_narrow_datum_replay import HOME,ROOT,read,sha,emit,check,trial,SLOTS,host,shared,exercise
import phase4_narrow_overlap as candidate
import phase4_surface_reference as study

ID = 'phase4_narrow_overlap_v1'
OUT = trial.DATA/ID
BASE = HOME/prior.ID
PIN = '5fcccc685d8ff1459334a00e17ece1bf750a4aab9b6e624fc0178323600eaac1'
REVIEW = HOME/study.ID
REVIEW_PIN = '90c5ce07441641b57c54ffebb73a612d3324b48643a1917c1a0662d89b0a4a28'
MORE = study.GROUPS[len(prior.BATCHES):]
LABELS = ('serial','overlap')


def expected():
    old = read(BASE/'scores.json')['rows']
    extra = [('/'.join((k,n,r)),r=='pair') for k in MORE for n in SLOTS for r in ('pair','second')
             if r=='pair' or (k,n) not in study.MISSING]
    check(list(prior.BATCHES)==list(study.GROUPS[:4]) and len(old)==195 and len(extra)==46,
          'wrong input selection')
    return [(k,v['reset']) for k,v in old.items()]+extra


def registration():
    old = read(BASE/'summary.json')
    control,groups = prior.registration()
    check(old['passed'] and sha(BASE/'summary.json')==PIN and old['scores']==sha(BASE/'scores.json')
          and old['lock']==sha(BASE/'lock.json')==sha(prior.OUT/'lock.json')
          and read(BASE/'start.json')==control and read(BASE/'lock.json')==
          dict(start=sha(BASE/'start.json'),predictions=sha(prior.OUT/'predictions.json')),
          'changed narrow baseline')
    wide = read(REVIEW/'summary.json')
    plan = read(REVIEW/'start.json')
    check(wide['passed'] and sha(REVIEW/'summary.json')==REVIEW_PIN and wide['scores']==sha(REVIEW/'scores.json')
          and wide['lock']==sha(REVIEW/'lock.json') and plan==study.registration()
          and read(REVIEW/'lock.json')==dict(start=sha(REVIEW/'start.json'),predictions=sha(study.OUT/'predictions.json')),
          'changed paired cohorts')
    files = [Path(__file__),Path(prior.__file__),Path(candidate.__file__),Path(study.__file__),
             Path(shared.__file__),Path(candidate.bridge.__file__),Path(candidate.optics.__file__)]
    for parent in (BASE,REVIEW):
        files.extend(parent/(k+'.json') for k in ('start','lock','scores','summary'))
    for k in MORE:
        folder = HOME/k
        proof = read(folder/'audit/summary.json')
        check(sha(folder/'lock.json')==proof['physical']==sha(trial.DATA/k/'lock.json')
              and sha(folder/'audit/scores.json')==proof['scores'],'changed cohort')
        files.extend(folder/(k+'.json') for k in ('lock','audit/scores','audit/summary'))
    sources = dict(control['sources'])
    sources.update(plan['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'different implementation')
    return dict(id=ID,baseline=PIN,review=REVIEW_PIN,sources=sources,names=[list(t) for t in expected()],
                methods=list(LABELS),authority=False,qualification=False,new_families=0,
                design='Compare the serial single-fit baseline with an independent narrow worker '
                       'that fits the same edge while hashing and validating that same immutable page. '
                       'Each worker sees 195 original development exposures and all 46 subsequent '
                       'development exposures through route_review. Exclude quarantined, qualification '
                       'and holdout data. Alternate order by frame. Never reuse work across requests, '
                       'including invalid or duplicate frames. Preserve full host timing, bridge copies, '
                       'hashes, model, optics and state. Require all 241 outputs identical to each other '
                       'and to archive, all bound, every call <=200 ms and identical rejection controls. '
                       'Require lower median and positive median paired saving overall, for each order '
                       'and on the added frames. No claim of an actual camera round trip.'),groups


def extra_inputs():
    sensor = trial.sensor
    for key in MORE:
        root = trial.DATA/key
        lock = read(HOME/key/'lock.json')
        for slot in SLOTS:
            folder = root/slot
            check(sha(folder/'run.json')==lock[slot+'/run.json'],'unsealed exposure')
            history = read(folder/'run.json')
            for tag,role in [('arrival','pair'),('park','second')]:
                if role not in history:
                    check(role=='second' and (key,slot) in study.MISSING,'lost exposure')
                    continue
                group = history[role]
                with patch.object(sensor,'OUT',root),patch.dict(sensor.packet.VIEWS,study.native.camera.VIEWS):
                    packet = sensor.load(folder,tag,1,'narrow',group['frames'],lock)
                check(group['narrow_hash']==group['narrow']['result']['digest']==host.optics.fingerprint(packet),
                      'wrong sensor')
                yield '/'.join((key,slot,role)),role=='pair',packet,group['narrow']['result']


def frames(groups):
    yield from prior.frames(groups)
    for key,reset,arrays,_ in extra_inputs():
        yield key,reset,arrays


def predict():
    protocol,groups = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',protocol)
    models,selection = host.parameters()
    rows,examples = {},[]
    with shared.channel(models,selection) as first,candidate.channel(models,selection) as second:
        readers = first,second
        for i,((key,reset,arrays),item) in enumerate(zip(frames(groups),protocol['names'],strict=True)):
            check(item==[key,reset] and key not in rows,'changed sequence')
            if reset:
                for camera in readers:
                    camera.reset()
            if len(examples)<3:
                examples.append(arrays)
            digest = host.optics.fingerprint(arrays)
            calls = {}
            for j in (i%2,1-i%2):
                calls[LABELS[j]] = readers[j].read(arrays)
            check(digest==host.optics.fingerprint(arrays),'mutated page')
            rows[key] = dict(index=i,reset=reset,digest=digest,calls=calls)
            if (i+1)%40==0:
                print('frames',i+1,flush=True)
        controls = [exercise(reader,examples) for reader in readers]
    check(protocol==registration()[0],'changed protocol')
    emit(OUT/'predictions.json',dict(rows=rows,controls=controls))
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def stats(rows):
    a,b = ([r['ms'][j] for r in rows] for j in range(2))
    savings = [x-y for x,y in zip(a,b,strict=True)]
    return dict(n=len(rows),serial_ms=median(a),overlap_ms=median(b),serial_max_ms=max(a),overlap_max_ms=max(b),
                faster=sum(x>0 for x in savings),median_saving_ms=median(savings),
                improved=median(a)>median(b) and median(savings)>0.)


def summary(scores):
    rows = list(scores['rows'].values())
    check(list(scores['rows'])==[k for k,_ in expected()] and len(scores['controls'])==2,'wrong denominator')
    for i,(r,(_,reset)) in enumerate(zip(rows,expected(),strict=True)):
        check(r['index']==i and r['reset'] is reset and len(r['digest'])==64 and len(r['ms'])==2
              and all(np.isfinite(t) and t>0. for t in r['ms']) and r['late']==[t>200. for t in r['ms']],
              'invalid order or clock')
    overall,first,last,extra = [stats(q) for q in (rows,rows[::2],rows[1::2],rows[195:])]
    controls = scores['controls']
    safe = all(c['passed'] for c in controls) and controls[0]==controls[1]
    improved = all(g['improved'] for g in (overall,first,last,extra))
    exact = sum(r['equal'] and r['archived'] and r['bound'] for r in rows)
    late = sum(sum(r['late']) for r in rows)
    return dict(overall=overall,serial_first=first,overlap_first=last,added=extra,
                exact=exact,late=late,controls=safe,passed=exact==241 and not late and safe and improved,
                qualification=False,new_families=0,authority=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration()[0],'changed packet set')
    data = read(OUT/'predictions.json')
    refs = prior.references()
    refs.update({k:(r,b) for k,b,_,r in extra_inputs()})
    check(list(data['rows'])==list(refs),'changed exposure list')
    rows = {}
    for i,(key,item) in enumerate(data['rows'].items()):
        calls = item['calls']
        ref,reset = refs[key]
        a,b = [calls[k]['result'] for k in LABELS]
        check(list(calls)==list(LABELS)[::(-1 if i%2 else 1)] and reset==item['reset']
              and item['digest']==ref['digest']==a['digest']==b['digest'],'changed pixels')
        rows[key] = dict(index=item['index'],reset=reset,digest=item['digest'],decision=a['decision'],
                         ms=[calls[k]['ms'] for k in LABELS],late=[calls[k]['late'] for k in LABELS],
                         equal=a==b,archived=a==b==ref,bound=bool(a['bound'] and b['bound']))
    scores = dict(rows=rows,controls=data['controls'])
    result = summary(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
