"""Validate reuse of one fixed-edge fit on the narrow development window. No control."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import phase4_wide_domain as live
from phase4_wide_domain import HOME,ROOT,read,sha,emit,check,trial,SLOTS
import phase4_narrow_window_replay as previous
from phase4_narrow_window_replay import roi,host,data,exercise
import phase4_narrow_datum as shared

ID = 'phase4_narrow_datum_v1'
OUT = trial.DATA/ID
BASE = HOME/previous.ID
PIN = '3de37fb29e907577495d2b4819d366eea32d4cf879041028f82b1d85d7c60325'
BATCHES = dict(live.PREVIOUS,phase4_station_packet_v1='c1bf70b009a233e21b841063e613255377a97af73dfa3efaaf2e571fbd6fe3e2')
LABELS = ('original','shared')


def registration():
    control,groups = previous.register()
    baseline = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and baseline['passed'] and sha(BASE/'scores.json')==baseline['scores']
          and sha(BASE/'lock.json')==baseline['lock']==sha(previous.OUT/'lock.json')
          and read(BASE/'start.json')==control and read(BASE/'lock.json')==
          dict(start=sha(BASE/'start.json'),predictions=sha(previous.OUT/'predictions.json')),
          'unverified window comparison')
    sources = control['sources'].copy()
    files = [Path(__file__),Path(shared.__file__),Path(previous.__file__),Path(live.__file__),
             Path(trial.sensor.__file__),Path(trial.entry.__file__),Path(trial.__file__),
             *(BASE/(k+'.json') for k in ('start','lock','scores','summary'))]
    for key,pin in BATCHES.items():
        root = HOME/key
        report = read(root/'audit/summary.json')
        check(sha(root/'audit/summary.json')==pin and sha(root/'lock.json')==report['physical']==
              sha(trial.DATA/key/'lock.json') and sha(root/'audit/scores.json')==report['scores'],
              'different P1 history')
        files.extend(root/(k+'.json') for k in ('lock','audit/summary','audit/scores'))
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    plan = dict(id=ID,sources=sources,window=PIN,batches=BATCHES,labels=list(LABELS),
                design='All 32 known development sequences of five exposures and all four entrance '
                       'references from the narrow window comparison. Also every narrow frame from '
                       'the registered in-position first-stroke studies, including interruptions. '
                       'No formal qualification or holdout input. Alternate which independent worker '
                       'process goes first on each frame. Identical pixels, lens, memory bridge, optics, '
                       'classifier and session boundaries. In the second process compute the fixed edge '
                       'once inside each immutable exposure, never share it across reads. Do not repeat '
                       'calls. Keep every timeout, unknown and failed reference. Lock before comparison.',
                gates='Require exact result equality including hashes, probabilities, history and '
                      'decisions between processes and against the archived original. All bound and '
                      'within 200 ms including transfer and both hashes. Require smaller overall median '
                      'and positive median paired saving, plus rejection of duplicates, absent depth '
                      'and missing reference with reset recovery. No camera or excursion timing claim.',
                authority=False,qualification=False,new_families=0)
    return plan,groups


def frames(groups):
    bg = data.dictionary(previous.PILOT/'dictionary')
    for name,entry in groups.items():
        folder = previous.PILOT/'pilot'/name
        meta = read(folder/'acquired.json')
        check(sha(folder/'camera.zip')==meta['camera'],'changed pilot')
        with ZipFile(folder/'camera.zip') as source:
            for slot,job in entry['jobs'].items():
                stream = data.Sequence(bg,job['seed'])
                count = 0
                for frame in data.SHOTS:
                    if not frame.endswith('_review.npz'):
                        stream.step(frame)
                        continue
                    loc = slot+'/'+frame
                    arrays = stream.decode(source.read(loc),frame,meta['frames'][loc])
                    yield name+'/'+loc,count==0,roi.crop(arrays)
                    count += 1
                check(count==5,'incomplete pilot')
    native = read(previous.LIVE/'lock.json')
    for name in SLOTS:
        folder = previous.LIVE/name
        file = folder/'sweep/01_arrival_narrow.npz'
        check(sha(file)==native[file.relative_to(previous.LIVE).as_posix()],'changed entrance')
        with np.load(file,allow_pickle=False) as z:
            check(z.files==['rgb','depth','valid'],'unexpected image payload')
            yield name,True,roi.crop(host.packet.packet('review',tuple(z[k] for k in z.files)))
    sensor = trial.sensor
    for k in BATCHES:
        root = trial.DATA/k
        lock = read(root/'lock.json')
        with patch.object(sensor,'OUT',root),patch.dict(sensor.packet.VIEWS,trial.camera.VIEWS):
            for name in SLOTS:
                folder = root/name
                check(sha(folder/'run.json')==lock[name+'/run.json'],'changed trial')
                log = read(folder/'run.json')
                for tag,role in zip(('arrival','park'),live.ROLES,strict=True):
                    if role not in log:
                        check((k,name,role)==('phase4_review_pipeline_v1','probe_0_0','second'),
                              'lost narrow exposure')
                        continue
                    inputs = sensor.load(folder,tag,1,'narrow',log[role]['frames'],lock)
                    yield '/'.join((k,name,role)),role=='pair',inputs


def predict():
    plan,groups = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows,examples = {},[]
    models,selection = host.parameters()
    with roi.channel(models,selection) as first,shared.channel(models,selection) as second:
        readers = first,second
        for key,reset,arrays in frames(groups):
            if reset:
                for reader in readers:
                    reader.reset()
            if len(examples)<3:
                examples.append(arrays)
            digest = host.optics.fingerprint(arrays)
            i = len(rows)
            check(key not in rows,'duplicate name')
            calls = {}
            for j in (i%2,1-i%2):
                calls[LABELS[j]] = readers[j].read(arrays)
            check(digest==host.optics.fingerprint(arrays),'mutated sensor page')
            rows[key] = dict(index=i,reset=reset,digest=digest,calls=calls)
            if (i+1)%40==0:
                print('read',i+1,flush=True)
        checks = [exercise(reader,examples) for reader in readers]
    check(plan==registration()[0],'different plan')
    emit(OUT/'predictions.json',dict(rows=rows,controls=checks))
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def references():
    archive = read(previous.OUT/'predictions.json')['calls']
    result = {k:(r['compact']['result'],i>=160 or i%5==0) for i,(k,r) in enumerate(archive.items())}
    check(len(result)==164,'missing window case')
    for key in BATCHES:
        for name in SLOTS:
            root = trial.DATA/key
            file = root/name/'run.json'
            check(sha(file)==read(HOME/key/'lock.json')[name+'/run.json'],'changed optical packet')
            log = read(file)
            for role in live.ROLES:
                if role in log:
                    result['/'.join((key,name,role))] = log[role]['narrow']['result'],role=='pair'
    return result


def totals(rows):
    def describe(label):
        values = [r['ms'][label] for r in rows]
        return dict(median_ms=median(values),maximum_ms=max(values),timely=sum(
            0.<t<=200. and not r['late'][label] for t,r in zip(values,rows,strict=True)))
    saving = [r['ms'][0]-r['ms'][1] for r in rows]
    return dict(n=len(rows),original=describe(0),shared=describe(1),median_paired_ms=median(saving),
                faster=sum(x>0. for x in saving),equal=sum(r['equal'] for r in rows),
                matched=sum(r['matched'] for r in rows),bound=sum(r['bound'] for r in rows),
                decisions=dict(Counter(r['decision'] for r in rows)))


def summary(data):
    rows = list(data['rows'].values())
    checks = data['controls']
    window = list(read(BASE/'scores.json')['rows'])
    fresh = ['/'.join((k,n,r)) for k in BATCHES for n in SLOTS for r in live.ROLES
             if (k,n,r)!=('phase4_review_pipeline_v1','probe_0_0','second')]
    check(len(window)==164 and list(data['rows'])==window+fresh and len(checks)==2
          and len({r['digest'] for r in rows})==len(rows),'changed or duplicate setting')
    for i,r in enumerate(rows):
        check(r['index']==i and r['reset']==(i%5==0 if i<160 else i<164 or fresh[i-164].endswith('/pair'))
              and len(r['digest'])==64 and len(r['ms'])==len(r['late'])==2
              and all(type(t) in (float,int) and np.isfinite(t) and t>0. for t in r['ms'])
              and r['late']==[t>200. for t in r['ms']],'missing exposure or invalid clock')
    stats = totals(rows)
    safe = all(c['passed'] for c in checks) and checks[0]==checks[1]
    passed = (stats['bound']==stats['equal']==stats['matched']==stats['original']['timely']
              ==stats['shared']['timely']==len(rows) and safe and stats['median_paired_ms']>0.
              and stats['shared']['median_ms']<stats['original']['median_ms'])
    return dict(stats,window=totals(rows[:164]),visits=totals(rows[164:]),passed=passed,controls=safe,
                authority=False,new_families=0,qualification=False)


def score(pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and registration()[0]==read(OUT/'start.json'),'unsealed prediction')
    data = read(OUT/'predictions.json')
    archived = references()
    check(list(data['rows'])==list(archived),'missing archive match')
    rows = {}
    for key,item in data['rows'].items():
        ref,reset = archived[key]
        calls = item['calls']
        check(list(calls)==list(LABELS)[::(-1 if item['index']%2 else 1)] and item['reset']==reset
              and item['digest']==ref['digest']==calls['original']['result']['digest']
              ==calls['shared']['result']['digest'],'unbound reference')
        a,b = (calls[k]['result'] for k in LABELS)
        rows[key] = dict(index=item['index'],reset=reset,digest=item['digest'],decision=a['decision'],
                         ms=[calls[k]['ms'] for k in LABELS],late=[calls[k]['late'] for k in LABELS],
                         equal=a==b,matched=a==b==ref,bound=bool(a['bound'] and b['bound']))
    scores = dict(rows=rows,controls=data['controls'])
    result = summary(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
