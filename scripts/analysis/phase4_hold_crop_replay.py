"""Compare the original and immutable native HOLD packets on the same closed trajectories."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_hold_transport as source
from run_phase4_hold_transport import ROOT,HOME,DATA,ROLES,SLOTS,check,read,emit,sha,offline,visibility
import phase4_hold_crop as native
import phase4_hold_transport_audit as audit

ID = 'phase4_hold_crop_v1'
OUT = DATA/ID
OLD = HOME/source.ID
PIN = 'e36a1ebdbfb08e90f2db9fdd0e21fd5e0e0660fa15b8465fec29b01974d86a87'
METHODS = ('original','direct')


def registration():
    report = read(OLD/'transport/summary.json')
    batch = read(source.OUT/'registration.json')
    lock = read(source.OUT/'hold/lock.json')
    proof = read(OLD/'hold/summary.json')
    check(sha(OLD/'transport/summary.json')==PIN==sha(source.OUT/'transport/summary.json')
          and report['matched']==report['shots']==32 and report['timely']==8
          and sha(OLD/'transport/scores.json')==report['scores']
          and sha(OLD/'hold/summary.json')==report['replay']
          and sha(source.OUT/'hold/lock.json')==proof['lock']==sha(OLD/'hold/lock.json')
          and sha(source.OUT/'hold/start.json')==lock['start']
          and all(sha(source.OUT/'hold'/k)==v for k,v in lock['files'].items())
          and sha(source.OUT/'lock.json')==sha(OLD/'lock.json')==read(source.OUT/'hold/start.json')['lock']
          and read(source.OUT/'lock.json')==source.seal() and batch==source.registration(),
          'changed optical control')
    sources = dict(batch['acquisition_sources'])
    files = [Path(__file__),Path(native.__file__),Path(audit.__file__),OLD/'lock.json',OLD/'hold/lock.json',
             OLD/'hold/summary.json',OLD/'transport/summary.json',OLD/'transport/scores.json']
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,sources=sources,prior=PIN,slots=SLOTS,roles=list(ROLES),methods=list(METHODS),
                design='Offline only, all 32 native HOLD frames with the exact same camera response. '
                       'Same isolated optical worker for both methods. Alternate their order by slot. '
                       'Time from a verified, already loaded native frame to return of staging and measurement. '
                       'Include full pixel hash for both methods. No camera, guards or end-to-end claim.',
                gates='No additional samples. Both methods must exactly reproduce every original live and '
                      'independent raw prediction, also on failures. Require both sides under 200 ms per call. '
                      'Require smaller paired median time for direct processing on all 24 tracking pairs '
                      'as a group. Report per-case medians, worst times, wins and any timing failure.')


def frames(name):
    folder = source.OUT/name
    records = read(folder/'run.json')[source.AUX]
    result = {}
    check(list(records)==list(ROLES),'missing exposure')
    with patch.dict(source.packet.VIEWS,{source.AUX:(1280,960,70)}):
        for tag,m in records.items():
            path = folder/('hold_'+tag+'.npz')
            check(sha(path)==m['sha256'],'wrong optical source')
            with np.load(path,allow_pickle=False) as z:
                check(z.files==['rgb','depth','valid'],'unexpected fields')
                arrays = source.packet.packet(source.AUX,tuple(z[k] for k in z.files))
            for a in arrays:
                a.flags.writeable = False
            check(native.digest(arrays)==m['digest'],'wrong loaded pixels')
            result[tag] = m,arrays
    return result


def series(ask,group,mode):
    check(mode in METHODS and list(group)==list(ROLES),'wrong replay order')
    cache = native.Session(ROLES,offline.LENS)
    full = {}
    events = {}
    for tag,(meta,arrays) in group.items():
        start = perf_counter_ns()
        if mode=='original':
            token = offline.optics.fingerprint(arrays)
            full[tag] = (dict(meta,sha256=token),arrays[:2])
            result = visibility.first.observe(ask,offline.pair(full,tag),offline.LENS)
        else:
            result = cache.measure(tag,meta,arrays,ask,offline.host.K[2],visibility.stage)
        result['ms'] = (perf_counter_ns()-start)*1.e-6
        events[tag] = result
    return events


def acquire():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    files = {}
    with patch.object(visibility.first,'packet',visibility.packet),offline.channel(
            offline.color.base.ADAPTER.v.optical.PY,source.WORKER) as ask:
        for i,name in enumerate(SLOTS):
            loaded = frames(name)
            rows = {mode:series(ask,loaded,mode) for mode in METHODS[::1 if i%2==0 else -1]}
            path = OUT/(name+'.json')
            emit(path,rows)
            files[path.name] = sha(path)
    check(all(sha(ROOT/k)==v for k,v in plan['sources'].items()),'changed replay sources')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(name):
    data = read(OUT/(name+'.json'))
    old = read(source.OUT/'hold'/(name+'.json'))['rows']
    group = frames(name)
    expected = METHODS[::1 if SLOTS.index(name)%2==0 else -1]
    check(list(data)==list(expected) and all(list(g)==list(ROLES) for g in data.values()),'wrong order')
    result = {}
    for tag,(meta,arrays) in group.items():
        original = meta['live']
        origins = [q[0] for q in offline.pair(group,tag)]
        check(audit.agrees(original,old[tag],origins),'bad original observation')
        result[tag] = dict(action=(original['current'] or original)['measurement']['action'],
                           digest=meta['digest'])
        for method in METHODS:
            row = data[method][tag]
            result[tag][method] = dict(ms=row['ms'],exact=audit.agrees(row,old[tag],origins)
                                       and dict(row,ms=0)==dict(original,ms=0))
    return result


def summarize(records):
    check(list(records)==SLOTS and all(list(v)==list(ROLES) for v in records.values()),'wrong cases')
    all_rows = [q for values in records.values() for q in values.values()]
    check(len({q['digest'] for q in all_rows})==32 and all(type(q[k]['exact']) is bool
          and np.isfinite(q[k]['ms']) and q[k]['ms']>=0. for q in all_rows for k in METHODS),'bad evidence')
    def profile(rows):
        delta = [q['original']['ms']-q['direct']['ms'] for q in rows]
        return dict(count=len(rows),median_gain_ms=median(delta),faster=sum(x>0. for x in delta),
                    median_ms={k:median(r[k]['ms'] for r in rows) for k in METHODS})
    tracking = {name:[values[t] for t in ROLES[2:]] for name,values in records.items()}
    active = profile([r for rows in tracking.values() for r in rows])
    exact = sum(q[k]['exact'] for q in all_rows for k in METHODS)
    worst = {k:max(q[k]['ms'] for q in all_rows) for k in METHODS}
    passed = exact==64 and max(worst.values())<=200. and active['median_gain_ms']>0.
    return dict(passed=passed,exact=exact,all=profile(all_rows),tracking=active,worst_ms=worst,
                slots={n:profile(g) for n,g in tracking.items()},new_families=0,
                authority=False,online=False,qualification=False)


def score(pin):
    lock = read(OUT/'lock.json')
    check(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
          and read(OUT/'start.json')==registration() and list(lock['files'])==[n+'.json' for n in SLOTS]
          and all(sha(OUT/k)==v for k,v in lock['files'].items()),'bad optical lock')
    records = {n:grade(n) for n in SLOTS}
    stats = summarize(records)
    emit(OUT/'scores.json',records)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats['passed'],stats['exact'],stats['tracking'],stats['worst_ms'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
