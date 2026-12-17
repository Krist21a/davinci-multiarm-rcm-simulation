"""Compare original and calibrated first-shot ray paths on two locked four-slot series."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import phase4_resident_reference as diag
import phase4_reference_rounding as original
import run_phase4_route_review as current
from phase4_resident_reference import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,sensor,WINDOW

ID = 'phase4_route_reference_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_route_paths.py'
PIN = '7408ae751c28763f274b67fe08e19d9f9800869e9f1f2ac2652a87774e093e80'
STUDIES = current.previous,current
METHODS = dict(native=original.WORKER,calibrated=WORKER)


def registration():
    files = [Path(__file__),Path(diag.__file__),Path(original.__file__),*METHODS.values(),
             current.previous.candidate.WORKER]
    sources = {}
    seeds = []
    for trial,pin in zip(STUDIES,(read(current.SPEC)['report'],PIN),strict=True):
        base = HOME/trial.ID
        summary = read(base/'audit/summary.json')
        batch = read(base/'registration.json')
        check(sha(base/'audit/summary.json')==pin and summary['physical']==sha(base/'lock.json')
              and summary['lock']==sha(base/'audit/lock.json') and summary['scores']==sha(base/'audit/scores.json')
              and summary['pairs']==summary['matched']==4 and trial.PIN==sha(trial.SPEC)
              and sha(base/'registration.json')==read(base/'lock.json')['registration.json']
              and batch['binding']['seed_base']==read(trial.SPEC)['seed_base'],'unverified study')
        seeds.extend(range(batch['binding']['seed_base'],batch['binding']['seed_base']+4))
        files.extend([trial.SPEC,Path(trial.__file__)])
        for key in ('registration','lock','audit/summary','audit/lock','audit/scores'):
            p = base/(key+'.json')
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'different report')
            files.append(p)
        sources.update(batch['acquisition_sources'])
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()) and seeds==list(range(4241008,4241016)),
          'different reader or streams')
    return dict(id=ID,sources=sources,series=[m.ID for m in STUDIES],seeds=seeds,
                anchors=read(current.previous.REPLAY/'start.json')['anchors'],
                design='Re-read every locked intact wide input of the last two four-slot series. '
                       'Each instrumented reader sees only the original noisy images. Run both '
                       'the native and the deployed tile mapping. Require every deployed reference '
                       'decision, reason and logged fingerprint reproduced. Report all failed rays '
                       'in full-image coordinates. No tuning, synthetic pixels, alternate control, '
                       'second stroke, qualification, new family or motion.')


def measure():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    readings = {}
    for mode,worker in METHODS.items():
        groups = readings[mode] = {}
        with sensor.channel(sensor.ADAPTER.v.optical.PY,worker) as ask:
            for trial in STUDIES:
                rows = groups[trial.ID] = {}
                for start in (0,2):
                    names = SLOTS[start:start+2]
                    frames = [original.pixels(trial,k)[0] for k in names]
                    rows.update(zip(names,ask(WINDOW.FOCAL,frames),strict=True))
    check(registration()==plan,'changed inputs')
    emit(OUT/'observations.json',readings)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),observations=sha(OUT/'observations.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def detail(item):
    invalid = [p for p in original.sites(item) if not p['allowed']]
    failed = [dict(sample=p['sample'],label=p['label'],difference_mm=1000*(p['measured']-p['expected']),
                   segment=p['segment'],step=p['step'],xy=p['global_xy']) for p in invalid]
    check(item['accepted']==(bool(item['path']) and not failed),'incomplete ray trace')
    return dict(offset=item['offset'],accepted=item['accepted'],reason=item['reason'],
                witness=item['witness'],rays=len(item['path']),failed=failed)


def compare(plan,logs,live):
    check(list(logs)==list(METHODS) and list(live)==plan['series']
          and all(list(groups)==list(live) for groups in logs.values()),'missing series')
    result = {}
    for i,(key,cases) in enumerate(live.items()):
        check(list(cases)==SLOTS and all(list(r[key])==SLOTS for r in logs.values()),'missing mount')
        rows = result[key] = {}
        for j,(slot,receipt) in enumerate(cases.items()):
            a,b = [logs[m][key][slot] for m in METHODS]
            x,y = a['offset']
            shifted = [x-1,y] in plan['anchors']
            check(receipt['seed']==plan['seeds'][4*i+j] and receipt['matched']
                  and receipt['action'] in ('UNKNOWN','UNCUT') and b['accepted']==(receipt['action']=='UNCUT')
                  and b['reason']==receipt['reason'] and b['offset']==[x-int(shifted),y]
                  and (shifted or a==b),'unexplained reference mismatch')
            rows[slot] = dict(live=receipt,shifted=shifted,native=detail(a),calibrated=detail(b))
    return result


def summary(scores):
    rows = [r for series in scores.values() for r in series.values()]
    check(len(rows)==8,'missing measurements')
    return dict(count=len(rows),shifted=sum(r['shifted'] for r in rows),
                native=sum(r['native']['accepted'] for r in rows),
                calibrated=sum(r['calibrated']['accepted'] for r in rows),
                recovered=sum(not r['native']['accepted'] and r['calibrated']['accepted'] for r in rows),
                lost=sum(r['native']['accepted'] and not r['calibrated']['accepted'] for r in rows),
                authority=False,qualification=False,new_families=0)


def score(pin):
    plan = registration()
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==plan and read(OUT/'lock.json')==
          dict(start=sha(OUT/'start.json'),observations=sha(OUT/'observations.json')),'invalid lock')
    live = {}
    for trial in STUDIES:
        audit = read(HOME/trial.ID/'audit/scores.json')
        rows = live[trial.ID] = {}
        for name in SLOTS:
            seed,pair,images = diag.load(trial,name)
            rgb,z,_ = images['wide']
            check(sensor.optics.fingerprint((diag.bind.response.mapped(rgb),z))==pair['wide_hash']
                  and pair['wide']['focal']==WINDOW.FOCAL,'changed optics')
            rows[name] = dict(seed=seed,digest=pair['wide_hash'],action=pair['wide']['action'],
                              reason=pair['wide']['reason'],matched=audit[name]['binding']['matched'],
                              rgb=sha256(np.ascontiguousarray(rgb)).hexdigest(),
                              depth=sha256(np.ascontiguousarray(z)).hexdigest())
    table = compare(plan,read(OUT/'observations.json'),live)
    emit(OUT/'scores.json',table)
    report = dict(summary(table),scores=sha(OUT/'scores.json'),lock=pin)
    emit(OUT/'summary.json',report)
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        measure()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score PIN')
        score(sys.argv[2])
