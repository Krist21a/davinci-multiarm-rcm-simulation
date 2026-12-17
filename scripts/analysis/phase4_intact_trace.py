"""Separate depth estimates, mask errors and reference decisions on two P1 cohorts."""
from pathlib import Path
import sys

import numpy as np

import phase4_route_reference as old
from phase4_route_reference import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,original,diag,sensor,WINDOW
import run_phase4_paired_optics as current

ID = 'phase4_intact_trace_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_intact_trace_worker.py'
STUDIES = current.previous,current
PIN = 'bd5b4dae4e79e1c83ed35783fee32813d9f7010873dbc96aa84dda0b8783232d'


def registration():
    files = [Path(__file__),WORKER,Path(old.__file__),Path(original.__file__),original.WORKER,
             current.previous.optics.WORKER,current.vertical.WORKER,Path(diag.__file__)]
    sources = {}
    seeds = []
    for module,pin in zip(STUDIES,(read(current.SPEC)['optics_parent_score'],PIN),strict=True):
        folder = HOME/module.ID
        report = read(folder/'audit/summary.json')
        batch = read(folder/'registration.json')
        check(report['physical']==sha(folder/'lock.json') and sha(folder/'audit/summary.json')==pin
              and report['scores']==sha(folder/'audit/scores.json') and report['lock']==sha(folder/'audit/lock.json')
              and report['pairs']==report['matched']==4 and module.PIN==sha(module.SPEC)
              and read(folder/'lock.json')['registration.json']==sha(folder/'registration.json')
              and batch['binding']['seed_base']==read(module.SPEC)['seed_base'],'wrong series')
        seeds.extend(range(batch['binding']['seed_base'],batch['binding']['seed_base']+4))
        sources.update(batch['acquisition_sources'])
        files.extend([module.SPEC,Path(module.__file__)])
        for key in ('registration','lock','audit/summary','audit/lock','audit/scores'):
            p = folder/(key+'.json')
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'changed evidence')
            files.append(p)
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(seeds==list(range(4241016,4241024)) and all(sha(ROOT/k)==v for k,v in sources.items()),
          'changed sources or stream')
    return dict(id=ID,sources=sources,series=[m.ID for m in STUDIES],seeds=seeds,
                design='Trace eight intact reference frames from the frozen surface and paired-optics '
                       'development protocols. Use the same image, detector and registered tile for '
                       'the comparison before and after depth estimation. Compare to every original '
                       'wide decision after locking the optical trace. Check every centerline sample, '
                       'locate rejected rays in the original sensor, and describe the observed local '
                       'cross and the existing eligibility tests. No new corrections, unnoised frames, '
                       'changed decisions, re-exposure, qualification, motion or authority.')


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for trial in STUDIES:
            rows = records[trial.ID] = {}
            for start in (0,2):
                names = SLOTS[start:start+2]
                frames = [original.pixels(trial,n)[0] for n in names]
                rows.update(zip(names,ask(WINDOW.FOCAL,frames),strict=True))
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def local_evidence(ray,data):
    rgb,z,mask,new = (np.asarray(data[k]) for k in ('rgb','depth','labels','after'))
    check(z.shape==new.shape==mask.shape==(3,3) and rgb.shape==(3,3,3) and np.isfinite(z).all()
          and ray['pixel']==data['pixel'] and ray['label']==mask[1,1] and ray['measured']==new[1,1]
          and not ray['allowed'],'wrong local sample')
    cross = [0,1,1,2],[1,0,2,1]
    centre = z[1,1]
    adjacent = z[cross]
    spread = float(np.ptp(np.r_[centre,adjacent]))
    gates = dict(interior=bool(((z>0)&np.isin(mask,(0,2,3))).all()),zero=bool(mask[1,1]==0),
                 color=bool((rgb[cross]==rgb[1,1]).all()),near=bool(centre<adjacent.min()),span=spread<=.002)
    check(all(gates.values())==(new[1,1]>centre) and 0.<=new[1,1]-centre<=.0005,'unexplained correction')
    return dict(sample=ray['sample'],label=int(mask[1,1]),gates=gates,
                residual_mm=float(1000.*(new[1,1]-ray['expected'])),
                change_mm=float(1000.*(new[1,1]-centre)),spread_mm=spread*1000.,
                neighbour_mm=((adjacent-ray['expected'])*1000.).tolist())


def grade(item):
    a,b = item['before'],item['after']
    first,second = original.sites(a),original.sites(b)
    check(a['offset']==b['offset'] and len(first)==len(second),'moved path')
    changed = 0
    for p,q in zip(first,second,strict=True):
        check(all(p[k]==q[k] for k in ('sample','label','expected','xy','pixel','segment','step'))
              and 0.<=q['measured']-p['measured']<=.0005,'different path or correction')
        changed += int(p['measured']!=q['measured'])
    failed = [local_evidence(q,n) for q,n in
              zip((v for v in second if not v['allowed']),item['neighbours'],strict=True)]
    return dict(before=old.detail(a),after=old.detail(b),failed=failed,changed=changed)


def summarize(scores):
    check(list(scores)==[m.ID for m in STUDIES] and all(list(s)==SLOTS for s in scores.values()),
          'missing frame')
    rows = [r for s in scores.values() for r in s.values()]
    for r in rows:
        a = r['after']
        check(r['live']==a['accepted'] and r['reason']==a['reason'] and r['matched']
              and len(r['failed'])==len(a['failed']) and 0<=r['changed']<=a['rays'],'different decision')
        for f,v in zip(r['failed'],a['failed'],strict=True):
            check(f['sample']==v['sample'] and f['label']==v['label'] and f['residual_mm']==v['difference_mm']
                  and bool(f['change_mm'])==all(f['gates'].values()),'different ray')
    return dict(frames=len(rows),before=sum(r['before']['accepted'] for r in rows),
                after=sum(r['after']['accepted'] for r in rows),failed=sum(len(r['failed']) for r in rows),
                paths=sum(r['after']['rays'] for r in rows),adjusted=sum(r['changed'] for r in rows),
                matched=sum(r['matched'] for r in rows),qualification=False,new_families=0,authority=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'different trace')
    records = read(OUT/'predictions.json')
    scores = {}
    check(list(records)==[m.ID for m in STUDIES],'different series')
    for m in STUDIES:
        slots = scores[m.ID] = {}
        audit = read(HOME/m.ID/'audit/scores.json')
        check(list(records[m.ID])==SLOTS,'different mounts')
        for n,item in records[m.ID].items():
            seed,pair,_ = diag.load(m,n)
            q = audit[n]['binding']
            (rgb,z),_ = original.pixels(m,n)
            check(pair['wide']['action']==q['wide'] and pair['wide']['reason']==q['reason']
                  and pair['wide_hash']==sensor.optics.fingerprint((rgb,z)) and q['wide'] in ('UNCUT','UNKNOWN'),
                  'wrong reference')
            r = grade(item)
            for f in r['failed']:
                x,y = np.array(f['sample'])-np.array([WINDOW.ORIGIN[1],WINDOW.ORIGIN[0]])
                region = np.s_[y-1:y+2,x-1:x+2]
                hits = [a for a in item['neighbours'] if np.array_equal(np.asarray(a['pixel'])+item['after']['offset'],[x,y])]
                check(hits and all(np.array_equal(a['rgb'],rgb[region]) and np.array_equal(a['depth'],z[region])
                                   for a in hits),'unverified neighbourhood')
            slots[n] = dict(r,seed=seed,wide_hash=pair['wide_hash'],live=q['wide']=='UNCUT',
                            reason=q['reason'],matched=q['matched'])
    report = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
