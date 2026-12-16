"""Offline paired channel attribution. Synthetic probes cannot be used for observation or control."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import phase4_hold_drift as parent
from phase4_hold_drift import ROOT,live,tracking,read,sha,emit,audit,channel,check,NEAR

ID = 'phase4_hold_channels_v1'
OUT = live.DATA/ID
HOME = live.HOME/parent.ID
PIN = 'beb88f7bd89fe160d27547696a106d15320c751cd9be321771a71b7134d32e79'
MODES = ('confirm','current','current_rgb','current_depth','changed_area','other_area')


def registration():
    plan = parent.registration()
    report = read(HOME/'summary.json')
    check(sha(HOME/'summary.json')==PIN==sha(parent.OUT/'summary.json')
          and report['scores']==sha(HOME/'scores.json') and report['lock']==sha(HOME/'lock.json')
          and read(HOME/'lock.json')['start']==sha(HOME/'start.json')
          and all(sha(parent.OUT/k)==v for k,v in read(HOME/'lock.json')['files'].items())
          and plan==read(HOME/'start.json') and report['near']['disagree']==64,'different controls')
    paths = [Path(__file__),Path(parent.__file__),
             *(HOME/k for k in ('summary.json','scores.json','start.json','lock.json'))]
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(id=ID,prior=PIN,slots=live.SLOTS,modes=list(MODES),near=list(NEAR),sources=plan['sources'],
                design='Offline attribution only, no real exposures, qualification, time credit or action. '
                       'Use each native 5 mm confirm image as the distant control paired with each '
                       'of its four native near exposures, unchanged original arrival as reference. '
                       'Evaluate both unchanged frames and four synthetic interventions using the same '
                       'frozen reader. Replace either RGB alone, depth including validity alone, both '
                       'inside, or both outside the absolute depth change >3 mm or changed validity mask. '
                       'No interpolation or extra inputs. These composites can be physically inconsistent. '
                       'Never classify them as an action, recovery or independent case.',
                gates='Check both original frames for every pair against the sealed measurements and '
                      'all raw coordinates. Report every row of column 14, common visibility, accepted '
                      'tracks and separation above 4 px. Compare single-image positions to both real '
                      'controls by Euclidean distance. For each pair of complementary interventions '
                      'report how often each was closer to the actual near estimate, including ties '
                      'and missing. No accuracy or safety inference from closeness to a prediction.')


def probes(confirm,now):
    a,b = confirm
    x,y = now
    check(a.shape==x.shape==(*b.shape,3) and b.shape==y.shape and b.ndim==2
          and a.dtype==x.dtype==np.uint8 and b.dtype==y.dtype==np.float32
          and all(np.isfinite(z).all() and z.min()>=0. and z.max()<.30 for z in (b,y)),'invalid crops')
    changed = ((b>0.)!=(y>0.))|(np.abs(y-b)>.003)
    def swap(mask):
        return np.where(mask[...,None],x,a),np.where(mask,y,b)
    return (confirm,now,(x,b),(a,y),swap(changed),swap(~changed)),int(changed.sum())


def inputs(name,batch):
    frames = audit.images(live,name,batch)
    crop = lambda key:tracking.visibility.packet(frames[key],audit.LENS,False)[0]
    return crop('arrival'),{t:probes(crop('confirm'),crop(t)) for t in NEAR}


def acquire():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    files = {}
    batch = read(live.OUT/'registration.json')
    with channel(tracking.color.base.ADAPTER.v.optical.PY,parent.WORKER) as ask:
        for name in live.SLOTS:
            arrival,series = inputs(name,batch)
            first = ask(audit.host.K[2],[arrival,arrival])
            rows = {}
            for tag,(pairs,area) in series.items():
                events = {}
                for mode,pixels in zip(MODES,pairs,strict=True):
                    result = ask(audit.host.K[2],[arrival,pixels])
                    events[mode] = dict(result,digest=audit.optics.fingerprint(pixels))
                rows[tag] = dict(changed=area,events=events)
            path = OUT/(name+'.json')
            emit(path,dict(arrival=first,digest=audit.optics.fingerprint(arrival),rows=rows))
            files[path.name] = sha(path)
    check(registration()==plan,'changed evidence')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def compare(item,far,near,j):
    def uv(p,key='current'):
        q = p[key][j][2]
        if q is None:
            return None
        v = np.asarray(q,float)
        check(v.shape==(2,) and np.isfinite(v).all(),'invalid prediction')
        return v
    peak = uv(item)
    def distance(point):
        if point is None or peak is None:
            return None
        return float(np.linalg.norm(point-peak))
    return dict(common=item['common'][j][2],accepted=item['accepted'][j][2],near=distance(uv(near)),
                far=distance(uv(far)),separation=distance(uv(item,'track')))


def score_one(name,batch):
    raw = read(OUT/(name+'.json'))
    old = read(parent.OUT/(name+'.json'))
    arrival,series = inputs(name,batch)
    check(raw['arrival']=={k:old['arrival'][k] for k in ('measurement','flow')}
          and raw['digest']==audit.optics.fingerprint(arrival) and list(raw['rows'])==list(NEAR),
          'changed origin or stops')
    result = {}
    for tag,(pairs,area) in series.items():
        rec = raw['rows'][tag]
        events = rec['events']
        check(list(events)==list(MODES) and rec['changed']==area,'changed intervention')
        for mode,pixels in zip(MODES,pairs,strict=True):
            item = events[mode]
            check(item['digest']==audit.optics.fingerprint(pixels),'wrong probe')
            if mode in MODES[:2]:
                source = old[tag if mode=='current' else 'confirm']
                check(item['digest']==source['meta']['digest']
                      and all(item[k]==source[k] for k in ('measurement','flow')),'control mismatch')
        points = {m:e['flow']['pixels'] for m,e in events.items()}
        rows = {m:[compare(p,points['confirm'],points['current'],j) for j in range(4)]
                for m,p in points.items()}
        result[tag] = dict(changed=area,rows=rows)
    return result


def summarize(scores):
    check(list(scores)==live.SLOTS and all(list(s)==list(NEAR) for s in scores.values()),'missing trial')
    records = [r for trial in scores.values() for r in trial.values()]
    check(all(list(r['rows'])==list(MODES) and 0<=r['changed']<=512**2
              and all(len(p)==4 for p in r['rows'].values()) for r in records),'bad probes')
    rows = {m:[q for r in records for q in r['rows'][m]] for m in MODES}
    def describe(group):
        values = {}
        for k in ('near','far','separation'):
            measured = [v[k] for v in group if v[k] is not None]
            check(all(np.isfinite(x) and x>=0 for x in measured),'bad distance')
            values[k] = dict(n=len(measured),median=float(np.median(measured)) if measured else None)
        return dict(values,common=sum(v['common'] for v in group),accepted=sum(v['accepted'] for v in group),
                    disagree=sum(v['separation'] is not None and v['separation']>4. for v in group))
    def closer(a,b):
        counts = {a:0,b:0,'tie':0,'missing':0}
        for left,right in zip(rows[a],rows[b],strict=True):
            x,y = left['near'],right['near']
            counts['missing' if None in (x,y) else a if x<y else b if y<x else 'tie'] += 1
        return counts
    groups = {m:describe(v) for m,v in rows.items()}
    check(groups['current']['disagree']==groups['current']['common']==64
          and groups['confirm']['disagree']==0,'different controls')
    return dict(modes=groups,channels=closer(*MODES[2:4]),area=closer(*MODES[4:]),pairs=len(records),
                changed_pixels=[min(r['changed'] for r in records),max(r['changed'] for r in records)],
                authority=False,qualification=False,online=False,new_families=0,synthetic=True)


def score(pin):
    lock = read(OUT/'lock.json')
    check(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
          and registration()==read(OUT/'start.json') and list(lock['files'])==[n+'.json' for n in live.SLOTS]
          and all(sha(OUT/k)==v for k,v in lock['files'].items()),'invalid lock')
    batch = read(live.OUT/'registration.json')
    scores = {n:score_one(n,batch) for n in live.SLOTS}
    stats = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats['channels'],stats['area'],stats['changed_pixels'],flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
