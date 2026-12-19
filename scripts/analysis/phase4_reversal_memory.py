"""Does the previous right-hand excursion change width at one endpoint? Mechanics only."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn','build')]
import phase4_outward_contact as prior
from phase4_outward_contact import HOME,ROOT,DATA,ARMS,INDEX,lab,SLOTS,read,sha,emit,check,lock
import phase4_pull_cadence as material

ID = 'phase4_reversal_memory_v1'
OUT = DATA/ID
PAIRED = 'phase4_direction_pair_v1'
PAIR_PIN = 'ed2ef4ff37b9c8e7443c528a2d5ed88b71378546f280426d44f4383526190064'
HIGH,LOW = 'phase4_direction_high_v1','phase4_direction_low_v1'
PINS = {HIGH:'3f4d7b335ce2d9e0f33eb30fea438336780af030757161e9d8749d757946d92c',
        LOW:'0be86177299cd243896838e7148c5e2243d35a6f5bc6f4de95d80ad80d3d82e7',prior.PARENT:prior.PIN}
PEAKS = (3,4,5)
SIGNS = ('out','in')


def order(peak,direction):
    """Units are 0.05 mm inward. Fixed endpoint +0.10 mm and matched total duration."""
    check(peak in PEAKS and direction in SIGNS,'unregistered excursion')
    sign = 1 if direction=='in' else -1
    ramp = [sign]*peak+[0]*(6-peak)
    approach = ([1]*(peak-2)+[0]*(6-peak)+[1]*4 if direction=='out'
                else [0]*4+[-1]*(peak-2)+[0]*(6-peak))
    path = ramp+approach
    check(len(path)==14 and sum(path)==2 and sum(map(abs,path))<=12 and
          max(abs(np.cumsum(path)))<=5,'excessive excursion')
    return path


def plan():
    q = HOME/PAIRED
    check(sha(q/'summary.json')==PAIR_PIN==sha(DATA/PAIRED/'summary.json')
          and read(q/'summary.json')['scores']==sha(q/'scores.json')
          and read(q/'summary.json')['matched']==4 and not read(q/'summary.json')['contrasts'],
          'changed paired evidence')
    for name,pin in PINS.items():
        src = HOME/name/'field'
        summary = read(src/'summary.json')
        check(sha(src/'summary.json')==pin==sha(DATA/name/'field/summary.json')
              and summary['scores']==sha(src/'scores.json')==sha(DATA/name/'field/scores.json')
              and summary['physical']==sha(src.parent/'lock.json')==sha(DATA/name/'lock.json'),
              'unsealed previous trajectory')
    files = [Path(__file__),Path(prior.__file__),Path(lab.__file__),Path(material.__file__),lab.LUA,
             Path(lab.policy.__file__),Path(lab.policy.geometry.__file__),Path(lab.specimen.__file__)]
    return dict(id=ID,paired=PAIR_PIN,controls=PINS,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        physical=lab.PHYSICS,slots=SLOTS,orders={d+str(k):order(k,d) for k in PEAKS for d in SIGNS},
        design='Mechanics screening after the paired histories did not cross the band. Reproduce all '
        '12 measured histories from the second park including the original contact refusal. '
        'Cross three right excursions of 0.15, 0.20, 0.25 mm both ways with a single inward 0.10 mm '
        'endpoint, two ticks per command, all original grasp stops. No optics or control use. '
        'Check 382 and 383 against both the parked and loaded reference. Preselect the smallest '
        'amplitude with four complete pairs, at least one persistent full-width class crossing and '
        'a quiet return from the inward side. Count the distinct mechanical origins. Replays do '
        'not authorize actions and cannot count as new visual trials.')


def origin(w):
    return sha256(w.x[INDEX-1:INDEX+1].tobytes()+w.start.tobytes()).hexdigest()


def profile(w,path):
    mm = np.r_[0.,np.repeat(.05*np.cumsum(path),2),.10]
    poses = np.repeat(w.start[None],30,axis=0)
    poses[:,1,:,3] -= .001*mm[:,None]*w.u
    records = []
    for row,xyz in w.simulate(poses):
        records.append(dict(row,goal_mm=mm[row['step']-1],park=material.spans(w.x[INDEX],xyz),
                            loaded=material.spans(w.x[143],xyz)))
    return records


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    runtime = lab.LuaRuntime()
    rows = {}
    references = {k:read(HOME/k/'field/scores.json') for k in PINS}
    for name in SLOTS:
        histories = {k:lab.Replay(k+'/'+name,runtime) for k in PINS}
        w = histories[HIGH]
        item = rows[name] = dict(origin=origin(w),checks={},profiles={})
        for k,v in histories.items():
            check(origin(v)==origin(w) and np.array_equal(w.x[:353],v.x[:353])
                  and np.array_equal(w.tcp[:353],v.tcp[:353]),'different second return')
            proof = prior.evaluate(v,v.tcp[353:],references[k][name]['field']['deep_trace'])
            f = material.spans(v.x[INDEX],v.x[-1])
            item['checks'][k] = dict(error_mm=proof['max_node_mm'],steps=len(proof['trace']),
                alarms=proof['trace'][-1]['alarms'],last=f)
        for label,path in cfg['orders'].items():
            item['profiles'][label] = profile(w,path)
        print(name,flush=True)
    check(cfg==plan(),'changed study')
    emit(OUT/'traces.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def measure(items,path):
    n = len(items)
    expected = np.r_[0.,np.repeat(.05*np.cumsum(path),2),.10]
    check(1<=n<=30 and (items[-1]['alarms'] or n==30) and
          all(x['step']==i+1 and abs(x['goal_mm']-expected[i])<1.e-12 and
              (not x['alarms'] or i==n-1) for i,x in enumerate(items)),'changed path or delayed alarm')
    result = dict(steps=n,alarms=items[-1]['alarms'],
        minimum_deep=[min(z[a]['deep'] for z in items) for a in ARMS],
        minimum_kept=[min(len(z[a]['retained']) for z in items) for a in ARMS],
        max_slip_mm=max(z[a]['drift_mm'] for z in items for a in ARMS),
        frames={str(353+i):{k:items[i-1][k] for k in ('park','loaded','goal_mm')}
                for i in (13,21,29,30) if i<=n})
    return result


def summarize(rows):
    check(list(rows)==SLOTS and all(list(r['checks'])==list(PINS) and
          all(x['error_mm']<1.e-6 for x in r['checks'].values()) and
          set(r['profiles'])=={d+str(k) for k in PEAKS for d in SIGNS} for r in rows.values()),
          'incomplete source reconstruction')
    by_peak = {}
    first = None
    for k in PEAKS:
        pairs = {}
        for name,r in rows.items():
            outward,inward = (r['profiles'][d+str(k)] for d in SIGNS)
            for p in (outward,inward):
                check(p['alarms'] or p['steps']==30 and min(p['minimum_deep'])>=2
                      and min(p['minimum_kept'])>=3 and p['max_slip_mm']<.15 and
                      all(abs(p['frames'][t]['goal_mm']-.1)<1.e-12 for t in ('382','383')),
                      'unsafe or incomplete pair')
            if outward['alarms'] or inward['alarms']:
                continue
            def labels(p):
                vals = [p['frames'][t]['park']['full'] for t in ('382','383')]
                for x in vals:
                    check(x['action']==('dispersion' if x['mad']>.15 else 'would_pull' if x['mm']>.12
                          else 'overstretch_veto' if x['mm']<-.12 else 'in_band'),'changed band')
                return [x['action'] for x in vals]
            crossing = labels(outward)==['would_pull']*2 and labels(inward)==['in_band']*2
            pairs[name] = dict(out=labels(outward),inward=labels(inward),crossing=crossing)
        crossed = [n for n,v in pairs.items() if v['crossing']]
        by_peak[str(k)] = dict(pairs=pairs,complete=len(pairs),crossed=crossed,
                               distinct=len({rows[n]['origin'] for n in crossed}))
        if len(pairs)==4 and crossed and first is None:
            first = k
    return dict(by_peak=by_peak,selected=first,origins=len({r['origin'] for r in rows.values()}),
         simulations=24,reproduced=12,authority=False,qualification=False,new_trajectories=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed study')
    rows = {}
    orders = plan()['orders']
    for n,r in read(OUT/'traces.json').items():
        rows[n] = dict(r,profiles={m:measure(items,orders[m]) for m,items in r['profiles'].items()})
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('selected',report['selected'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected lock')
        score(sys.argv[2])
