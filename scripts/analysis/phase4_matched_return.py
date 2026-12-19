"""Isolate the effect of approach history on support at identical prescribed grasper poses."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

import phase4_stage_contact_screen as screen
from phase4_stage_contact_screen import ROOT,HOME,DATA,lab,read,emit,check,sha,ARMS,SLOTS,spans

ID = 'phase4_matched_return_v1'
OUT = DATA/ID
SOURCE = 'phase4_bank_stress_v1'
PARENT = 'phase4_stage_support_v2'
SPEC = ROOT/'config/task'/(SOURCE+'.json')
BASE = '05838a8f92dd8626368aa9bc93d95d3a840e320e1420faa650af9ef2bf6f302f'
TARGETS = (0,2,4)
PATHS = ('direct','reversed')
HOLDS = (0,4,20)
END = 29


def steps(target,mode):
    """One hold then fourteen updates, two ticks each. Positive is right inward."""
    check(type(target) is int and target in TARGETS and mode in PATHS,'unexpected path')
    if mode=='direct':
        order = [0]*(14-target)+[1]*target
    elif target==2:
        order = [-1]*5+[0]+[1]*3+[0]+[1]*4
    else:
        order = [-1]*5+[0]*(4-target)+[1]*(5+target)
    seq = [0]+np.repeat(np.cumsum(order),2).tolist()+[target]*HOLDS[-1]
    check(len(seq)==END+HOLDS[-1] and seq[END-1]==target and max(abs(np.diff(seq)))<=1,'incorrect terminal pose')
    return seq


def plan():
    p = HOME/PARENT
    f = HOME/SOURCE/'field'
    check(sha(SPEC)=='2d82ef0596063a4860d13214887542f57b14ce8a67aa6559800cd514a1d9b9ef'
          and sha(f/'summary.json')=='f79cd812f56f1843ed9398c0cc29c16eed01210aa72e8a8dc4896edcc1a75921'
          and read(f/'summary.json')['scores']==sha(f/'scores.json')
          and sha(f.parent/'lock.json')==BASE==sha(DATA/SOURCE/'lock.json')
          and sha(p/'summary.json')=='bc35a628c0a06c04d687ff43fa11fd8b30691fc6dfacb507fe4b6588ad0c86bd'
          and read(p/'summary.json')['scores']==sha(p/'scores.json')
          and sha(HOME/'phase4_return_hysteresis_v1/summary.json')==
              '22419ccf69a97415746666d52470911023b5c92c8798b24b2e196ac9530f30ec',
          'unverified parent')
    trigger = read(p/'scores.json')[SOURCE][SLOTS[1]][-1]
    order = read(SPEC)['orders'][1]
    check(trigger['tick']==382 and trigger['tests']['combined'] and not trigger['reference']
          and steps(2,'reversed')[2:END:2]==list(np.cumsum(order)//2)
          and lab.INDEX==352,'different trigger or intervention')
    files = [Path(__file__),Path(screen.__file__),Path(screen.old.previous.__file__),
             Path(lab.__file__),Path(lab.policy.__file__),lab.LUA,SPEC,p/'summary.json',f/'summary.json']
    return dict(id=ID,source=SOURCE,lock=BASE,physics=lab.PHYSICS,slots=list(SLOTS),
        inputs={q.relative_to(ROOT).as_posix():sha(q) for q in files},
        paths={str(t):{k:steps(t,k) for k in PATHS} for t in TARGETS},unit_mm=.05,holds=list(HOLDS),
        design='Exploratory matched mechanics, no optical tuning. Reproduce the archived right-arm '
        'reversal through step 382 with the original measured poses, then simulate four second-park '
        'snapshots with common prescribed poses. Direct motion versus 0.25 mm outward and back, '
        'same time, same final pose, left fixed. Primary pair at 0.10 mm net inward; 0 and 0.20 mm '
        'controls. Compare full material change and original loaded chords immediately, after 4 '
        'and 20 additional stationary ticks. Report distinct starts, signed paired differences and '
        'classification changes. Stop each trace on any native support alarm. No rendering, IK, '
        'collision, autonomous continuation or change to physics or controller.')


def poses(w,target,mode):
    track = steps(target,mode)
    p = np.repeat(w.start[None],len(track),axis=0)
    p[:,1,:,3] -= .00005*np.outer(track,w.u)
    return p


def reproduce(w):
    p = w.tcp[353:382]
    check(len(p)==END and np.allclose(p,poses(w,2,'reversed')[:END],rtol=0.,atol=1.e-5),
          'different recorded intervention')
    error = 0.
    for item,xyz in w.simulate(p):
        j = 352+item['step']
        r = w.record['monitor'][j]
        error = max(error,float(np.linalg.norm(xyz-w.x[j],axis=2).max()*1000.))
        for a in ARMS:
            check(sorted(item[a]['active'])==sorted(c['node'] for c in r['contacts'][a])
                  and item[a]['retained']==sorted(r['health'][a]['retained'])
                  and abs(item[a]['drift_mm']-r['health'][a]['drift_mm'])<1.e-6
                  and not item['alarms'],'different measured contacts')
    change = spans(w.x[352],xyz)['full']['mm']
    recorded = read(HOME/PARENT/'scores.json')[SOURCE][SLOTS[1]][-1]
    check(item['step']==END and error<1.e-6 and abs(change-recorded['actual'])<1.e-6,
          'different measured material')
    return dict(steps=END,error_mm=error,change_mm=change)


def trace(w,p):
    result = []
    for item,x in w.simulate(p):
        result.append(dict(item,change=spans(w.x[352],x),loaded=spans(w.x[143],x)))
    return result


def lock():
    return {k:sha(OUT/(k+'.json')) for k in ('start','traces')}


def predict(pin):
    spec = plan()
    check(sha(OUT/'start.json')==pin and spec==read(OUT/'start.json')
          and not (OUT/'traces.json').exists(),'different plan')
    runtime = lab.LuaRuntime()
    worlds = {n:lab.Replay(SOURCE+'/'+n,runtime) for n in SLOTS}
    control = reproduce(worlds[SLOTS[1]])
    trials = {}
    for n,w in worlds.items():
        key = sha256(w.x[351:353].tobytes()+w.start.tobytes()).hexdigest()
        q = trials[n] = dict(origin=key,profiles={})
        for t in TARGETS:
            a,b = [poses(w,t,k) for k in PATHS]
            check(np.array_equal(a[END-1:],b[END-1:]) and np.array_equal(a[:,0],b[:,0])
                  and np.array_equal(a[END-2-2*t:],b[END-2-2*t:]),'unmatched approach')
            q['profiles'][str(t)] = {k:trace(w,p) for k,p in zip(PATHS,(a,b),strict=True)}
        print(n,flush=True)
    check(plan()==spec,'changed inputs')
    emit(OUT/'traces.json',dict(control=control,trials=trials))
    emit(OUT/'lock.json',lock())
    print('seal',sha(OUT/'lock.json'),flush=True)


def sample(seq):
    check(1<=len(seq)<=END+HOLDS[-1] and (seq[-1]['alarms'] or len(seq)==END+HOLDS[-1]),
          'incomplete simulation')
    result = {}
    for i,x in enumerate(seq,1):
        check(x['step']==i and (not x['alarms'] or i==len(seq)),'continued after alarm')
        if x['alarms']:
            break
        check(not x['torn'] and all(x[a]['deep']>=2 and len(x[a]['retained'])>=3
              and 0.<=x[a]['drift_mm']<.15 for a in ARMS),'unreported alarm')
        if i-END in HOLDS:
            for k in ('change','loaded'):
                screen.old.validate(x[k])
            result[str(i-END)] = {k:x[k] for k in ('change','loaded')}
    return dict(steps=len(seq),alarms=seq[-1]['alarms'],samples=result,
        min_deep=min(x[a]['deep'] for x in seq for a in ARMS),
        max_slip_mm=max(x[a]['drift_mm'] for x in seq for a in ARMS))


def summarize(rows):
    check(list(rows)==list(SLOTS) and all(len(r['origin'])==64 and list(r['profiles'])==list(map(str,TARGETS))
          and all(list(seq)==list(PATHS) for seq in r['profiles'].values()) for r in rows.values()),
          'missing trial')
    profiles = [v for r in rows.values() for entry in r['profiles'].values() for v in entry.values()]
    for v in profiles:
        check(1<=v['steps']<=END+HOLDS[-1] and (v['alarms'] or (v['min_deep']>=2
              and v['max_slip_mm']<.15 and v['steps']==END+HOLDS[-1])) and list(v['samples'])==
              [str(h) for h in HOLDS if END+h<=v['steps']-bool(v['alarms'])],'unverified profile')
    pairs = {}
    for t in TARGETS:
        table = pairs[str(t)] = {}
        for h in map(str,HOLDS):
            values = []
            for r in rows.values():
                a,b = [r['profiles'][str(t)][k]['samples'].get(h) for k in PATHS]
                if a is None or b is None:
                    continue
                for v in (a,b):
                    for key in ('change','loaded'):
                        screen.old.validate(v[key])
                x,y = [v['change']['full'] for v in (a,b)]
                values.append(dict(delta_mm=y['mm']-x['mm'],flip=x['action']!=y['action'],
                    loaded_flip=a['loaded']['full']['action']!=b['loaded']['full']['action']))
            table[h] = dict(n=len(values),delta_mm=[v['delta_mm'] for v in values],
                flips=sum(v['flip'] for v in values),loaded_flips=sum(v['loaded_flip'] for v in values))
    return dict(pairs=pairs,traces=len(profiles),alarmed=sum(bool(v['alarms']) for v in profiles),
        unique_starts=len({v['origin'] for v in rows.values()}),new_trials=0,authority=False,qualification=False)


def score(pin):
    spec = plan()
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock() and spec==read(OUT/'start.json')
          and not (OUT/'scores.json').exists(),'unsealed dynamics')
    data = read(OUT/'traces.json')
    rows = {n:dict(origin=v['origin'],profiles={t:{k:sample(q) for k,q in m.items()}
            for t,m in v['profiles'].items()}) for n,v in data['trials'].items()}
    result = summarize(rows)
    check(plan()==spec and read(OUT/'lock.json')==lock(),'changed traces')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,control=data['control'],lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = p.parse_args()
    if args.start:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif args.predict:
        predict(args.predict)
    else:
        score(args.score)
