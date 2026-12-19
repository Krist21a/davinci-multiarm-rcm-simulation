"""Evaluator only. Can ideal inner material motion substitute for the hidden outer patch?"""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
import phase4_left_motion_screen as prior
from phase4_left_motion_screen import (ROOT,HOME,DATA,read,sha,emit,check,lock,base,support,WARN,eye)

ID = 'phase4_right_transfer_v1'
OUT = DATA/ID
PINS = {prior:'03d3e5919f7d781cf5490036fec5a421181b6b892b723cae63c01ef4e8a38f32',
        support:'b09f96048caf6347a392867add9f715ebe8fc3c8540069290ffd2684792916ec'}
COLUMNS = [14,15,16,17,18,22]
METHODS = [str(c) for c in COLUMNS]+['fit17','fit18']
START = support.START
RIGHT = 'psm3'


def plan():
    for m,pin in PINS.items():
        p = HOME/m.ID
        check(sha(p/'summary.json')==pin and read(p/'start.json')==m.plan()
              and read(p/'summary.json')==dict(m.summarize(read(p/'scores.json')),
              scores=sha(p/'scores.json'),lock=sha(p/'lock.json')),'changed source cohort')
    q = HOME/'phase4_ray_parallax_v2/summary.json'
    check(sha(q)=='78831e1be8ec1e788a127250d94d3b8b0445d4a4a288f270493dfb5ebed26060' and read(q)['groups']['away']['right']==0
          and WARN==.075 and START==353,'different sightline or threshold')
    return dict(id=ID,pins={m.ID:p for m,p in PINS.items()},methods=METHODS,parallax=sha(q),warning_mm=WARN,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),Path(prior.__file__),
            Path(support.__file__),Path(base.__file__),Path(eye.__file__))},
        design='Retrospective physical diagnostic only, after the historical camera sweeps and '
          'support alarms. No assumptions of pixel visibility, no controller or optical estimator. '
          'Give each surrogate perfect material correspondences, depth, axes and right TCP pose. '
          'Compare individual columns 14 through 18 to column 22 and two unweighted linear '
          'extrapolations of displacement to 22 from consecutive columns 14..17 or 14..18. '
          'No fitting between histories. Freeze the original 92 history schedules including empty '
          'entries, both second park and adjacent pairs. Separately examine every available full '
          'readback before a stop in the 12 initial relaxation histories, including stationary '
          'controls. No post-alarm samples. Compare direction to right outer and TCP jointly at '
          '0.12 mm. Compare median tangent residual at 0.075 mm to the original outer patch and '
          'all-reference monitor separately. For early warning require two consecutive hits on '
          'the right before a right stop. Count alarms on left-only and stationary controls. '
          'Keep provisional candidates only with both signs, no false positives or misses against '
          'the outer patch, no wrong directions on recovery pairs and no missed observable right '
          'stop or extraneous early warning. Zero-opportunity stops remain failures of availability. '
          'Also report unique mechanical transitions. Never infer a right grasp or compliance from '
          'an inner strain. No claim of independent evidence, slipping labels or visual accuracy.')


def schedule():
    history = read(HOME/prior.ID/'scores.json')
    active = read(HOME/support.ID/'scores.json')
    pairs = {}
    for key,rows in history.items():
        items = pairs[key] = []
        last = None
        for name,row in (rows or {}).items():
            kind,t = row['kind'],row['tick']
            items.append([name,kind,START,t])
            if kind=='recovery':
                if last is not None:
                    items.append([name,'adjacent',last,t])
                last = t
    events = {k:[[str(t),'ramp' if r['active'] else 'stationary',START,t] for t in r['ticks']]
              if r else [] for k,r in active.items()}
    check(len(pairs)==92 and sum(map(len,pairs.values()))==457 and len(events)==12
          and sum(map(len,events.values()))==59,'changed opportunities')
    return dict(history=pairs,events=events)


def extrapolate(delta,last):
    x = np.arange(14,last+1,dtype=float)
    y = delta[:,:len(x)]
    check(last in (17,18) and y.shape==(4,len(x),3) and np.isfinite(y).all(),'unexpected patch')
    w = (x-x.mean())*(22.-x.mean())/np.sum((x-x.mean())**2)+1./len(x)
    return np.einsum('ijk,j->ik',y,w)


def compare(x0,x1,t0,t1,u):
    """Compute motion and tangent-plane displacement from the same two instants."""
    x,y = x0[4:8,COLUMNS],x1[4:8,COLUMNS]
    delta = 1000.*(y-x)
    a,b = t0[1],t1[1]
    tangent = 1000.*((y-b[:,3])@b[:,:3]-(x-a[:,3])@a[:,:3])
    def result(d,t):
        return [float(-np.median(d@u)),float(np.median(np.linalg.norm(t[:,[0,2]],axis=1)))]
    signals = {str(c):result(delta[:,j],tangent[:,j]) for j,c in enumerate(COLUMNS)}
    for last in (17,18):
        signals['fit'+str(last)] = result(extrapolate(delta,last),extrapolate(tangent,last))
    return signals


def evaluate(key,items,reference,early):
    if not items:
        return []
    from hashlib import sha256
    folder,files,d = base.history(key)
    check(all(sha(folder/n)==files[folder.name+'/'+n] for n in ('support.npz','result.json')),
          'changed physics trace')
    monitor = read(folder/'result.json')['monitor']
    with np.load(folder/'support.npz',allow_pickle=False) as data:
        nodes,tcp,u = data['nodes'],data['tcp'],data['u']
    check(len(tcp)==len(nodes)==len(monitor) and abs(np.linalg.norm(u)-1.)<1.e-6,'changed support')
    result = []
    for j,(name,kind,start,end) in enumerate(items):
        a,b = start-1,end-1
        check(352<=a<b<len(nodes) and monitor[b]['health'][RIGHT]['state']=='stable','invalid instant')
        v = compare(nodes[a],nodes[b],tcp[a],tcp[b],u)
        move = float(-1000.*(tcp[b,1,:,3]-tcp[a,1,:,3])@u)
        drift = monitor[b]['health'][RIGHT]['drift_mm']
        if early:
            ref = reference['values'][j+1][RIGHT]
            check(reference['ticks'][j]==end and drift==ref['drift_mm'] and
                  abs(v['22'][1]-ref['patch_mm'])<1.e-9,'unmatched original opportunity')
        else:
            ref = reference[name]['adjacent' if kind=='adjacent' else 'net']
            check(monitor[b]['time_s']==d[name]['stamp'] and abs(move-ref['tcp'][1])<1.e-9
                  and abs(v['22'][0]-ref['outer'][1])<1.e-9,'different right motion')
        digest = sha256(nodes[[a,b]].tobytes()+tcp[[a,b]].tobytes()+u.tobytes()).hexdigest()
        result.append(dict(kind=kind,start=start,end=end,digest=digest,tcp=move,drift=drift,methods=v))
    return result


def rates(records,method):
    signals = [row['methods'][method] for row in records]
    truth = [row['methods']['22'] for row in records]
    def warnings(positive):
        observed = [v[1]>=WARN for v in signals]
        return dict(positive=sum(positive),false=sum(a and not b for a,b in zip(observed,positive,strict=True)),
                    missed=sum(b and not a for a,b in zip(observed,positive,strict=True)))
    a = [eye.direction(row['tcp']) for row in records]
    b = [eye.direction(v[0]) for v in truth]
    estimated = [eye.direction(v[0]) for v in signals]
    correct = sum(i==j==k for i,j,k in zip(a,b,estimated,strict=True))
    return dict(n=len(records),direction=correct,conflicts=sum(i!=j for i,j in zip(a,b,strict=True)),
                patch=warnings([v[1]>=WARN for v in truth]),drift=warnings([r['drift']>=WARN for r in records]),
                p95_mm=np.percentile(np.abs(np.subtract(signals,truth)),95,axis=0).tolist() if signals else None)


def summarize(rows):
    events = read(HOME/support.ID/'scores.json')
    order = schedule()
    check(list(rows)==list(order),'missing population')
    for k,group in order.items():
        check(list(group)==list(rows[k]),'omitted history')
        for key,items in group.items():
            for (_,kind,a,b),r in zip(items,rows[k][key],strict=True):
                check((r['kind'],r['start'],r['end'])==(kind,a,b) and list(r['methods'])==METHODS
                      and len(r['digest'])==64 and np.isfinite([r['drift'],r['tcp']]).all()
                      and all(len(v)==2 and v[1]>=0. and np.isfinite(v).all() for v in r['methods'].values()),
                      'unbound reading')
    flat = [r for group in rows.values() for items in group.values() for r in items]
    unique = {r['digest']:r for r in flat}
    check(all(dict(unique[r['digest']],kind=r['kind'],start=r['start'],end=r['end'])==r for r in flat),
          'inconsistent duplicate')
    recovery = [r for r in flat if r['kind'] in ('recovery','adjacent')]
    early = {k:r for k,r in events.items() if r and RIGHT in r['alarms']}
    reachable = [k for k,r in early.items() if len(r['ticks'])>=2]
    reports = {}
    candidates = []
    for m in METHODS:
        alarms = {}
        for key,frames in rows['events'].items():
            for left,right in zip(frames,frames[1:]):
                if min(left['methods'][m][1],right['methods'][m][1])>=WARN:
                    alarms[key] = events[key]['end']-right['end']
                    break
        hits = {k:v for k,v in alarms.items() if k in early}
        extra = [k for k in alarms if k not in early]
        a,b = rates(flat,m),rates(recovery,m)
        reports[m] = dict(overall=a,unique=rates(list(unique.values()),m),recovery=b,
            ramp=rates([r for r in flat if r['kind']=='ramp'],m),lead_ticks=hits,extra=extra)
        q = a['patch']
        if (m!='22' and 0<q['positive']<a['n'] and q['false']==q['missed']==0
                and b['direction']==b['n'] and reachable and set(hits)==set(reachable) and not extra):
            candidates.append(m)
    return dict(pairs=len(flat),unique=len(unique),recovery=len(recovery),stops=list(early),
        observable=reachable,methods=reports,candidates=candidates,visual_evidence=False,
        authority=False,qualification=False)


def run(args):
    if args==['--schedule']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        emit(OUT/'predictions.json',schedule())
        emit(OUT/'lock.json',lock(OUT))
        print('seal',sha(OUT/'lock.json'),flush=True)
        return
    check(len(args)==2 and args[0]=='--score' and sha(OUT/'lock.json')==args[1]
          and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan()
          and read(OUT/'predictions.json')==schedule() and not (OUT/'scores.json').exists(),
          'changed or completed study')
    rows = {}
    for phase,items in schedule().items():
        source = prior if phase=='history' else support
        ref = read(HOME/source.ID/'scores.json')
        rows[phase] = {key:evaluate(key,values,ref[key],phase=='events') for key,values in items.items()}
    report = summarize(rows)
    check(read(OUT/'start.json')==plan(),'changed analysis')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=args[1],scores=sha(OUT/'scores.json')))
    print({k:v for k,v in report.items() if k!='methods'},flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    run(sys.argv[1:])
