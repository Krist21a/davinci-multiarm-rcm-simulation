"""Mechanical evaluation only. Revisit the same arm offsets in opposite directions."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
import run_phase4_side_return_v1 as exp
import phase4_side_return_audit as audit
import phase4_support_opportunities as reference
from run_phase4_side_return_v1 import DATA,HOME,ROOT,read,emit,sha,check,live,SLOTS
from phase4_side_return_audit import ARMS,material

ID = 'phase4_return_hysteresis_v1'
OUT = DATA/ID
PAIRS = [(354+2*i,378-2*i) for i in range(6)]+[(354,379)]


def plan():
    paths = [Path(__file__),exp.SPEC]+[Path(m.__file__) for m in (exp,live,audit,reference,audit.geometry)]
    check(sha(exp.SPEC)==exp.PIN and reference.THRESHOLD==.075 and list(ARMS)==list(reference.ARMS),
          'changed benchmark')
    return dict(id=ID,source=exp.ID,pairs=[list(v) for v in PAIRS],warning_mm=reference.THRESHOLD,
        slots=list(SLOTS),inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='After primary scoring, pair each inbound pose with the same target on the return '
               'branch, 0 to 0.25 mm at 0.05 mm intervals. Check both tools within 0.02 mm, '
               'two original position tolerances. Compare the additional final hold separately. '
               'Measure the outer patch relative to the tool tangent plane, contact membership, '
               'central and outer width changes, and original reference drift for each side. '
               'Use the existing 0.075 mm research warning for the patch and drift, separately. '
               'Report all paired differences, unique transitions and contacts. Do not equate '
               'contact turnover or shape differences to slip. Never use for control.')


def compare(r,nodes,tcp,a,b):
    i,j = a-1,b-1
    arms = {}
    for index,arm in enumerate(ARMS):
        def ids(t):
            return set(r['tracking'][t][arm]['ids'])
        def tangent(t):
            return reference.relative(nodes[t],tcp[t],index)
        drift = [r['monitor'][t]['health'][arm]['drift_mm'] for t in (i,j)]
        arms[arm] = dict(position_mm=float(1000.*np.linalg.norm(tcp[i,index,:,3]-tcp[j,index,:,3])),
            patch_mm=float(1000.*np.median(np.linalg.norm(tangent(i)-tangent(j),axis=1))),
            lost=sorted(ids(i)-ids(j)),added=sorted(ids(j)-ids(i)),drift_mm=drift)
    def width(c,d):
        return audit.geometry.width(nodes[i],nodes[j],audit.ROWS,c,d)['mm']
    return dict(a=a,b=b,arms=arms,gap_mm=width(11,12),outer_mm=width(1,22),
                transition=sha256(nodes[[i,j]].tobytes()+tcp[[i,j]].tobytes()).hexdigest())


def assess(key,files,row):
    folder = exp.OUT/key
    check(row['verified'] and all(sha(folder/name)==files[key+'/'+name]
          for name in ('support.npz','result.json')),'unverified path')
    r = read(folder/'result.json')
    with np.load(folder/'support.npz',allow_pickle=False) as raw:
        nodes,tcp,u = raw['nodes'],raw['tcp'],raw['u']
    check(len(nodes)==len(tcp)==len(r['tracking'])==len(r['monitor'])==379 and
          row['field']['material']==[material(r,nodes,tcp,u,t) for t in (*live.TICKS[1:],379)],
          'changed terminal observations')
    target = list(live.trajectory(live.ORDERS[SLOTS.index(key)]))
    for i,(a,b) in enumerate(PAIRS):
        travel = [0.,0.] if i in (0,6) else target[i-1][1]
        for t in (a,b):
            live.feedback(tcp[352],u,travel,tcp[t-1])
    return [compare(r,nodes,tcp,a,b) for a,b in PAIRS]


def group(items):
    arms = [v for p in items for v in p['arms'].values()]
    return dict(count=len(items),unique=len({p['transition'] for p in items}),
                max_gap_mm=max(abs(p['gap_mm']) for p in items),
                max_outer_mm=max(abs(p['outer_mm']) for p in items),
                max_pose_mm=max(v['position_mm'] for v in arms),
                max_patch_mm=max(v['patch_mm'] for v in arms),
                max_drift_mm=max(max(v['drift_mm']) for v in arms),
                changed_contacts=sum(bool(v['lost'] or v['added']) for v in arms),
                patch_warnings=sum(v['patch_mm']>reference.THRESHOLD for v in arms),
                drift_warnings=sum(v['drift_mm'][-1]>reference.THRESHOLD for v in arms))


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing histories')
    for records in rows.values():
        check([(v['a'],v['b']) for v in records]==PAIRS and all(list(v['arms'])==list(ARMS)
              and all(0<=s['position_mm']<=.02 and s['patch_mm']>=0 and len(s['drift_mm'])==2
                      and np.isfinite([s['patch_mm'],*s['drift_mm']]).all() for s in v['arms'].values())
              for v in records),'unpaired data')
    return dict(paired=group([p for path in rows.values() for p in path[:-1]]),
        home=group([path[0] for path in rows.values()]),held=group([path[-1] for path in rows.values()]),
        new_trials=0,authority=False,qualification=False)


def score(pin):
    check(read(OUT/'start.json')==plan() and sha(OUT/'start.json')==pin,'changed specification')
    path = HOME/exp.ID
    report = read(path/'field/summary.json')
    parent = sha(path/'field/summary.json')
    check(report['verified']==4 and parent==sha(exp.OUT/'field/summary.json') and
          report['physical']==sha(path/'lock.json')==sha(exp.OUT/'lock.json') and
          report['scores']==sha(path/'field/scores.json'),'unpaired parent')
    files,results = read(path/'lock.json'),read(path/'field/scores.json')
    rows = {key:assess(key,files,results[key]) for key in SLOTS}
    s = summarize(rows)
    check(not (OUT/'scores.json').exists() and read(OUT/'start.json')==plan(),'repeat assessment')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,protocol=pin,parent=parent,scores=sha(OUT/'scores.json')))
    print(s,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --register or --score PROTOCOL')
        score(sys.argv[2])
