"""Seal all fixture observations first. Then replay the timed approach independently."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_stroke_clock as fixture
from run_phase4_stroke_clock import codec,second,blind,check,read,put,sha

audit = second.audit
NAMES = [f'family_{i:03d}' for i in range(4)]


def inspect_motion(d,expected,fk):
    check(sha(d/'result.json')==expected,'unverified motion')
    r = read(d/'result.json')
    check(sha(d/'support.npz')==r['support_sha256'] and sha(d/'run.json')==r['run_sha256'],
          'support or shutter changed')
    with np.load(d/'support.npz',allow_pickle=False) as z:
        g,v = z['nodes'],z['v']
    check(g.shape==(672,14,24,3) and r['protocol']['max_advance_mm'][2]==2.
          and r['protocol']['aim_before_diagonal_mm']==.1,'wrong geometry')
    points = .5*(g[:,6,11]+g[:,7,12])-.0001*v
    start = points[444]-.002*v
    q0,q1 = (np.array(r['moves'][j]['q']) for j in (9,10))
    norm = np.linalg.norm
    trace,rec = r['tracking'],r['refresh']
    check(norm(fk.pose(q0)[:,3]-start)<=1e-6 and norm(points[444]-rec['original'])<1e-12
          and r['third_advance']==dict(before=473,q=q1.tolist(),ticks=5)
          and len(rec['samples'])==3 and trace[478]['closures']==3
          and all(t['closures']==2 for t in trace[444:478]),'third command drift')
    goal = points[444]
    errors,changes = [],[]
    for i in range(444,478):
        gap = norm(points[i]-goal)
        check(gap<.00005,'expired target')
        errors.append(gap*1e6)
        if i in (462,467,472):
            row = rec['samples'][(i-462)//5]
            candidate = goal+(points[i]-goal)/max(gap/.0000125,1.)
            step = candidate-start
            new = start+step/max(1.,norm(step)/.002)
            delta = norm(new-goal)
            check(row['steps']==i+1 and row['stamp']==trace[i]['time_s']
                  and np.allclose(q0,row['q'],atol=1e-6,rtol=0) and row['q']==rec['samples'][0]['q']
                  and norm(points[i]-row['observed'])<1e-12
                  and norm(new-row['corrected'])<1e-12 and (new-start)@v>0
                  and delta<=.0000125+1e-12 and norm(new-start)<=.002+1e-12
                  and np.allclose([gap*1e6,delta*1e6,norm(new-start)*1e3],
                                  [row[k] for k in ('pre_um','adjust_um','step_mm')],rtol=0,atol=1e-8),
                  'observation, step or measurement drift')
            changes.append(float(delta*1e6))
            goal = new
    shot = read(d/'run.json')['captures']['006_work']
    with np.load(d/'scoring/006_work.npz',allow_pickle=False) as z:
        tip = z['tcp'][:,3]
        check(np.allclose(z['q'],q1,atol=1e-6,rtol=0),'pre-close command mismatch')
    check(shot['stamp']==trace[477]['time_s'] and norm(fk.pose(q1)[:,3]-goal)<=1e-6
          and norm(goal-rec['corrected'])<=1e-12 and norm(tip-goal)<.00005
          and norm(tip-points[477])<.00005,'stale or misaligned tip')
    return dict(original_um=float(norm(points[477]-points[444])*1e6),max_gap_um=float(max(errors)),
                adjustment_um=changes,travel_mm=float(norm(goal-start)*1000),
                residual_um=float(errors[-1]),tip_error_um=float(norm(tip-points[477])*1e6))


def predict(root,out):
    check((root/'finish.json').is_file(),'collection not sealed')
    out.mkdir(exist_ok=False)
    manifests = {n:blind.sensor_manifest(root/n) for n in NAMES}
    check(len({h for row in manifests.values() for h in row.values()})==320,'duplicate exposure')
    put(out/'start.json',dict(plan=sha(root/'plan.json'),finish=sha(root/'finish.json'),
                              sensors=manifests,source=sha(Path(__file__)),codec=sha(Path(codec.__file__)),
                              observers=blind.source_pins()))
    files = {}
    with patch.object(blind,'exposure',codec.exposure),blind.ipc.channel() as cam:
        for n in NAMES:
            result = blind.family(cam,root/n,manifests[n])
            put(out/(n+'.json'),result)
            files[n] = sha(out/(n+'.json'))
            print('bound',n,flush=True)
    put(out/'lock.json',dict(start=sha(out/'start.json'),files=files))


def score(root,out,build,height):
    lock,info = read(out/'lock.json'),read(out/'start.json')
    check(lock['start']==sha(out/'start.json') and list(lock['files'])==NAMES
          and info['source']==sha(Path(__file__)) and info['codec']==sha(Path(codec.__file__))
          and info['plan']==sha(root/'plan.json') and info['finish']==sha(root/'finish.json')
          and info['observers']==blind.source_pins()
          and read(root/'plan.json')==fixture.register(build,height),'changed schedule')
    for name,h in lock['files'].items():
        file = out/(name+'.json')
        check(sha(file)==h,'changed prediction')
        review = read(file)
        check(list(review)==blind.NAMES and all(list(r)==blind.SHOTS for r in review.values())
              and info['sensors'][name]=={s+'/'+k:x['sha256'] for s,r in review.items() for k,x in r.items()},
              'prediction mismatch')
    previous = info['plan']
    fk = audit.score.reference_model()
    groups = []
    for i,n in enumerate(NAMES):
        d = root/n
        plan = fixture.family(build,height,i)
        source = read(d/'acquired.json')
        check(source['family']==i and source['complete'] and source['previous']==previous
              and read(d/'registration.json')==plan and all(sha(d/k)==h for k,h in source['files'].items()),
              'changed capture or schedule')
        previous = sha(d/'acquired.json')
        pred = read(out/(n+'.json'))
        rows,views = [],[]
        for k in blind.NAMES:
            row = audit.score.inspect(d/k,plan,pred[k],fk)
            check(row['outcome']=='completed','missing probe')
            row['stroke'] = inspect_motion(d/k,row['result_sha256'],fk)
            with np.load(d/k/'support.npz',allow_pickle=False) as z:
                row['plateaus'] = audit.measured(z['tcp'],z['u'],plan['probes'][k]['actual_um'])
            row['passed'] = all(a['passed'] for a in row['plateaus'].values()) and all(
                q['correct'] and q['ms']<=200 and pred[k][q['key']]['optical']['bound'] for q in row['reviews'])
            rows.append(row)
            views.append(read(d/k/'run.json')['captures'])
        pairs = [audit.contrast(rows[j:j+2],views[j:j+2]) for j in (0,2,4,6)]
        for r in rows:
            r.pop('blade_commands')
        groups.append(dict(family=i,acquired=previous,prediction=lock['files'][n],episodes=rows,
                           pairs=pairs,passed=all(t['passed'] for t in rows) and all(t['matched'] for t in pairs)))
        print('verified',n,groups[-1]['passed'],flush=True)
    check(read(root/'finish.json')==dict(plan=info['plan'],chain=previous),'chain mismatch')
    put(out/'summary.json',dict(stage=read(fixture.SPEC)['id'],plan=info['plan'],lock=sha(out/'lock.json'),
        source=sha(Path(__file__)),groups=groups,passed=all(g['passed'] for g in groups),
        qualification=False,online=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    for opt in ('root','out','build','height'):
        p.add_argument('--'+opt,type=Path,required=True)
    a = p.parse_args()
    if a.stage=='predict':
        check(read(a.root/'plan.json')==fixture.register(a.build,a.height),'acquisition drift')
        predict(a.root,a.out)
    else:
        score(a.root,a.out,a.build,a.height)
