"""Validate 3-D plateau motion, physical diversity and the unchanged native fixture."""
from pathlib import Path
import argparse
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_shear_probe as live
from run_phase4_shear_probe import read,sha,check,dev,old,ARMS

audit,blind,put = old.audit,old.blind,old.put
NAMES = old.physical.NAMES


def prior_clouds(training,evaluation):
    paths = [training/'train-audit',training/'calibration-audit',evaluation/'audit']
    expected = {**read(dev.MODEL)['audits'],'evaluation':read(live.SUMMARY)['scoring']}
    history = []
    for directory,(split,h) in zip(paths,expected.items(),strict=True):
        file = directory/'audit.json'
        check(sha(file)==h,'changed earlier measurement')
        doc = read(file)
        check(doc['physical_coverage'] and doc['split']==split,'ineligible source')
        for name,grade in doc['files'].items():
            path = directory/(name+'.json')
            points = directory/(name+'.npy')
            check(sha(path)==grade and sha(points)==read(path)['clouds'],'measurement drift')
            history.append(np.load(points,allow_pickle=False))
    check(len(history)==96,'missing earlier groups')
    return history


def measured(tcp,u,v,job):
    check(tcp.shape==(672,2,3,4) and np.isfinite(tcp).all() and
          np.allclose(np.stack([u,v])@np.stack([u,v]).T,np.eye(2),atol=1e-7,rtol=0),'bad axes')
    plateaus = [1,3,5,7]
    result = {}
    for i,(arm,sign) in enumerate(audit.score.cut.SIDES.items()):
        pull = job['actual_um'][arm]
        along = job['along_um'][arm]
        check(arm==ARMS[i] and along==(6 if pull%2 else -6),'changed shear command')
        motion = (tcp[:,i,:,3]-tcp[1,i,:,3])*1e6
        normal = np.linspace(0.,pull-50,4)
        shear = np.linspace(0.,along,4)
        expected = -sign*np.outer(normal,u)+np.outer(shear,v)
        observed = motion[plateaus]
        error = float(np.linalg.norm(observed-expected,axis=1).max())
        drift = float(np.linalg.norm(motion[7:]-motion[7],axis=1).max())
        result[arm] = dict(normal_um=(50-sign*observed@u).tolist(),along_um=(observed@v).tolist(),
                           max_error_um=error,postload_drift_um=drift,passed=error<=2 and drift<=2)
    return result


def inspect(d,plan,pred,fk):
    rows,views,clouds = [],[],[]
    names = list(plan['probes'])
    check(list(pred)==names and all(list(row)==blind.SHOTS for row in pred.values()),'missing native shots')
    for name in names:
        job = plan['probes'][name]
        folder = d/name
        row = audit.score.inspect(folder,plan,pred[name],fk)
        check(row['outcome']=='completed','incomplete recording')
        report = read(folder/'result.json')
        check(report['along_um']==job['along_um'] and report['actual_command_um']==job['actual_um'],
              'wrong commands')
        dev.verify_episode(folder,row,fk)
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            row['plateaus'] = measured(z['tcp'],z['u'],z['v'],job)
            clouds.append(z['nodes'][127])
        row['loads_ok'] = all(m['passed'] for m in row['plateaus'].values())
        row['band_m'] = job['band']
        rows.append(row)
        views.append(read(folder/'run.json')['captures'])
    pairs,points = [],[]
    for band in plan['acquisition']['bands_m']:
        ix = [i for i,r in enumerate(rows) if r['band_m']==band]
        check(len(ix) in (1,2),'invalid contrast size')
        points.append(clouds[ix[0]])
        if len(ix)==2:
            check(np.array_equal(*[clouds[k] for k in ix]),'pair loading differs')
            pairs.append(audit.contrast([rows[k] for k in ix],[views[k] for k in ix]))
    for row in rows:
        row.pop('blade_commands')
    return rows,pairs,np.stack(points)


def grade(a,plan):
    root,out = a.root,a.out
    info = read(out/'start.json')
    lock = read(out/'lock.json')
    check(lock['start']==sha(out/'start.json') and info['plan']==sha(root/'plan.json')
          and info['finish']==sha(root/'finish.json') and info['observers']==blind.source_pins()
          and info['codec']==sha(Path(live.codec.__file__)) and info['source']==sha(Path(old.physical.__file__))
          and list(lock['files'])==NAMES,'prediction lock drift')
    for n,h in lock['files'].items():
        f = out/(n+'.json')
        check(sha(f)==h and info['sensors'][n]=={case+'/'+k:q['sha256']
              for case,item in read(f).items() for k,q in item.items()},'changed predictions')
    history = prior_clouds(a.training,a.evaluation)
    previous,groups = info['plan'],[]
    fk = audit.score.reference_model()
    for i,n in enumerate(NAMES):
        d = root/n
        source = read(d/'acquired.json')
        batch = live.family(a.build,a.height,i)
        check(read(d/'registration.json')==batch and source['previous']==previous and source['complete']
              and source['family']==i and all(sha(d/k)==h for k,h in source['files'].items()),
              'changed source')
        previous = sha(d/'acquired.json')
        pred = read(out/(n+'.json'))
        rows,pairs,points = inspect(d,batch,pred,fk)
        distances = [audit.separation(x,[y[j] for y in history]) for j,x in enumerate(points)]
        history.append(points)
        ok = (min(distances)>=.001 and len(pairs)==4 and all(t['matched'] for t in pairs)
              and all(r['loads_ok'] and all(q['correct'] and q['ms']<=200 and
                 pred[r['name']][q['key']]['optical']['bound'] for q in r['reviews']) for r in rows))
        groups.append(dict(family=i,acquired=previous,prediction=lock['files'][n],episodes=rows,pairs=pairs,
                           min_node_separation_mm=distances,passed=ok))
        print('verified',i,ok,flush=True)
    check(read(root/'finish.json')==dict(plan=info['plan'],chain=previous),'chain drift')
    put(out/'summary.json',dict(plan=info['plan'],stage=plan['spec']['id'],groups=groups,
        source=sha(Path(__file__)),lock=sha(out/'lock.json'),passed=all(r['passed'] for r in groups),
        qualification=False,online=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    for k in ('build','height','training','evaluation','root','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a = p.parse_args()
    plan = live.register(a.build,a.height)
    check(plan==read(a.root/'plan.json'),'changed acquisition setup')
    if a.stage=='predict':
        old.physical.predict(a.root,a.out)
    else:
        grade(a,plan)
