"""Read structural evidence only after the relevant optical prediction lock."""
import argparse
from pathlib import Path
import sys

import numpy as np

from phase4_load_check import measured,score,ROOT
import run_phase4_narrow_development as live

sys.path.insert(0,str(ROOT/'scripts/learn'))
import phase4_narrow_predict as blind
from phase4_narrow_predict import read,sha,check,put,NAMES,SHOTS,cohorts,PIN,PLAN


def pins():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in (
        Path(__file__),Path(score.__file__),Path(score.audit.__file__),
        ROOT/'scripts/analysis/phase4_load_check.py',Path(live.__file__))}


def check_training(pred,i):
    identity = read(pred/'training.json')
    check(identity==dict(schedule=PIN,sources=blind.source_pins(),families=cohorts()['train']),
          'unregistered training observer')
    previous = sha(pred/'training.json')
    for j in identity['families']:
        name = f'family_{j:03d}'
        start = pred/(name+'.start.json')
        lock = pred/(name+'.lock.json')
        file = pred/(name+'.json')
        check(read(lock)==dict(start=sha(start),prediction=sha(file)),'training prediction drift')
        binding = read(start)
        check(binding['previous']==previous and binding['family']==j,'non-contiguous training')
        previous = sha(lock)
        if j==i:
            data = read(file)
            check(list(data)==NAMES and all(list(v)==SHOTS for v in data.values()) and
                  binding['manifest']=={k+'/'+f:x['sha256'] for k,v in data.items() for f,x in v.items()},
                  'missing training views')
            return previous
    raise ValueError('not a training family')


def contrast(rows,views):
    check(len(rows)==len(views)==2,'pair missing')
    a,b = rows
    fk = 1000*float(np.linalg.norm(np.subtract(a['preclose_fk_m'],b['preclose_fk_m'])))
    history = a['through_three_sha256']==b['through_three_sha256'] and a['blade_commands']==b['blade_commands']
    same = all(np.allclose(views[0][k][p],views[1][k][p],atol=1e-7,rtol=0)
               for k in SHOTS for p in ('cam_R','cam_t','focal','stamp'))
    opposite = {a['actual'],b['actual']}=={'FULL','PARTIAL'}
    return dict(history=history,views=same,fk_mm=fk,opposite=opposite,
                matched=history and same and fk<=.15 and opposite)


def separation(points,prior):
    check(points.shape==(14,24,3) and np.isfinite(points).all(),'nonfinite measured cloud')
    return min((1000*float(np.max(np.linalg.norm(points-x,axis=-1))) for x in prior),default=None)


def inspect(raw,pred,build,height,split,i,previous,reg,seal):
    name = f'family_{i:03d}'
    d = raw/split/name
    receipt = read(d/'acquired.json')
    check(receipt['previous']==previous and receipt['family']==i and receipt['split']==split and
          receipt['complete'] and receipt['schedule']==PIN and
          all(sha(d/f)==h for f,h in receipt['files'].items()),'unbound family')
    plan = live.family_plan(build,height,reg,i)
    check(read(d/'registration.json')==plan and plan['split']==split,'changed family plan')
    observations = read(pred/(name+'.json'))
    fk = score.reference_model()
    rows,views,clouds = [],[],[]
    for n in NAMES:
        folder = d/n
        job = plan['probes'][n]
        r = score.inspect(folder,plan,observations[n],fk)
        check(r['outcome']=='completed','invalid acquisition')
        with np.load(folder/'support.npz',allow_pickle=False) as a:
            r['loads'] = measured(a['tcp'],a['u'],job['actual_um'])
            cloud = a['nodes'][127]
        if len(rows)%2:
            check(np.array_equal(cloud,clouds[-1]),'pair preload drift')
        else:
            clouds.append(cloud)
        r.update(index=job['index'],band_m=job['band'],preload_um=list(job['actual_um'].values()))
        # The inherited narrow screen is reported separately from optical
        # availability, physical eligibility, and the new composite gates.
        r['screen'] = r.pop('passed')
        views.append(read(folder/'run.json')['captures'])
        rows.append(r)
    pairs = [contrast(rows[j:j+2],views[j:j+2]) for j in range(0,8,2)]
    for r in rows:
        r.pop('blade_commands')
    summary = dict(family=i,split=split,source_pins=pins(),schedule=sha(PLAN),prediction_lock=seal,
                   acquired=sha(d/'acquired.json'),predictions=sha(pred/(name+'.json')),
                   pairs=pairs,episodes=rows,loads_ok=all(m['passed'] for row in rows for m in row['loads'].values()),
                   support_steps=sum(r['support']['steps'] for r in rows))
    return summary,np.stack(clouds)


def save(out,name,item,clouds):
    with (out/(name+'.npy')).open('xb') as f:
        np.save(f,clouds,allow_pickle=False)
    item['clouds'] = sha(out/(name+'.npy'))
    put(out/(name+'.json'),item)


def verified_family(out,pred,split,i,seal):
    name = f'family_{i:03d}'
    p = out/(name+'.json')
    r = read(p)
    check(r['family']==i and r['prediction_lock']==seal and r['split']==split and r['schedule']==PIN
          and r['source_pins']==pins() and r['clouds']==sha(out/(name+'.npy'))
          and r['predictions']==sha(pred/(name+'.json')),'bad scored family')
    return r


def audit_split(raw,pred,out,build,height,split,prior,model=None):
    # This checks every prediction hash, the exact schedule, all file bindings
    # and the locked model before opening the first evaluation result file.
    blind.verified(pred,split,model)
    lock = sha(pred/'lock.json')
    reg = live.checked(build,height)
    check(sha(PLAN)==PIN,'schedule drift')
    out.mkdir(parents=True,exist_ok=(split=='train'))
    groups = ['train','calibration','evaluation']
    check(len(prior)==groups.index(split),'missing earlier family comparisons')
    history = []
    earlier = {}
    for group,old in zip(groups,prior):
        report = read(old/'audit.json')
        ids = cohorts()[group]
        check(report['split']==group and report['schedule']==PIN and report['physical_coverage']
              and list(report['files'])==[f'family_{i:03d}' for i in ids]
              and report['prior']==earlier,'incomplete predecessor')
        earlier[group] = sha(old/'audit.json')
        for name,h in report['files'].items():
            check(sha(old/(name+'.json'))==h and read(old/(name+'.json'))['clouds']==sha(old/(name+'.npy')),
                  'prior changed')
            history.append(np.load(old/(name+'.npy'),allow_pickle=False))
    previous,files,distances = PIN,{},{}
    ok = True
    for i in cohorts()[split]:
        name = f'family_{i:03d}'
        seal = check_training(pred,i) if split=='train' else lock
        if split=='train' and (out/(name+'.json')).exists():
            item = verified_family(out,pred,split,i,seal)
            check(sha(raw/split/name/'acquired.json')==item['acquired'] and
                  read(raw/split/name/'acquired.json')['previous']==previous,'acquisition changed')
            clouds = np.load(out/(name+'.npy'),allow_pickle=False)
        else:
            item,clouds = inspect(raw,pred,build,height,split,i,previous,reg,seal)
            save(out,name,item,clouds)
        previous = item['acquired']
        distances[name] = [separation(x,[y[j] for y in history]) for j,x in enumerate(clouds)]
        ok &= item['loads_ok'] and all(x is None or x>=.001 for x in distances[name])
        history.append(clouds)
        files[name] = sha(out/(name+'.json'))
        print('audited',i,flush=True)
    counts = {n:[] for n in ('FULL','PARTIAL','matched')}
    for j in range(4):
        items = [read(out/(k+'.json')) for k in files]
        for state in ('FULL','PARTIAL'):
            counts[state].append(sum(r['actual']==state for obj in items for r in obj['episodes'][2*j:2*j+2]))
        counts['matched'].append(sum(obj['pairs'][j]['matched'] for obj in items))
    ok &= all(x==len(files) for k in ('FULL','PARTIAL') for x in counts[k]) and min(counts['matched'])>=2
    put(out/'audit.json',dict(split=split,schedule=PIN,sources=pins(),prior=earlier,lock=lock,files=files,
                              min_node_separation_mm=distances,counts=counts,physical_coverage=ok))
    print('physical coverage',ok,counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('split',choices=('train','calibration','evaluation'))
    for k in ('pred','build','height','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--prior',type=Path,nargs='*',default=[])
    p.add_argument('--model',type=Path)
    a=p.parse_args()
    audit_split(a.raw,a.pred,a.out,a.build,a.height,a.split,a.prior,a.model)
