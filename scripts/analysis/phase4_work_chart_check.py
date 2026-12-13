"""Check archived stock landmarks without consuming future views or creating motion."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from phase4_work_transfer_v2 import ROOT,read,write,require,sha,old,fresh
import phase4_work_chart as chart

PROOF = ROOT/'validation/task/phase4_work_transfer_v2'
PRIOR = 'bd70de09de508c398b0a81d4739428278034d3bf6ec2055c6e41cc13fa5fbb0a'
EXPOSURES = ('000_work','aux/000_work','aux/002_work','aux/003_work','aux/005_work',
             'aux/006_work','aux/008_work','aux/009_work')


def setup(root):
    report,lock = read(PROOF/'summary.json'),read(PROOF/'lock.json')
    fit = fresh.V1/'fit.json'
    require(sha(PROOF/'summary.json')==PRIOR and report['passed'] and
            sha(PROOF/'lock.json')==report['lock_sha256'] and
            all(sha(PROOF/k)==h for k,h in lock.items()) and
            sha(root/'registration.json')==read(PROOF/'registration.json')['acquisition_sha256']
            and sha(fit)==read(PROOF/'seal.json')['fit_sha256'],'changed historical views')
    files = [Path(__file__),Path(chart.__file__),Path(chart.tip.__file__),Path(chart.tip.first.__file__),
             Path(old.__file__),Path(old.lock.reader.__file__),Path(old.lock.work.__file__),fit]
    return dict(prior=PRIOR,scope='Known 8 transfer slots. Eight closed views per slot, 64 total. '
                'A parked shutter precedes the next REVIEW. Use its image alone. For the four '
                'later pre-opening views require agreement with the preceding first REVIEW. '
                'No motion, certificate or new family. Compare camera-local tip displacement '
                'to the next actually reached preclosure pose. Per slot require all observations, '
                'all correct prefixes, both absolute position and relative displacement p95 <=0.25 mm '
                'and max <=0.40 mm, both material axis errors <=3 degrees, <=200 ms per view.',
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                shutters=list(EXPOSURES))


def predict(root,out):
    config = setup(root)
    out.mkdir(parents=True,exist_ok=False)
    write(out/'registration.json',config)
    history = read(PROOF/'predictions.json')
    offsets = read(fresh.V1/'fit.json')['offsets']
    rows = {}
    for name,frames in history.items():
        sequence = rows[name] = {}
        for j,k in enumerate(EXPOSURES):
            path = root/name/(k+'.npz')
            pin = sha(path)
            require(frames[k]['sha256']==pin,'changed image')
            inputs = old.sensor(path)
            review_key = f'{j:03d}_review' if j%2 else None
            ref = frames[review_key]['result'] if review_key else None
            start = perf_counter_ns()
            observed = chart.observe(*inputs,offsets)
            mark = chart.landmark(observed,ref)
            elapsed = (perf_counter_ns()-start)*1e-6
            sequence[k] = dict(sha256=pin,chart=observed,estimate=mark,ms=elapsed,review=review_key)
    write(out/'predictions.json',rows)
    write(out/'lock.json',{k:sha(out/k) for k in ('registration.json','predictions.json')})


def score(root,out):
    require(read(out/'registration.json')==setup(root)
            and read(out/'lock.json')=={k:sha(out/k) for k in ('registration.json','predictions.json')},
            'prediction changes')
    rows = read(out/'predictions.json')
    report = read(PROOF/'summary.json')
    require(list(rows)==[r['name'] for r in report['slots']] and len(rows)==8,'missing cases')
    scores = {}
    for info in report['slots']:
        name = info['name']
        d = root/name
        require(sha(d/'run.json')==info['run_sha256'] and sha(d/'result.json')==info['result_sha256']
                and list(rows[name])==list(EXPOSURES),'bad sequence')
        log = read(d/'run.json')
        require(sha(d/'support.npz')==read(d/'result.json')['support_sha256'],'bad support')
        with np.load(d/'support.npz',allow_pickle=False) as f:
            axes = np.stack((f['u'],f['v']))
        calls = []
        for j,key in enumerate(EXPOSURES):
            folder = log['aux'] if key.startswith('aux/') else log
            r = rows[name][key]
            cmd = f'{2*(j//2+1):03d}_work'
            pose = folder['captures'][Path(key).name]
            end = log['captures'][cmd]
            require(pose['closed'] and not end['closed'] and pose['stamp']<end['stamp'],'pose mismatch')
            review = log['captures'][f'{2*(j//2)+1:03d}_review']
            require((r['review'] is not None)==(j%2==1) and
                    (review['stamp']<pose['stamp'] if j%2 else pose['stamp']<review['stamp']),
                    'future review leakage')
            _,current,_,_ = old.labels(d,log,key,r['sha256'])
            _,_,_,target = old.labels(d,log,cmd,end['sha256'])
            R,t = np.asarray(pose['cam_R']),np.asarray(pose['cam_t'])
            expected = R.T@(target['tcp'][:,3]-t)
            entry = dict(key=key,ms=r['ms'],seen=r['estimate'] is not None,correct=False)
            calls.append(entry)
            if r['estimate'] is not None:
                e = r['estimate']
                measured = np.array([r['chart'][k] for k in ('u','v')])
                angle = np.degrees(np.arccos(np.clip(np.sum((axes@R)*measured,axis=1),-1.,1.)))
                entry.update(correct=e['prefix']==(0,3,5,7)[j//2],
                             axis_deg=angle.tolist(),point_mm=float(np.linalg.norm(expected-e['point_m'])*1000),
                             delta_mm=float(np.linalg.norm(expected-current-e['displacement_m'])*1000))
        summary = {}
        for k in ('point_mm','delta_mm'):
            vals = [c[k] for c in calls if c['seen']]
            if vals:
                summary[k] = dict(max=max(vals),p95=float(np.percentile(vals,95)))
        passed = all(c['correct'] and c['ms']<=200 and max(c['axis_deg'])<=3 for c in calls)
        passed &= all(s['max']<=.40 and s['p95']<=.25 for s in summary.values())
        scores[name] = dict(calls=calls,summary=summary,passed=passed)
        print(name,passed,sum(c['seen'] for c in calls),summary)
    write(out/'summary.json',dict(lock=sha(out/'lock.json'),slots=scores,passed=all(r['passed'] for r in scores.values()),
                                 online=False,qualified=False,new_families=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    (predict if a.stage=='predict' else score)(a.root,a.out)
