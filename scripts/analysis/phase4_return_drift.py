"""Post-hoc paired target motion and error decomposition. No position prediction."""
import argparse
from pathlib import Path
from statistics import median

import numpy as np

import phase4_return_replay as audit
from phase4_return_replay import read,sha,write,require,seq,legacy,projection,reach,capture

SUMMARY = '7ec242ecfc83e2eb8549ae93948caeb6b2c925b241c9ce404eb955b963e1560a'


def difference(a,b):
    return float(np.linalg.norm(np.subtract(a,b)))


def summarize(rows):
    require([(x['slot'],x['station']) for x in rows]==[(slot,k) for slot in seq.SLOTS for k in (3,5,7,9)],
            'missing position')
    for x in rows:
        before = np.add(x['park_to_return'],x['return_to_stage'])
        after = np.sum([x[k] for k in ('fk','optical','solver','return_to_stage')],axis=0)
        require(abs(difference(before,0.)-x['prior_drift_mm'])<1.e-8
                and abs(difference(after,0.)-x['error_mm'])<1.e-8 and 0<x['new_age_s']<x['old_age_s'],
                'inconsistent decomposition')
    stats = {}
    for key in ('prior_drift_mm','return_to_stage','optical','fk','solver','old_age_s','new_age_s'):
        values = [difference(row[key],0.) for row in rows]
        stats[key] = dict(median=median(values),maximum=max(values))
    stats['reduced_drift'] = sum(difference(x['return_to_stage'],0.)<x['prior_drift_mm'] for x in rows)
    return stats


def decompose():
    source = audit.JOINTS/'summary.json'
    s = read(source)
    require(sha(source)==sha(audit.HOME/'reach/summary.json')==SUMMARY and
            sha(audit.JOINTS/'scores.json')==sha(audit.HOME/'reach/scores.json')==s['scores']
            and s['passed'] and audit.verify_both(s['lock'])==s['optical'],'unverified return')
    old = read(reach.HOME/'drift.json')
    require(sha(reach.HOME/'drift.json')==read(capture.SPEC)['drift'],'unverified baseline')
    current = read(audit.JOINTS/'scores.json')['new']
    model,_,plan = reach.constants()
    rows = []
    for i,(prev,now) in enumerate(zip(old['rows'],current,strict=True)):
        j = i%4
        name,index = now['slot'],now['station']
        key = audit.NEW[j]
        park,stage,_ = reach.GROUPS[j]
        require(prev['slot']==name and prev['station']==index and prev['error_mm']==now['previous_mm']
                and now['key']==key and now['ok'],'mixed position')
        original,folder = audit.VIEWS/name,audit.DATA/name
        log = read(folder/'run.json')
        predictions = read(audit.JOINTS/(name+'.json'))
        with np.load(original/'support.npz',allow_pickle=False) as f:
            u,v = f['u'],f['v']
        basis = projection.orthogonal([u,v,np.cross(u,v)])
        points,stamps = [],[]
        for k in (park,key,stage):
            rec = audit.source(log,k)
            stamps.append(rec['stamp'])
            loc = (folder/'return',log['return'],Path(k).name) if k==key else (original,log,k)
            jaw,_,_,side = legacy.labels(*loc,rec['sha256'])
            require(jaw=='closed','not a staging view')
            n = side['nodes']
            points.append(500.*(n[index-1,11]+n[index,12]))
            if k==key:
                q = side['q']
                tip = 1000.*side['tcp'][:,3]
        estimate = predictions[key]['estimate']
        require(np.array_equal(q,predictions[key]['joints']),'incorrect starting joints')
        pose = model.pose(q)
        origin = 1000.*pose[:,3]
        predicted = 1000.*model.pose(estimate['q'])[:,3]
        delta = estimate['delta_mm']@projection.aligned_basis(model,pose)
        aim = points[1]-(plan['aim_before_diagonal_mm']+plan['max_advance_mm'][j])*v
        terms = dict(fk=origin-tip,optical=tip+delta-aim,solver=predicted-origin-delta,
                     park_to_return=points[0]-points[1],return_to_stage=points[1]-points[2])
        earlier = prev['components_mm']
        prior_drift = np.add(earlier['park_to_review'],earlier['review_to_stage'])
        require(difference(prior_drift,basis@(points[0]-points[2]))<1.e-8,'changed reference')
        rows.append(dict(slot=name,station=index,old_age_s=stamps[2]-stamps[0],
                         new_age_s=stamps[2]-stamps[1],prior_drift_mm=difference(prior_drift,0.),
                         error_mm=now['estimate']['error_mm'],
                         **{k:(basis@value).tolist() for k,value in terms.items()}))
    return dict(summary=SUMMARY,source=sha(Path(__file__)),rows=rows,stats=summarize(rows),
                posthoc=True,closure_authority=False,online=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    report = decompose()
    write(args.output,report)
    print('drift',sha(args.output),report['stats'])
