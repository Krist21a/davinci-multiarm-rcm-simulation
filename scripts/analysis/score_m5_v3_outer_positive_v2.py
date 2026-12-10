"""Replay the registered v2 positives and audit late work and review visibility."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_m5_v3_optics_attribution_v1 import ROOT, digest, load, verified
from m5_v3_perception_v4 import PINK, _good, _rim, _stations, inks, intact_preflight, work
from score_m5_v3_outer_positive_v1 import examine, verdict


PLAN = ROOT/'config/task/m5_v3_positive_outer_v2.json'


def work_checks(f, prefix, goal):
    rgb, z = f['rgb'], f['depth']
    far, focal = (f[k].item() for k in ('far','focal'))
    label = inks(rgb)
    good = _good(z,far)
    pink = good & (rgb==PINK).all(-1)
    pix = [np.argwhere(good & (label>=0) & (label//13==s)) for s in range(2)]
    sides = [{}, {}]
    if all(len(p) for p in pix):
        across = pix[1].mean(0)-pix[0].mean(0)
        if np.linalg.norm(across)>1e-6:
            across /= np.linalg.norm(across)
            sides = [_stations(_rim(label,z,good,pink,s,across,.001),z.shape,focal,.001)
                     for s in range(2)]
    g = work(rgb,z,focal=focal,far=far,sigma=0.,prefix_mm=prefix,goal_mm=goal)
    return dict(prefix_mm=prefix, chart_valid=g is not None, stations={
        str(j):dict(left=j in sides[0],right=j in sides[1],
                    chord_mm=float(1000*np.linalg.norm(sides[1][j]-sides[0][j]))
                    if all(j in side for side in sides) else None)
        for j in (9,10)})


def diagnostics(path, raw, goal):
    work_prefix = {}
    last = 0
    for step in raw['steps']:
        tick = step['last_capture']
        if tick>=last:
            for k in range(last+1,tick+1):
                work_prefix[k] = step['prefix_mm']
            last = tick
    narrow, wide = [], []
    for name,m in sorted(raw['captures'].items(),key=lambda item:item[1]['tick']):
        tick = m['tick']
        prefix = work_prefix.get(tick,0)
        if m['fov_deg']==70 and prefix<6:
            continue
        p = verified(path/m['file'],m['sha256'])
        with np.load(p,allow_pickle=False) as f:
            if m['fov_deg']==70 and prefix<goal:
                wide.append(dict(tick=tick, frame=p.name, closed=m['closed'],
                                 **work_checks(f,prefix,goal)))
            elif m['fov_deg']==20:
                if m.get('closures'):
                    r = m['optical']
                else:
                    initial = intact_preflight(f['rgb'],f['depth'],far=f['far'].item())
                    if initial!=m['uncut']:
                        raise ValueError('uncut preflight replay did not match the recorded result')
                    r = initial['optical']
                narrow.append(dict(tick=tick, frame=p.name, closures=m.get('closures',0),
                                   verdict=r['verdict'], prefix_mm=r['prefix_mm'],
                                   statuses=[row for row in r['rows'] if row['row'] in (9,11)]))
    return dict(late_work=wide,narrow=narrow)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True)
    a = p.parse_args()
    plan = load(PLAN)
    data = {k:examine(a.batch/k,k,plan) for k in plan['cases']}
    if len({r['run_id'] for _,r in data.values()})!=2:
        raise ValueError('not two independent fresh runs')
    cases = {}
    for k,(opt,raw) in data.items():
        cases[k] = dict(**verdict(opt,raw),visibility=diagnostics(a.batch/k,raw,opt['goal_mm']))
    result = dict(plan_sha256=digest(PLAN),scorer_sha256=digest(Path(__file__)),
                  parent_scorer_sha256=digest(Path(__file__).with_name('score_m5_v3_outer_positive_v1.py')),
                  cases=cases, passed=all(v['passed'] for v in cases.values()), authorizes_disturbances=False)
    with (a.batch/'decision.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print({k:(v['state'],v['passed'],v['reason']) for k,v in cases.items()})
