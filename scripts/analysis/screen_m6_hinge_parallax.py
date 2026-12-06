"""Test predicted reachability on the real stalled work frames. No simulator or endpoint scoring."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/s) for s in ('task','vision','learn','build')]
import m6_hinge_parallax as optical
from preflight_m5_v3_fixture_v1 import load, write
from simtools import sha256

PARENT = ROOT/'validation/task/m6_hinge_dev_v2'
SPEC = ROOT/'config/task/m6_hinge_parallax_v4.json'


def screen(out):
    out.mkdir(exist_ok=False)
    rc = ROOT/'config/instruments/rcm_config.json'
    rig = next(c for c in load(rc) if c['arm']=='ecm')
    cfg = load(PARENT/'registration.json')['plan']['camera']
    runs = {c:PARENT/c/'run.json' for c in ('occlusion_persistent','occlusion_moving')}
    write(out/'registration.json',dict(plan=load(SPEC),camera=cfg,sources={p.relative_to(ROOT).as_posix():sha256(p)
          for p in (Path(__file__).resolve(),Path(optical.__file__),rc,SPEC,PARENT/'registration.json',*runs.values())}))
    rows = []
    for case, p in runs.items():
        captures = load(p)['captures']
        for tick in (11,12,13):
            m = captures[f'{tick:03d}_work']
            path = p.parent/m['file']
            if m['sha256'] != sha256(path):
                raise ValueError('exposure drift')
            with np.load(path) as a:
                f = SimpleNamespace(depth=a['depth'], R=a['cam_R'], t=a['cam_t'], far=float(a['far']),
                                    focal=float(a['focal']))
                q = a['q']
            if tick==11:
                stored = optical.reference(f,m['v3_marker'],q)
                continue
            moved = q.copy()
            moved[0] += .01
            try:
                optical.transport(f,stored,moved)
            except ValueError:
                pass
            else:
                raise ValueError('transport survived cutter motion')
            remaining = 3 if tick==12 else 2
            ecm = np.array(m['ecm'])
            row = dict(case=case,tick=tick,ecm=ecm,remaining=remaining,passed=False)
            try:
                plan = optical.proposal(f,m['feedback'],stored,q,ecm,rig,cfg,remaining)
                if plan is not None:
                    total,step = plan
                    row.update(total_deg=total,step_deg=step,passed=bool(0<np.linalg.norm(step)<=cfg['max_step_deg']+1e-8
                               and np.linalg.norm(total)<=remaining*cfg['max_step_deg']+1e-8
                               and np.all(abs(ecm[:2]+total)<=[rig['limits'][k]+1e-8 for k in ('yaw_deg','pitch_deg')])))
                else:
                    row['reason'] = 'no threat associated to the transported rays'
            except ValueError as err:
                row['reason'] = str(err)
            rows.append(row)
    passed = len(rows)==4 and all(row['passed'] for row in rows)
    write(out/'decision.json',dict(passed=passed,registration_sha256=sha256(out/'registration.json'),rows=rows))
    print(passed,rows)
    return passed


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    raise SystemExit(0 if screen(p.parse_args().out) else 1)
