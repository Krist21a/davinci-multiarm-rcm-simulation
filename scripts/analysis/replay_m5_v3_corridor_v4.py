"""Seal and score the global-width inner-bank strip candidate."""
import argparse
from pathlib import Path

import numpy as np

from replay_m5_v3_corridor_v2 import DATA, ROOT, NEW, checked, coded_sheet, controls as base_controls
from replay_m5_v3_corridor_v2 import digest, load, write
from replay_m5_v3_corridor_v3 import manifest as v3_manifest
from m5_v3_corridor_v4 import measure

ID = 'm5_v3_corridor_screen_v4'
PLAN = ROOT/f'config/task/{ID}.json'
PRIOR = DATA/'m5_v3_corridor_screen_v3'


def manifest():
    plan = load(PLAN)
    prior = PRIOR/'decision.json'
    checked(prior,plan['parent_decision_sha256'])
    seal = PRIOR/'registration.json'
    checked(seal,load(prior)['registration_sha256'])
    prior_manifest = load(seal)
    if prior_manifest!=v3_manifest():
        raise ValueError('replay input or source drift')
    paths = (PLAN,Path(__file__).resolve(),prior,seal,ROOT/'scripts/vision/m5_v3_corridor_v4.py')
    return dict(protocol=plan,prior=prior_manifest,
                sources={p.relative_to(ROOT).as_posix():digest(p) for p in paths})


def controls():
    tests = base_controls(measure)
    rgb,z = coded_sheet(6)
    rgb[44,38],rgb[45,37] = (32,81,235),(32,81,235)
    z[44,38],z[45,37]=.13,.13
    tests.append(check('disconnected_diagonal_bank',rgb,z,('UNKNOWN',None)))
    rgb,z = coded_sheet(6)
    rgb[48:50,8:26],rgb[50:52,25:40]=(32,235,81),(80,81,235)
    z[48:50,8:26],z[50:52,25:40]=.13,.13
    tests.append(check('cross_row_shallow_bridge',rgb,z,('UNKNOWN',None)))
    rgb,z = coded_sheet(7)
    short = np.r_[0:60,67:130]
    tests.append(check('projected_short_terminal_open_strip',rgb[short],z[short],('BELOW',7)))
    return tests


def check(name,rgb,z,expected):
    v = measure(rgb,z,far=.3,sigma=0.)
    actual = (v['verdict'],v['prefix_mm'])
    return dict(name=name,expected=expected,actual=actual,reason=v['reason'],
                rows=v['rows'],passed=actual==expected)


def predict(out, frames):
    reg = manifest()
    out.mkdir(exist_ok=False)
    lock,tof = out/'registration.json',out/'synthetic.json'
    write(lock,reg)
    tests = controls()
    write(tof,tests)
    if not all(t['passed'] for t in tests):
        print('synthetic gate failed:',[t['name'] for t in tests if not t['passed']])
        return
    predictions = {}
    for r in reg['prior']['parent']['certificates']:
        key,sigma = r['frame_sha256'],r['sigma']
        path = frames/r['frame']
        checked(path,key)
        if key in predictions:
            if predictions[key]['sigma']!=sigma:
                raise ValueError('unexpected noise registration')
            continue
        with np.load(path,allow_pickle=False) as f:
            z = f['depth']
            if sigma:
                rng = np.random.default_rng(np.random.SeedSequence([r['seed'],r['tick'],513]))
                z = z+rng.normal(0,sigma,z.shape)
            if (z.shape!=(1920,2560) or not np.array_equal(z,f['measured'])
                    or abs(f['hfov_rad'].item()-np.deg2rad(20))>1e-6):
                raise ValueError('unregistered optics: '+r['frame'])
            predictions[key] = dict(sigma=sigma,read=measure(f['rgb'],z,far=f['far'].item(),sigma=sigma))
    write(out/'predictions.json',dict(registration_sha256=digest(lock),synthetic_sha256=digest(tof),
                                     predictions=predictions))


def score(out):
    lock,tof = out/'registration.json',out/'synthetic.json'
    seal = load(lock)
    if seal!=manifest():
        raise ValueError('changed manifest')
    path = out/'predictions.json'
    saved = load(path)
    checked(lock,saved['registration_sha256'])
    checked(tof,saved['synthetic_sha256'])
    tests = load(tof)
    if len(tests)!=22 or not all(t['passed'] for t in tests):
        raise ValueError('synthetic qualification missing')
    prior = PRIOR/'decision.json'
    checked(prior,seal['protocol']['parent_decision_sha256'])
    labels = {r['frame']:r for r in load(prior)['rows']}
    rows = []
    for r in seal['prior']['parent']['certificates']:
        lab = labels[r['frame']]
        key = r['frame_sha256']
        if lab['sha256']!=key:
            raise ValueError('structural label does not bind to optical record')
        v = saved['predictions'][key]['read']
        new,old = [v['verdict'],v['prefix_mm']],lab['old']
        mm = lab['structure_mm']
        expected = ['BELOW' if mm<9 else 'TARGET',mm] if 0<mm<=10 else ['UNKNOWN',None]
        rows.append(dict(frame=r['frame'],sha256=key,old=old,new=new,structure_mm=mm,
                         wrong_known=new[0]!='UNKNOWN' and new!=expected,
                         lost_legacy=old[0]!='UNKNOWN' and old!=new,reason=v['reason'],
                         states=[s['status'] for s in v['rows']]))
    v26 = [r for r in rows if r['frame'].startswith(NEW+'/')]
    recovered = len(v26)==2 and all(r['new']==['BELOW',6] and r['structure_mm']==6 for r in v26)
    stats = dict(records=len(rows),distinct_files=len(saved['predictions']),synthetic=len(tests),
                 legacy_known=sum(r['old'][0]!='UNKNOWN' for r in rows),
                 wrong_known=sum(r['wrong_known'] for r in rows),
                 lost_legacy=sum(r['lost_legacy'] for r in rows),v26_recovered=recovered)
    if (stats['records'],stats['distinct_files'],stats['legacy_known'])!=(32,16,17):
        raise ValueError('incomplete scoring')
    qualified = not stats['wrong_known'] and not stats['lost_legacy'] and recovered
    write(out/'decision.json',dict(registration_sha256=digest(lock),predictions_sha256=digest(path),
                                   labels_sha256=digest(prior),summary=stats,qualified=qualified,
                                   authorizes_motion=False,rows=rows))
    print(stats,'qualified',qualified,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path)
    a = p.parse_args()
    if a.stage=='predict':
        if a.frames is None:
            p.error('predict requires --frames')
        predict(a.out,a.frames)
    else:
        score(a.out)
