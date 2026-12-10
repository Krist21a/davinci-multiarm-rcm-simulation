"""Evaluate the corrected strip proof on the pinned optical replay."""
import argparse
from pathlib import Path

import numpy as np

from replay_m5_v3_corridor_v2 import DATA, ROOT, NEW, checked, coded_sheet, controls, digest
from replay_m5_v3_corridor_v2 import load, manifest as v2_manifest, write
from m5_v3_corridor_v3 import measure

ID = 'm5_v3_corridor_screen_v3'
PLAN = ROOT/f'config/task/{ID}.json'
PRIOR = DATA/'m5_v3_corridor_screen_v2'


def manifest():
    plan = load(PLAN)
    parent_decision = PRIOR/'decision.json'
    checked(parent_decision,plan['candidate_v2_decision_sha256'])
    parent = PRIOR/'registration.json'
    checked(parent,load(parent_decision)['registration_sha256'])
    base = load(parent)
    if base!=v2_manifest():
        raise ValueError('prior manifest or source drift')
    files = (PLAN,Path(__file__).resolve(),parent,parent_decision,
             ROOT/'scripts/vision/m5_v3_corridor_v3.py')
    return dict(protocol=plan,parent=base,sources={p.relative_to(ROOT).as_posix():digest(p) for p in files})


def synthetic():
    checks = controls(measure)
    for name in ('disconnected_diagonal_bank','cross_row_shallow_bridge'):
        rgb,z = coded_sheet(6)
        if name=='disconnected_diagonal_bank':
            rgb[44,38],rgb[45,37] = (32,81,235),(32,81,235)
            z[44,38],z[45,37]=.13,.13
        else:
            rgb[48:50,8:26]=(32,235,81)
            rgb[50:52,25:40]=(80,81,235)
            z[48:50,8:26],z[50:52,25:40]=.13,.13
        r = measure(rgb,z,far=.3,sigma=0.)
        actual = (r['verdict'],r['prefix_mm'])
        checks.append(dict(name=name,expected=('UNKNOWN',None),actual=actual,reason=r['reason'],
                           rows=r['rows'],passed=actual==('UNKNOWN',None)))
    return checks


def predict(out, frames):
    reg = manifest()
    out.mkdir(exist_ok=False)
    seal = out/'registration.json'
    write(seal,reg)
    tests = out/'synthetic.json'
    checks = synthetic()
    write(tests,checks)
    if not all(c['passed'] for c in checks):
        print('synthetic gate failed:',[c['name'] for c in checks if not c['passed']])
        return
    results = {}
    for r in reg['parent']['certificates']:
        key = r['frame_sha256']
        p = frames/r['frame']
        checked(p,key)
        sigma = r['sigma']
        if key in results:
            if results[key]['sigma']!=sigma:
                raise ValueError('duplicate image under different noise')
            continue
        with np.load(p,allow_pickle=False) as f:
            raw = f['depth']
            if sigma:
                seed = np.random.SeedSequence([r['seed'],r['tick'],513])
                raw = raw+np.random.default_rng(seed).normal(0,sigma,raw.shape)
            if (raw.shape!=(1920,2560) or not np.array_equal(raw,f['measured'])
                    or abs(f['hfov_rad'].item()-np.deg2rad(20))>1e-6):
                raise ValueError('invalid measured optics: '+r['frame'])
            results[key] = dict(sigma=sigma,result=measure(f['rgb'],raw,far=f['far'].item(),sigma=sigma))
    write(out/'predictions.json',dict(registration_sha256=digest(seal),synthetic_sha256=digest(tests),
                                     results=results))


def score(out):
    seal = out/'registration.json'
    reg = load(seal)
    if reg!=manifest():
        raise ValueError('replay registration drift')
    pp = out/'predictions.json'
    pred = load(pp)
    checked(seal,pred['registration_sha256'])
    synthetic_path = out/'synthetic.json'
    checked(synthetic_path,pred['synthetic_sha256'])
    controls_held = load(synthetic_path)
    if not all(c['passed'] for c in controls_held):
        raise ValueError('synthetic gate failed')
    label_path = PRIOR/'decision.json'
    checked(label_path,reg['protocol']['candidate_v2_decision_sha256'])
    labels = {r['frame']:r for r in load(label_path)['rows']}
    rows = []
    for r in reg['parent']['certificates']:
        key = r['frame_sha256']
        label = labels[r['frame']]
        if label['sha256']!=key:
            raise ValueError('frame label hash mismatch')
        v = pred['results'][key]['result']
        new = [v['verdict'],v['prefix_mm']]
        mm = label['structure_mm']
        expected = ['BELOW' if mm<9 else 'TARGET',mm] if 0<mm<=10 else ['UNKNOWN',None]
        old = label['old']
        rows.append(dict(frame=r['frame'],sha256=key,old=old,new=new,structure_mm=mm,
                         reason=v['reason'],states=[s['status'] for s in v['rows']],
                         wrong_known=new[0]!='UNKNOWN' and new!=expected,
                         lost_legacy=old[0]!='UNKNOWN' and old!=new))
    v26 = [r for r in rows if r['frame'].startswith(NEW+'/')]
    recovered = len(v26)==2 and all(r['new']==['BELOW',6] and r['structure_mm']==6 for r in v26)
    summary = dict(records=len(rows),distinct_files=len(pred['results']),synthetic=len(controls_held),
                   legacy_known=sum(r['old'][0]!='UNKNOWN' for r in rows),
                   wrong_known=sum(r['wrong_known'] for r in rows),
                   lost_legacy=sum(r['lost_legacy'] for r in rows),v26_recovered=recovered)
    if (summary['records'],summary['distinct_files'],summary['legacy_known'])!=(32,16,17):
        raise ValueError('incomplete optical qualification')
    qualified = not summary['wrong_known'] and not summary['lost_legacy'] and recovered
    write(out/'decision.json',dict(registration_sha256=digest(seal),predictions_sha256=digest(pp),
                                   labels_sha256=digest(label_path),summary=summary,qualified=qualified,
                                   authorizes_motion=False,rows=rows))
    print(summary,'qualified',qualified,flush=True)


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
