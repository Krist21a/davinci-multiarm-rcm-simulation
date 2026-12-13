"""Seal known mechanical comparisons before measuring frozen READ availability."""
import argparse
from collections import Counter
from pathlib import Path
import traceback

import numpy as np

from phase4_wide_check import ROOT, CUT, MATCH, LIVE, sha, load, emit, require, pf
import run_phase4_review_station as station


def verify(root, prior, build):
    spec = station.registration(build)
    require(sha(LIVE) == MATCH and load(root/'registration.json') == spec
            and sha(prior/'registration.json') == load(LIVE)['registration_sha256'], 'unbound histories')
    ledger = {}
    for rec in load(LIVE)['comparisons']:
        name = rec['name']
        now, old = root/name, prior/name
        require(sha(old/'result.json') == rec['result_sha256'], 'bad comparison')
        a,b = [load(d/'result.json') for d in (now,old)]
        require(a['outcome'] == 'completed', f"incomplete sweep {name}: {a.get('error')}")
        for key in ('monitor','tracking','moves','tissue','final_sha256','decisions','plain','room_mm'):
            require(a[key] == b[key], f'drift at {name} {key}')
        for r, d in [(a, now),(b, old)]:
            for key,ext in [('run','.json'),('support','.npz'),('final','.json')]:
                require(sha(d/(key+ext)) == r[key+'_sha256'], 'unbound evidence')
            require(all(c['failures'] == c['collision_blocks'] == 0 and c['max_drift_m'] <= .0005
                        for c in r['rcm']), 'motion fault')
        with np.load(now/'support.npz') as x, np.load(old/'support.npz') as y:
            require(all(x[k].shape == y[k].shape and x[k].tobytes() == y[k].tobytes()
                        for k in ('nodes','tcp','u','v','rest')) and len(x['nodes']) == 672, 'load changed')
        run,ref = [load(d/'run.json') for d in (now,old)]
        same = run['captures'] == ref['captures']
        require(all(run[k] == ref[k] for k in ('scoring_sidecars','q_before_closure')),
                'changed scoring or commands')
        deltas = {'cam_R':0.,'cam_t':0.}
        for key, view in run['captures'].items():
            prior_view = ref['captures'][key]
            require(all(value == prior_view[k] for k,value in view.items() if k not in deltas)
                    and sha(now/(key+'.npz')) == view['sha256']
                    and sha(now/'scoring'/(key+'.npz')) == run['scoring_sidecars'][key]['sha256'],
                    'changed pixels or timestamps')
            for k in deltas:
                deltas[k] = max(deltas[k],float(np.max(np.abs(np.array(view[k])-prior_view[k]))))
        frames = load(now/'station/views.json')
        require(len(frames)==5, 'missing exposures')
        for row in frames:
            require([v['pose'] for v in row['views']] == spec['stations']['poses']
                    and row['stamp'] == run['captures'][row['key']]['stamp'], 'station drift')
            for f in row['views']:
                require(sha(now/'station'/f['file']) == f['sha256'], 'changed pixels')
        ledger[name] = dict(views=frames, result_sha256=sha(now/'result.json'),
                            exact_metadata=same, max_abs_camera_deltas=deltas)
    return dict(ledger=ledger, registration_sha256=sha(root/'registration.json'),
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in
                         [Path(__file__), ROOT/'scripts/learn/phase4_wide_check.py', pf.TH,*pf.SRC]},
                criteria=spec['stations'], new_families=0)


def packets(folder, frames, pose_id, mode):
    series = []
    for order, row in enumerate(frames):
        f = row['views'][pose_id]
        path = folder/f['file']
        require(sha(path) == f['sha256'], 'wrong shutter')
        with np.load(path,allow_pickle=False) as archive:
            rgb, z = archive['rgb'], archive[mode]
            valid = archive['independent_valid' if mode == 'native_independent' else 'correlated_valid']
        require(np.array_equal(z > 0, valid) and np.isfinite(z).all() and np.all(z <= .3), 'invalid map')
        info = dict(serial=2*order+1, tick=order+1, sha256=f['sha256'], K=f['K'], R=f['R'],t=f['t'])
        series.append((info,rgb,z))
    return series


def stats(rows, probes):
    def targets(side):
        return sum(r[-1]['reply']['action']=='TARGET_CERT' for key,r in rows.items()
                   if probes[key]['offset_mm'] == side)
    worst = max(r['elapsed_ms'] for seq in rows.values() for r in seq)
    refs = sum(seq[0]['committed'] for seq in rows.values())
    below = sum(r['reply']['action']=='BELOW_CERT' for seq in rows.values() for r in seq[1:4])
    clean = targets(.36)
    return dict(refs=refs, below=below, clean_targets=clean, partial_targets=targets(.5),
                worst_ms=worst, passed=refs==4 and below==12 and clean==2 and worst<=200,
                refusals=dict(Counter(r['reply']['reason'] for seq in rows.values() for r in seq
                                     if r['reply']['action'] in ('UNKNOWN','stale','timeout'))))


def run(root, prior, build, out):
    reg = verify(root, prior, build)
    require(load(pf.TH)['threshold'] == CUT, 'threshold drift')
    out.mkdir(parents=True, exist_ok=False)
    emit(out/'registration.json', reg)
    report = dict(registration_sha256=sha(out/'registration.json'), rows={})
    try:
        with pf.run.__globals__['channel']() as channel:
            for i in range(len(reg['criteria']['poses'])):
                for model in reg['criteria']['noise']:
                    key = f'{i}_{model}'
                    rows = report['rows'][key] = {}
                    for name, rec in reg['ledger'].items():
                        series = packets(root/name/'station',rec['views'],i,model)
                        rows[name] = pf.old.pair(channel, series, CUT)
    except Exception:
        report['error'] = traceback.format_exc()
        raise
    finally:
        emit(out/'read.json',report)
    probes = load(root/'registration.json')['probes']
    scores = {k:stats(v, probes) for k,v in report['rows'].items()}
    exact = all(item['exact_metadata'] for item in reg['ledger'].values())
    emit(out/'summary.json',dict(sha256=sha(out/'read.json'), scores=scores, exact_metadata=exact,
                                 eligible=[k for k,v in scores.items() if v['passed'] and exact],
                                 diagnostics_only=True, independent_families=0))
    for k,v in scores.items():
        print(k, v['refs'], v['below'], v['clean_targets'], v['partial_targets'], round(v['worst_ms'],1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','build'):
        p.add_argument(k, type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    run(a.root,a.prior,a.build,a.out)
