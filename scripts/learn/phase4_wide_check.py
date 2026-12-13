"""Diagnostic only. Run the unchanged first-shot READ on four known P1 replays."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('learn','task','analysis','vision','build')]
import s2q3_read_preflight_v1_1 as pf

LIVE = ROOT/'validation/task/phase4_projection_v1/live.json'
MATCH = '4875a7edb872ce9aacff98214a95153660995f1844e9bf3c960caf35231af58a'
CUT = .13811000769220774


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def emit(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write('\n')


def packet(folder, name, raw, order):
    path = folder/(name+'.npz')
    require(sha(path) == raw['sha256'] and raw['closed'] and raw['role'] == 'review'
            and abs(raw['focal']-640/np.tan(np.deg2rad(35))) < 1e-8, 'bad wide exposure')
    with np.load(path, allow_pickle=False) as z:
        rgb, dep, valid = (z[k] for k in ('rgb','depth','valid'))
        require(set(z.files) == {'rgb','depth','valid'} and rgb.dtype == np.uint8
                and dep.dtype == np.float32 and valid.dtype == bool and np.isfinite(dep).all()
                and dep.shape == valid.shape == (960,1280) and rgb.shape == (*dep.shape,3)
                and np.array_equal(valid, (dep > 0) & (dep < .3))
                and (dep[~valid] == 0).all(), 'invalid pixels')
    info = dict(serial=2*order+1, tick=order+1, sha256=raw['sha256'],
                K=[1280,960,raw['focal'],.3], R=raw['cam_R'], t=raw['cam_t'])
    return info, rgb, dep


def run(root, out):
    live = load(LIVE)
    require(sha(LIVE) == MATCH and live['exact']
            and sha(root/'registration.json') == live['registration_sha256']
            and load(pf.TH)['threshold'] == CUT, 'changed baseline')
    bound = {}
    for record in live['comparisons']:
        name = record['name']
        d = root/name
        require(sha(d/'result.json') == record['result_sha256']
                and sha(d/'run.json') == load(d/'result.json')['run_sha256'], 'bad P1 replay')
        views = load(d/'wide/wide.json')['captures']
        prior = [v for v in load(d/'run.json')['captures'].values() if v['role'] == 'review']
        require(list(views) == [f'{i:03d}_review' for i in range(5)] and len(prior) == 5
                and all(all(a[k] == b[k] for k in ('stamp','cam_R','cam_t','closed'))
                        for a,b in zip(views.values(), prior)), 'not the same shutter')
        bound[name] = views
    protocol = dict(live_sha256=MATCH, sensors=bound, threshold=CUT,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__), pf.TH, *pf.SRC]},
        scope='Compatibility only. Known P1 replays with native 70 degree RGB-D. No fitting or permission.',
        criterion='Five single exposures per replay. UNCUT reference committed on first view, '
                  'report every original interval, action, refusal, veto and latency including cold start. '
                  'Flag any missing references, unusable intermediate fronts, false partial permissions, '
                  'missed clean permissions or time >200 ms. No retry, no qualification.')
    out.mkdir(parents=True, exist_ok=False)
    emit(out/'registration.json', protocol)
    report = dict(registration_sha256=sha(out/'registration.json'), rows={})
    try:
        with pf.run.__globals__['channel']() as channel:
            for key, views in bound.items():
                pkt = [packet(root/key/'wide', k, raw, i) for i,(k,raw) in enumerate(views.items())]
                rows = pf.old.pair(channel, pkt, CUT)
                report['rows'][key] = rows
                print(key, [(r['reply']['action'],round(r['elapsed_ms'],1),r['certificate']) for r in rows],
                      flush=True)
    except Exception:
        report['error'] = traceback.format_exc()
        raise
    finally:
        emit(out/'read.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)
