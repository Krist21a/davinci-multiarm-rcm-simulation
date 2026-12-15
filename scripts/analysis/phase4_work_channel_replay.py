"""Replay the historical four-bite WORK images in an isolated worker, then audit."""
import argparse
from pathlib import Path

import numpy as np

import phase4_work_chart_check_v3 as previous
from phase4_work_chart_check_v3 import ROOT, read, sha, require, initial, legacy
from phase4_work_transfer import write
import phase4_work_channel as work
import seam_damage_v2 as damage

SPEC = ROOT/'config/learn/phase4_work_channel_v1.json'
CHART = ROOT/'validation/task/phase4_work_chart_v3'
PROOF = initial.PROOF
AIM = initial.EXPOSURES
ORDER = ['000_work']
for i in range(4):
    ORDER.extend([legacy.AUX[3*i], legacy.MAIN[2*i+2], legacy.AUX[3*i+1], legacy.AUX[3*i+2]])


def constants():
    offsets = read(previous.V1/'fit.json')['offsets']
    fit = read(CHART/'registration.json')['calibration']['offsets']
    return work.calibration([offsets, fit])


def setup(root):
    plan = read(SPEC)
    require(plan['transfer'] == initial.PRIOR and sha(CHART/'summary.json') == plan['chart']
            and read(CHART/'summary.json')['passed'] and sha(CHART/'lock.json') == read(CHART/'summary.json')['lock']
            and all(sha(CHART/k) == h for k,h in read(CHART/'lock.json').items()), 'prior optics changed')
    known = read(CHART/'registration.json')
    prior = previous.setup(root)
    # The v3 launcher installed the v2 observer while it built its source list.
    shifted = Path(previous.corrected.prior.__file__)
    prior['sources'][shifted.relative_to(ROOT).as_posix()] = sha(shifted)
    require(all(known[k] == v for k,v in prior.items())
            and all(sha(ROOT/k) == v for k,v in known['sources'].items()), 'input or calibration drift')
    constants()
    files = [SPEC, Path(__file__), Path(damage.__file__), Path(work.__file__),
             Path(work.bridge.__file__), Path(work.bridge.optics.__file__)]
    return dict(sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                calibration=work.CALIBRATION, frames=ORDER, aims=list(AIM),
                input_registration=sha(root/'registration.json'), protocol=plan)


def predict(root, out):
    registration = setup(root)
    out.mkdir(exist_ok=False)
    write(out/'start.json', registration)
    history = read(PROOF/'predictions.json')
    require(list(history) == [f'view_{i}' for i in range(8)], 'unexpected slots')
    files = {}
    with work.channel(*constants()) as cam:
        for name, frames in history.items():
            cam.reset()
            calls = {}
            for key in ORDER:
                path = root/name/(key+'.npz')
                digest = sha(path)
                require(digest == frames[key]['sha256'], 'changed WORK archive')
                inputs = legacy.sensor(path)
                calls[key] = dict(sha256=digest, **cam.read(inputs))
            dest = out/(name+'.json')
            write(dest, calls)
            files[name] = sha(dest)
            print('locked', name, flush=True)
    write(out/'lock.json', dict(start=sha(out/'start.json'), files=files))
    print('lock', sha(out/'lock.json'))


def close(a, b):
    return bool(np.allclose(a, b, atol=1.e-10, rtol=0))


def distance(a, b):
    return float(np.linalg.norm(np.subtract(a, b))*1000.)


def timing(data):
    return dict(n=len(data), median_ms=float(np.median(data)), p95_ms=float(np.percentile(data, 95)),
                max_ms=max(data), late=sum(t > 200. for t in data))


def assess(root, row, calls, reference, locked_aims):
    name = row['name']
    folder = root/name
    require(sha(folder/'run.json') == row['run_sha256'] and sha(folder/'result.json') == row['result_sha256']
            and sha(folder/'support.npz') == read(folder/'result.json')['support_sha256']
            and list(calls) == ORDER, 'invalid WORK sequence')
    log = read(folder/'run.json')
    with np.load(folder/'support.npz', allow_pickle=False) as data:
        axes = np.stack([data['u'], data['v']])
    poses, stamps, seen = {}, [], set()
    same = True
    wrong = missing = 0
    metrics = {k:[] for k in ('open', 'closed', 'front', 'point', 'displacement')}
    times, angles = [], []
    for key, call in calls.items():
        rec = call['result']
        ref = reference[key]
        require(call['sha256'] == ref['sha256'] and call['late'] == (call['ms'] > 200.)
                and np.isfinite(call['ms']) and call['ms'] >= 0, 'unbound timing')
        times.append(call['ms'])
        pose = (log['aux'] if key.startswith('aux/') else log)['captures'][Path(key).name]
        stamps.append(pose['stamp'])
        jaw, tcp, nodes, state = legacy.labels(folder, log, key, call['sha256'])
        poses[key] = (pose, tcp, state)
        if key == '000_work':
            baseline = damage.DamageBaseline(state['edges'])
        if not rec['bound']:
            missing += 1
            same = False
            continue
        digest = work.bridge.optics.fingerprint(legacy.sensor(folder/(key+'.npz')))
        require(rec['digest'] == digest and digest not in seen, 'frame binding or reuse')
        seen.add(digest)
        expected = ref['result']
        if rec['jaw'] != jaw or rec['jaw'] != expected['jaw']:
            wrong += 1
            same = False
            continue
        metrics[jaw].append(distance(rec['tip_m'], tcp))
        same &= close(rec['tip_m'], expected['tip_m'])
        if jaw == 'closed':
            current = baseline.score(state['edges'])
            prefix = current['prefix_rows']
            require(damage.exact_endpoint(current, prefix), 'unverified surface front')
            metrics['front'].append(distance(rec['front_m'], nodes[prefix,11:13].mean(0)))
            same &= close(rec['front_m'], expected['front_m'])
        else:
            same &= all(rec[k] is None for k in ('front_m', 'chart', 'landmark'))
    require(np.all(np.diff(stamps) > 0), 'unordered WORK exposures')
    correct = checked = 0
    for j, key in enumerate(AIM):
        rec = calls[key]['result']
        mark = rec['landmark']
        if mark is None:
            same = False
            continue
        ref = locked_aims[key]
        chart = rec['chart']
        require(ref['sha256'] == calls[key]['sha256'] and not mark['cross_checked'], 'foreign aim')
        same &= all(close(chart[k], ref['chart'][k]) for k in ('u','v','tip_m','front_m'))
        same &= all(close(mark[k], ref['estimate'][k]) for k in ('prefix','point_m','displacement_m'))
        pose, actual, state = poses[key]
        label = baseline.score(state['edges'])
        prefix = (0,3,5,7)[j//2]
        correct += int(mark['prefix'] == prefix and damage.exact_endpoint(label, prefix))
        review_key = f'{2*(j//2)+1:03d}_review'
        review = log['captures'][review_key]
        require(review['sha256'] == reference[review_key]['sha256']
                and (review['stamp'] < pose['stamp'] if j%2 else pose['stamp'] < review['stamp']),
                'wrong review order')
        if j%2:
            check = work.chart.landmark(chart, reference[review_key]['result'])
            checked += int(check is not None and check['cross_checked'] and close(check['point_m'], mark['point_m']))
        next_key = f'{2*(j//2+1):03d}_work'
        after, _, side = poses[next_key]
        require(pose['closed'] and not after['closed'] and after['stamp'] > pose['stamp'], 'bad pose')
        R = np.asarray(pose['cam_R'])
        target = R.T@(side['tcp'][:,3]-pose['cam_t'])
        metrics['point'].append(distance(target, mark['point_m']))
        metrics['displacement'].append(distance(target-actual, mark['displacement_m']))
        cosine = np.sum((axes@R)*np.asarray([chart['u'], chart['v']]), axis=1)
        angles.extend(np.degrees(np.arccos(np.clip(cosine,-1.,1.))).tolist())
    stats = {k:legacy.stats(v, dict(open=4,closed=13,front=13,point=8,displacement=8)[k])
             for k,v in metrics.items()}
    passed = (same and not wrong and not missing and correct == 8 and checked == 4
              and len(angles) == 16 and max(angles) <= 3. and max(times) <= 200.
              and all(v['passed'] for v in stats.values()))
    return dict(name=name, band_m=row['band_m'], matched=same, missing=missing, wrong=wrong,
                correct=correct, checked=checked, worst_axis_deg=max(angles,default=None),
                errors=stats, timing=timing(times), passed=passed)


def refusals(root):
    x = legacy.sensor(root/'view_0/000_work.npz')
    y = legacy.sensor(root/'view_0/aux/000_work.npz')
    rgb, z, valid = x
    checks = {}
    with work.channel(*constants()) as cam:
        for reason, bad in [('repeat', x), ('missing', (rgb, z, np.zeros_like(valid))),
                            ('shape', (rgb[:-1], z, valid)), ('extra', (*x, z))]:
            cam.reset()
            first = cam.read(x)['result']
            failure = cam.read(bad)['result']
            next_read = cam.read(y)['result']
            cam.reset()
            fresh = cam.read(y)['result']
            checks[reason] = (first['bound'] and fresh['bound'] and
                              all(r == work.unknown(r['digest']) for r in (failure,next_read)))
    return checks


def score(root, out, pin):
    lock = read(out/'lock.json')
    require(pin == sha(out/'lock.json') and lock['start'] == sha(out/'start.json')
            and read(out/'start.json') == setup(root) and list(lock['files']) == [f'view_{i}' for i in range(8)]
            and all(sha(out/(name+'.json')) == h for name,h in lock['files'].items()), 'changed lock')
    history = read(PROOF/'predictions.json')
    charts = read(CHART/'predictions.json')
    results, times = [], []
    for item in read(PROOF/'summary.json')['slots']:
        name = item['name']
        calls = read(out/(name+'.json'))
        results.append(assess(root, item, calls, history[name], charts[name]))
        times.extend(v['ms'] for v in calls.values())
    safety = refusals(root)
    require(len(results) == 8 and len(times) == 136 and sha(out/'lock.json') == pin, 'bad denominator')
    passed = all(safety.values()) and all(r['passed'] for r in results)
    write(out/'summary.json', dict(lock=pin, slots=results, timing=timing(times), refusals=safety,
                                   passed=passed, posthoc=True, online=False, qualification=False, new_families=0))
    print('WORK', passed, timing(times), safety, sha(out/'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('predict','score'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lock')
    args = parser.parse_args()
    if args.action == 'predict':
        predict(args.root, args.out)
    else:
        score(args.root, args.out, args.lock)
