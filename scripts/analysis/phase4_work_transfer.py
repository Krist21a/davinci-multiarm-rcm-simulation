"""Separate fit, sensor prediction and independent transfer scoring for P1 WORK."""
import argparse
from pathlib import Path
from time import perf_counter_ns
import numpy as np

import lock_phase4_plain_read as lock
from lock_phase4_plain_read import ROOT, sha, write
import phase4_optical_tip as optics

SPEC = ROOT/'config/learn/phase4_work_transfer_v1.json'
CAPTURE = ROOT/'config/task/phase4_work_capture_v1.json'
MAIN = [f'{i:03d}_'+('review' if i%2 else 'work') for i in range(10)]
AUX = [f'aux/{i:03d}_work' for i in range(12)]
FRONTS = (0, 3, 3, 3, 5, 5, 5, 7, 7, 7, 9, 9)


def read(path):
    import json
    return json.loads(path.read_text(encoding='utf8'))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def registration(root):
    files = [SPEC, CAPTURE, Path(__file__), Path(optics.__file__), Path(lock.__file__),
             Path(lock.reader.__file__), Path(lock.work.__file__)]
    spec = read(SPEC)
    batch = read(root/'registration.json')
    require(list(batch['cases']) == spec['fit']+spec['transfer'] and batch['work_spec'] == read(CAPTURE)
            and all(batch['probes'][name]['split'] == split
                    for split in ('fit', 'transfer') for name in spec[split]), 'split drift')
    return dict(plan=spec, sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                acquisition_sha256=sha(root/'registration.json'))


def sensor(path):
    with np.load(path, allow_pickle=False) as f:
        require(f.files == ['rgb', 'depth', 'valid'], 'forbidden input')
        return tuple(f[k] for k in f.files)


def labels(folder, run, key, pin):
    log = run['aux'] if key.startswith('aux/') else run
    path = folder/(key+'.npz')
    meta = log['captures'][path.stem]
    require(pin == meta['sha256'] == sha(path), 'unbound sensor file')
    side = path.parent/'scoring'/path.name
    require(sha(side) == log['scoring_sidecars'][path.stem]['sha256'], 'invalid scoring exposure')
    with np.load(side, allow_pickle=False) as f:
        require(f['frame_sha256'].item() == pin and f['stamp'].item() == meta['stamp'], 'unbound scoring file')
        data = {k:f[k] for k in ('nodes','tcp','grip','q','edges')}
    R, t = np.asarray(meta['cam_R']), np.asarray(meta['cam_t'])
    jaw = 'closed' if meta['closed'] else 'open'
    require(np.allclose(data['grip'], 0 if jaw == 'closed' else .5, atol=1e-6, rtol=0), 'jaw mismatch')
    return jaw, R.T@(data['tcp'][:, 3]-t), (data['nodes']-t)@R, data


def fit(root, out):
    reg = registration(root)
    out.mkdir(parents=True, exist_ok=False)
    write(out/'registration.json', reg)
    biases = {'open':[], 'closed':[]}
    sources = {}
    for name in reg['plan']['fit']:
        folder = root/name
        run = read(folder/'run.json')
        sources[name] = sha(folder/'run.json')
        for key in MAIN[::2]+AUX:
            path = folder/(key+'.npz')
            item = optics.observe(*sensor(path))
            jaw, tip, _, _ = labels(folder, run, key, sha(path))
            require(item.get('jaw') == jaw, 'fitting pose refused')
            biases[jaw].append(tip-item['blade_m'])
    require([len(v) for v in biases.values()] == [8, 26], 'incomplete fit')
    offsets = {k:np.mean(v, axis=0).tolist() for k, v in biases.items()}
    write(out/'fit.json', dict(offsets=offsets, fit_runs=sources, registration_sha256=sha(out/'registration.json')))
    write(out/'seal.json', dict(fit_sha256=sha(out/'fit.json')))
    print('frozen camera offsets (m)', offsets)


def frozen(root, out):
    fit = read(out/'fit.json')
    require(registration(root) == read(out/'registration.json')
            and fit['registration_sha256'] == sha(out/'registration.json')
            and read(out/'seal.json')['fit_sha256'] == sha(out/'fit.json'), 'calibration drift')
    return fit['offsets']


def predict(root, out):
    offsets = frozen(root, out)
    write(out/'started.json', dict(seal_sha256=sha(out/'seal.json')))
    slots = {}
    for name in read(SPEC)['fit']+read(SPEC)['transfer']:
        frames = slots[name] = {}
        reference = None
        for key in MAIN+AUX:
            file = root/name/(key+'.npz')
            if not file.exists():
                frames[key] = None
                continue
            inputs = sensor(file)
            start = perf_counter_ns()
            if key.endswith('work'):
                result = optics.estimate(*inputs, offsets)
            else:
                result = lock.reader.read(*inputs, reference)
                if reference is None:
                    reference = result
            ms = (perf_counter_ns()-start)/1e6
            frames[key] = dict(result=result, ms=ms, sha256=sha(file))
    write(out/'predictions.json', slots)
    write(out/'lock.json', {k:sha(out/k) for k in ('seal.json','started.json','predictions.json')})
    print('locked', len(slots), 'slots')


def stats(errors, expected):
    if not errors:
        return dict(n=0, passed=False)
    p95, worst = float(np.percentile(errors, 95)), max(errors)
    return dict(n=len(errors), p95_mm=p95, max_mm=worst,
                passed=len(errors) == expected and p95 <= .25 and worst <= .40)


def score(root, out):
    import verify_phase4_plain_pairs as audit
    import run_phase4_work_capture as capture
    from seam_damage_v2 import DamageBaseline, exact_endpoint
    frozen(root, out)
    require(read(out/'lock.json') == {k:sha(out/k) for k in ('seal.json','started.json','predictions.json')}
            and read(out/'started.json')['seal_sha256'] == sha(out/'seal.json'), 'unsealed predictions')
    batch = read(root/'registration.json')
    require(batch == capture.registration(), 'staging drift')
    predictions = read(out/'predictions.json')
    require(list(predictions) == list(batch['cases']), 'missing slots')
    model = audit.reference_model()
    slots = []
    for name, frames in predictions.items():
        folder = root/name
        log = read(folder/'run.json')
        row = dict(name=name, split=batch['probes'][name]['split'], band_m=batch['probes'][name]['band'],
                   run_sha256=sha(folder/'run.json'), result_sha256=sha(folder/'result.json'), passed=False)
        slots.append(row)
        if not all(frames.values()):
            row.update(missing=[k for k,v in frames.items() if not v])
            continue
        primary = {k:frames[k] for k in MAIN}
        # P1 audit also expects the original raw landmark keys for the main frames.
        for k in MAIN[::2]:
            result = primary[k]['result']
            primary[k] = dict(primary[k], result=dict(visible='tip_m' in result,
                              observed_m=result.get('blade_m'), fixed_edge_m=result.get('far_m')))
        original = audit.inspect(folder, batch, primary, model)
        require(original.get('actual') == 'FULL' and original['damage']['prefix_rows'] == 9,
                'incomplete fixture')
        checks = read(folder/'result.json')
        baseline = DamageBaseline(read(folder/'uncut.json'))
        errors = {'open':[], 'closed':[], 'front':[]}
        records = []
        for key in MAIN[::2]+AUX:
            pred = frames[key]
            jaw, tip, nodes, side = labels(folder, log, key, pred['sha256'])
            est = pred['result']
            rec = dict(key=key, jaw=jaw, predicted=est.get('jaw'), ms=pred['ms'])
            records.append(rec)
            if key.startswith('aux/'):
                idx = int(key[4:7])
                cmd = log['aux']['bindings'][key[4:]]
                require(cmd == [i for i in range(1, 17) if i%4 != 2][idx]
                        and np.allclose(checks['moves'][cmd]['q'], side['q'], rtol=0, atol=1e-6)
                        and exact_endpoint(baseline.score(side['edges']), FRONTS[idx]), 'auxiliary mismatch')
            if est.get('jaw') == jaw and 'tip_m' in est:
                rec['tip_mm'] = float(1000*np.linalg.norm(est['tip_m']-tip))
                errors[jaw].append(rec['tip_mm'])
            if jaw == 'closed' and 'front_m' in est:
                prefix = baseline.score(side['edges'])['prefix_rows']
                front = nodes[prefix, 11:13].mean(0)
                rec['front_mm'] = float(1000*np.linalg.norm(est['front_m']-front))
                errors['front'].append(rec['front_mm'])
        metrics = {k:stats(v, 4 if k=='open' else 13) for k,v in errors.items()}
        row.update(frames=records, metrics=metrics, review=original['reviews'], support=original['support'],
                   passed=original['passed'] and all(m['passed'] for m in metrics.values()))
    report = dict(slots=slots, passed=all(r['passed'] for r in slots), calibration_only=True,
                  lock_sha256=sha(out/'lock.json'), optical_control=False, qualified=False,
                  auditors={p.relative_to(ROOT).as_posix():sha(p)
                            for p in (Path(audit.__file__), Path(capture.__file__))})
    write(out/'summary.json', report)
    print('passed', report['passed'])
    for s in slots:
        print(s['name'], s['passed'], {k:(m['n'], round(m.get('max_mm', 0), 4))
                                       for k, m in s.get('metrics', {}).items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'predict', 'score'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    {'fit':fit, 'predict':predict, 'score':score}[args.stage](args.root, args.out)
