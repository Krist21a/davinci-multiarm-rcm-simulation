"""Compare every recorded step. A numerically close result is insufficient."""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
from run_phase4_fast_equivalence import base, check, registration, P1


def verify(root, prior, build):
    reg = registration(build)
    check(base.load(root/'registration.json') == reg, 'registration drift')
    before = base.load(P1)
    check(base.sha256(prior/'registration.json') == before['registration_sha256'], 'reference drift')
    comparisons = []
    for name in reg['compare']['names']:
        a, b = prior/name, root/name
        ref = next(r for r in before['episodes'] if r['name'] == name)
        check(base.sha256(a/'result.json') == ref['result_sha256'], 'reference mismatch')
        old, new = (base.load(d/'result.json') for d in (a, b))
        item = dict(name=name, outcome=new['outcome'], matched=False, result_sha256=base.sha256(b/'result.json'))
        comparisons.append(item)
        if new['outcome'] != 'completed':
            item['error'] = new.get('error')
            continue
        gates = {}
        for d, r in ((a, old), (b, new)):
            for f in ('support.npz', 'run.json', 'final.json'):
                check(base.sha256(d/f) == r[f.split('.')[0]+'_sha256'], 'unbound trial')
            data = base.load(d/'run.json')
            for k, meta in data['captures'].items():
                check(base.sha256(d/(k+'.npz')) == meta['sha256']
                      and base.sha256(d/'scoring'/(k+'.npz')) == data['scoring_sidecars'][k]['sha256'],
                      'unbound sensor arrays')
        with np.load(a/'support.npz', allow_pickle=False) as x, np.load(b/'support.npz', allow_pickle=False) as y:
            for key in ('nodes','tcp','u','v','rest'):
                gates[key] = x[key].shape == y[key].shape and x[key].tobytes() == y[key].tobytes()
            item['steps'] = len(y['nodes'])
        for k in ('monitor','tracking','moves','rcm','tissue','final_sha256','decisions','plain','room_mm'):
            gates[k] = old[k] == new[k]
        x, y = (base.load(d/'run.json') for d in (a, b))
        for k in ('captures','scoring_sidecars','q_before_closure'):
            gates[k] = x[k] == y[k]
        item.update(gates=gates, matched=all(gates.values()) and item['steps'] == 672)
    return dict(registration_sha256=base.sha256(root/'registration.json'), comparisons=comparisons,
                exact=all(c['matched'] for c in comparisons), new_samples=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','build'):
        parser.add_argument(k, type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.prior, args.build)
    base.write(args.out, report)
    print('Exact replay', report['exact'])
