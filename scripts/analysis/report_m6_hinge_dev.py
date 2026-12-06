"""Summarize scored cases, preserving refusals and unattempted cases separately."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(folder):
    seal = folder/'registration.json'
    plan = json.loads(seal.read_bytes())['plan']
    cases = {}
    for case in plan['order']:
        decision, run = (folder/case/name for name in ('decision.json', 'run.json'))
        if not decision.exists():
            cases[case] = dict(status='unscored' if (folder/case).exists() else 'not_run', passed=False)
            continue
        d, r = (json.loads(p.read_bytes()) for p in (decision, run))
        if d['run_sha256'] != digest(run) or r['registration_sha256'] != digest(seal) or d['case'] != case:
            raise ValueError('unbound case: '+case)
        cases[case] = dict(status='pass' if d['passed'] else 'fail', decision_sha256=digest(decision),
                           **{k:d.get(k) for k in ('passed','state','reason','mechanically_safe','target',
                                                    'closures','prefix_mm','partial_mm','torn')},
                           camera=r['camera'], pulls_m=[p['step_m'] for p in r['traction']],
                           deficits_m=[s['deficit_m'] for s in r['load']], event=r['event'])
    return dict(protocol=plan['id'], registration_sha256=digest(seal), cases=cases,
                passed=sum(c['passed'] for c in cases.values()), all_passed=all(c['passed'] for c in cases.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='existing matrix root')
    args = p.parse_args()
    matrix = summarize(args.out)
    with (args.out/'matrix.json').open('x', encoding='utf8', newline='\n') as stream:
        json.dump(matrix, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"{matrix['passed']}/{len(matrix['cases'])} registered development cases pass")
    raise SystemExit(0 if matrix['all_passed'] else 1)
