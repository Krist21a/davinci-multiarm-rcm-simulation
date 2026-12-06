"""Pre-registered read-only RGB-D screen; no simulator or structural sidecar."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/s) for s in ('task','vision','learn','build')]
import m6_hinge_support as support
from m6_hinge_feedback import deficit
from preflight_m5_v3_fixture_v1 import load, write
from simtools import sha256

SPEC = ROOT/'config/task/m6_hinge_support_v3.json'
PARENT = ROOT/'validation/task/m6_hinge_dev_v2'


def screen(out):
    tc = load(PARENT/'registration.json')['plan']['traction']
    out.mkdir(exist_ok=False)
    runs = {c:PARENT/c/'run.json' for c in ('nominal','relax_large')}
    write(out/'registration.json', dict(plan=load(SPEC), traction=tc, input_hashes={
          p.relative_to(ROOT).as_posix():sha256(p) for p in (SPEC, Path(__file__).resolve(),
          Path(support.__file__), PARENT/'registration.json', *runs.values())}))
    cases = {}
    for c, p in runs.items():
        r = load(p)
        selected = {s['tick'] for s in r['load']} | {1}
        baseline, errors = None, {}
        for m in sorted(r['captures'].values(), key=lambda m:m['tick']):
            if m['tick'] not in selected:
                continue
            file = p.parent/m['file']
            if sha256(file) != m['sha256']:
                raise ValueError('unbound exposure')
            with np.load(file) as a:
                f = SimpleNamespace(**{k:a[k] for k in ('rgb','depth','far','focal')})
            seen = support.contact_chords(f, tc['station_rows'])
            if baseline is None:
                baseline = seen
                rgb = f.rgb.copy()
                rgb[(rgb[:,:,0]==0)&(rgb[:,:,2]==0)] = 0
                if support.contact_chords(SimpleNamespace(**dict(vars(f),rgb=rgb)), tc['station_rows']):
                    raise ValueError('missing contact accepted')
            try:
                error = deficit(baseline, seen, tc)
                reason = None
            except ValueError as exc:
                error, reason = None, str(exc)
            errors[m['tick']] = dict(spans_m=seen, deficit_m=error, reason=reason)
        cases[c] = errors
    limit = tc['deadband_m']
    nominal = list(cases['nominal'].values())
    e = cases['relax_large'][11]['deficit_m']
    gates = dict(nominal=len(nominal)==5 and all(d['deficit_m'] is not None and abs(d['deficit_m'])<=limit
                 for d in nominal), relax_large=e is not None and e>limit, blank_contact=True)
    write(out/'decision.json', dict(registration_sha256=sha256(out/'registration.json'), passed=all(gates.values()),
                                    gates=gates, cases=cases))
    print(gates, {c:[v['deficit_m'] for v in errors.values()] for c,errors in cases.items()}, flush=True)
    return all(gates.values())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    raise SystemExit(0 if screen(p.parse_args().out) else 1)
