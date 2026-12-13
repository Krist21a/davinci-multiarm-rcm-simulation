"""Exercise the opt-in receipt and terminal stop on the two archived entrance batches and real bites."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import phase3_first_receipt as gate
from phase3_first_receipt import shadow, live, check
from run_phase3_shadow_cut import ROOT, base, optics
import verify_phase3_entrance_wall as full
import verify_phase3_entrance_partial as shifted

SPEC = ROOT/'config/task/phase3_first_receipt_v1.json'
ARCHIVE = ROOT/'validation/task'
SHADOW = ARCHIVE/'phase3_shadow_cut_v1/summary.json'
ENTRANCE = ARCHIVE/'phase3_entrance_wall_v1/summary.json'
PARTIAL = ARCHIVE/'phase3_entrance_partial_v1/summary.json'


def registration():
    spec = base.load(SPEC)
    old = base.load(optics.verify(SHADOW, spec['shadow_sha256']))
    a = base.load(optics.verify(ENTRANCE, spec['entrance_sha256']))
    b = base.load(optics.verify(PARTIAL, spec['partial_sha256']))
    check(old['shadow_verified'] == 5 and old['shadow_passed'] and b['parent_sha256'] == spec['entrance_sha256']
          and all(not d['controller_authorized'] for d in (a, b, old)), 'unqualified prior results')
    for doc, totals in ((a, full.totals), (b, shifted.totals)):
        check(doc['passed'] and all(doc[k] == v for k, v in totals(doc['cases']).items()), 'incomplete controls')
        for path, digest in doc['sources'].items():
            optics.verify(ROOT/path, digest)
    schedule = []
    for r in old['cases']:
        for key in ('002_review', '006_review'):
            observation = r['observations'][key]
            post = key == '006_review'
            check(observation['verified'] and observation['exact'] == post, 'unverified actual frame')
            schedule.append(dict(batch='bite', name=r['name'], view=key, sha256=observation['frame_sha256'],
                                 expected=post))
    for r, pair in zip(a['cases'], b['cases'], strict=True):
        check(r['name'] == pair['name'] and r['mask'] == pair['mask'] and pair['partial'] and pair['matched']
              and r['result_sha256'] == pair['parent_result_sha256'], 'mismatched controls')
        for key in ('clear', 'across', 'tip', 'away'):
            schedule.append(dict(batch='entrance', name=r['name'], view=key, sha256=r['views'][key]['sha256'],
                                 expected=r['mask'] == 63 and key in ('clear', 'away')))
        schedule.append(dict(batch='partial', name=r['name'], view='tip',
                             sha256=pair['views']['tip']['sha256'], expected=False))
    check(len(schedule) == 85 and sum(r['expected'] for r in schedule) == 15, 'wrong replay schedule')
    sources = [SPEC, Path(__file__), Path(gate.__file__), Path(gate.controller.__file__), Path(live.__file__),
               Path(gate.cut.__file__), Path(shadow.native.__file__), Path(shadow.native.split.__file__),
               Path(shadow.native.split.reader.__file__), Path(full.__file__), Path(shifted.__file__)]
    return dict(protocol=spec, schedule=schedule,
                registrations={k: d['registration_sha256'] for k, d in zip(
                    ('bite', 'entrance', 'partial'), (old, a, b), strict=True)},
                sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in sources})


def stationary_port(digest):
    # Common synthetic context for every exposure, independent of the label and its origin.
    port = object.__new__(gate.FirstPort)
    port.optics = SimpleNamespace(phase='006_review')
    port.alt, port.closures = False, 1
    port.stationary = lambda: True
    q = [0.]*6
    meta = dict(tick=6, closed=True, closures=1, alternate=False, shutter=False, sigma=0.,
                fov_deg=20, ecm=[0., 4.5, .088], moves=5, q=q, sha256=digest)
    port.report = dict(captures={k: meta if k == '006_review' else {} for k in gate.STEPS},
                       receipts={'002_review': dict(prior=None, verdict='UNCUT', prefix=0, alternate=False)},
                       trace=[dict(state='READ', prefix=0, bites=1, tick=5)], matched_preview='synthetic',
                       moves=[dict(q=q, accepted=True, closed=i != 2) for i in range(5)], entrance_q=q)
    return port


def terminal(frame, digest):
    port = stationary_port(digest)
    with gate.installed():
        decision = gate.controller.receipt(frame, 0, 0.)
        try:
            port.log_receipt(0, *decision)
        except live.FirstReview:
            check(decision == gate.CONFIRMED, 'wrong confirmation')
        except ValueError as exc:
            check(str(exc) == 'first optical review refused' and decision == gate.REFUSED, 'unexpected refusal')
        else:
            raise ValueError('continued after first receipt')
    record = port.report['first_review']
    check(record['frame_sha256'] == digest and not record['command_permitted']
          and len(port.report['moves']) == 5, 'unbound stop')
    return decision == gate.CONFIRMED


def score(job):
    path, row = job
    try:
        with np.load(optics.verify(path, row['sha256']), allow_pickle=False) as f:
            frame = SimpleNamespace(rgb=f['rgb'], depth=f['depth'], far=float(f['far']))
        confirmed = terminal(frame, row['sha256'])
        return dict(**row, confirmed=confirmed, passed=confirmed == row['expected'])
    except Exception as exc:
        return dict(**row, confirmed=None, passed=False, error=str(exc))


def totals(rows):
    return dict(scheduled=len(rows), confirmed=sum(r['confirmed'] is True for r in rows),
                refused=sum(r['confirmed'] is False for r in rows),
                failed=sum(not r['passed'] for r in rows),
                passed=len(rows) == 85 and all(r['passed'] and r['confirmed'] is r['expected'] for r in rows))


def verify(roots, out, workers):
    plan = registration()
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', plan)
    for key, pin in plan['registrations'].items():
        optics.verify(roots[key]/'registration.json', pin)
    jobs = []
    for row in plan['schedule']:
        leaf = row['view']+'.npz' if row['batch'] == 'bite' else row['view']+'/native_review.npz'
        jobs.append((roots[row['batch']]/row['name']/leaf, row))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(score, jobs))
    doc = dict(id=plan['protocol']['id'], registration_sha256=base.sha256(out/'registration.json'),
               sources=plan['sources'], controller_authorized=False, cases=rows, **totals(rows))
    base.write(out/'summary.json', doc)
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('bite', 'entrance', 'partial'):
        p.add_argument(name, type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1, choices=range(1, 5))
    args = p.parse_args()
    result = verify(vars(args), args.out, args.workers)
    print(totals(result['cases']))
    raise SystemExit(0 if result['passed'] else 1)
