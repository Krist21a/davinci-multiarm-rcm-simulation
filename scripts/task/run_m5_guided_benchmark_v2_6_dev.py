"""Run one case of the opt-in +3 degree station-alignment development pair."""
import argparse
import json
from pathlib import Path

import run_m5_guided_benchmark_v2_5 as parent
from m5_guided_station_control_v1 import install_station_alignment
from run_cut_task import REPO, add_arguments, sha256

ID = 'm5_guided_benchmark_v2_6_dev'
SPEC = REPO/f'config/task/{ID}.json'
DATA = REPO/'validation/task'
OFFLINE = DATA/'m5_guided_station_depth_v2/decision.json'
RETURN = DATA/'m5_guided_return_stations_v1/decision.json'
STATIONS = REPO/'config/task/m5_guided_work_stations_v1.json'
REGRESSIONS = REPO/f'validation/safety/regressions_{ID}.json'
SCORER = REPO/f'scripts/analysis/score_{ID}.py'
ORDER = parent.ORDER[:2]


def load(p):
    return json.loads(p.read_bytes())


def run(a):
    plan = load(SPEC)
    if (plan['id'] != ID or tuple(plan['case_order']) != ORDER or a.case not in ORDER
            or plan['initial_view'] != [3., 0., .08]
            or (plan['max_recorded_waypoints'], plan['review_advance_cap_m'], plan['absolute_limit_m'],
                plan['maximum_station_shift_m']) != (8, .002, .01, .0015)):
        raise ValueError('unregistered positive-only scope')
    previous = RETURN.with_name('registration.json')
    pins = load(previous)['sources']
    if (sha256(OFFLINE) != plan['station_replay_sha256'] or not load(OFFLINE)['qualified']
            or sha256(RETURN) != plan['return_probe_sha256'] or not load(RETURN)['passed']
            or any(sha256(REPO/k) != h for k, h in pins.items())):
        raise ValueError('sealed station qualification changed')
    checked = load(REGRESSIONS)
    if not checked['success'] or checked['failures'] or checked['errors'] or checked['skipped']:
        raise ValueError('passing offline regressions are required')
    files = (SPEC, Path(__file__).resolve(), OFFLINE, RETURN, previous, STATIONS, REGRESSIONS, SCORER,
             REPO/'scripts/task/m5_guided_station_control_v1.py',
             REPO/'scripts/tests/test_m5_guided_station_control_v1.py',
             REPO/'scripts/vision/m5_guided_station_alignment_v1.py',
             REPO/'scripts/vision/m5_retained_print_v7.py',
             REPO/'scripts/vision/indexed_reference.py',
             REPO/'scripts/vision/bilateral_surface.py',
             *(REPO/k for k in pins))
    for p in files:
        key = p.relative_to(REPO).as_posix()
        if key.startswith(('scripts/', 'src/', 'config/')) and checked['source_sha256'].get(key) != sha256(p):
            raise ValueError('source changed since regressions: '+key)
    base = parent.parent.register(a.out, ID, files)
    reg = sha256(a.out/'registration.json')
    if a.case == ORDER[1]:
        first = load(a.out/'nominal.json')
        if first['registration_sha256'] != reg or first['error'] or first['cleanup_error']:
            raise ValueError('nominal did not run under same registration')
    spec = load(STATIONS)
    return parent.run_case(a, plan, base, reg,
                           instrument=lambda w: install_station_alignment(w, spec, plan['maximum_station_shift_m']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    p.add_argument('--case', choices=ORDER, required=True)
    for k in ('out', 'evidence-out'):
        p.add_argument('--'+k, type=Path, required=True)
    raise SystemExit(run(p.parse_args()))
