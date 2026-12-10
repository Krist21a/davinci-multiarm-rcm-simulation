"""User-signed World B v3 amendment. Registration precedes any simulator launch."""
from collections import Counter
import math
import os
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

import stage2_d2_protocol_v2 as v2
from stage2_d2_protocol_v2 import BANDS, CASES, CYCLE, DRAFT, PARENT, ROOT, SIGNED, WORK
from stage2_d2_protocol_v2 import envelope_goal, frame_seeds, parent, put, read, sha


if not __debug__:
    raise RuntimeError('assertion-enabled interpreter required for frozen guards')

PROTO = ROOT/'config/learn/markerless_stage2_d2_v3_registered.json'
OUT = v2.OUT.with_name('d2_v3')
DIAG = v2.OUT.with_name('d2_v2_diag')
STORE = v2.STORE.with_name('markerless_stage2_d2_v3')
PFSTORE = v2.STORE.with_name('markerless_stage2_d2_preflight_v3')
PORTS = (25010, 25011, 25012, 25013)
LOW = np.array([-2., -1.5, .078])
HIGH = np.array([4.5, 4.5, .088])
SIZES = dict(v2.SIZES, D2_preflight=(10, 243000))
SAFE = ROOT/'validation/safety'
SAFETY_OUTPUTS = {SAFE/(n+'_markerless_stage2_u2_v3.json')
                  for n in ('regressions', 'learning_tests', 'fsm_unit_coverage')}
U2 = '08f3af2c65f603b6fd683386fe6def84db25560a607d931503648284587033fa'
DIAG_PIN = 'cb2c2c46ee62635c64e167e32d01367f3b6056a87d31dcc1aaec53d0a563f213'
V2_PIN = 'b1c0f6d2f58088c7fe553b4b36677bdf6f9355d4b309ef11a861038928e53b6f'
SIGNED_PINS = {p.relative_to(ROOT).as_posix(): h for p, h in (
    (parent.PROTO, DRAFT), (v2.PROTO, V2_PIN), (PARENT, SIGNED),
    (v2.OUT/'delivery_manifest.json', U2), (DIAG/'bounds_diag.json', DIAG_PIN))}
GATES = {'infrastructure', 'zero_marker', 'actual_8_9_10', 'relax', 'corner_sensor', 'all_interlocks'}
SCRIPTS = ('stage2_d2_protocol_v3', 'stage2_world_b_driver_v3', 'collect_markerless_stage2_d2_v3',
           'audit_markerless_stage2_d2_v3', 'stage2_d2_closeout_v3', 'test_stage2_d2_v3_learning')
_locked = False


def sources():
    files = [ROOT/'scripts/learn'/(n+'.py') for n in SCRIPTS] + [ROOT/'scripts/tests/test_stage2_d2_v3.py']
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def audit_event(ev, args):
    if ev == 'stage2.resolve_split':
        if type(args[0]) is not str or args[0] not in SIZES:
            raise PermissionError('closed split: no path or seed resolution')
        return
    if ev not in ('open', 'os.scandir', 'os.listdir', 'os.rename', 'os.mkdir', 'os.remove',
                  'os.rmdir', 'os.truncate', 'os.chdir', 'os.link', 'os.symlink'):
        return
    for item in args[:2 if ev in ('os.rename', 'os.link', 'os.symlink') else 1]:
        if not isinstance(item, (str, bytes, os.PathLike)):
            continue
        parts = Path(os.fsdecode(item)).parts
        if {s.casefold() for s in parts} & {'h1_holdout', 'holdout_h1', 'h2_confirm', 'd_train', 'd_cal', 'd_val'}:
            raise PermissionError('closed split')
        p = Path(os.path.abspath(os.fsdecode(item)))
        writing = (args[2] & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC)
                   if ev == 'open' else ev not in ('os.listdir', 'os.scandir', 'os.chdir'))
        if not writing:
            continue
        if p.is_relative_to(ROOT):
            if p == PROTO and ev == 'open' and args[2] & os.O_EXCL:
                continue
            if p in SAFETY_OUTPUTS and ev == 'open' and not p.exists() or p == SAFE and ev == 'os.mkdir':
                continue
            if p.is_relative_to(OUT) and ev in ('open', 'os.mkdir', 'os.rename'):
                continue
            raise PermissionError('frozen repository write')
        if p.drive.casefold() == STORE.drive.casefold() and not (
                p.is_relative_to(STORE) or p.is_relative_to(PFSTORE)):
            raise PermissionError('frozen external data write')


def lock():
    global _locked
    if not _locked:
        sys.addaudithook(audit_event)
        _locked = True


def split_ok(k):
    sys.audit('stage2.resolve_split', k)
    if type(k) is not str or k not in SIZES:
        raise PermissionError('unauthorized split')
    return k


def pull_steps(delta, *, initial):
    if initial and delta == -.0015:
        return 5
    if not initial and math.isfinite(delta) and delta > 0:
        return math.ceil(delta/.00015)
    raise ValueError('not a registered relaxation step')


def unauthorized(m):
    allowed = ('dataset_label', 'scenario_injection', 'retractor_planning', 'safety_monitor')
    return m['truth_count'] - sum(sum(v.values()) for k, v in m['truth'].items() if k in allowed)


def publish_manifest(path, data):
    # On Windows rename, unlike replace, refuses to overwrite an existing destination.
    tmp = path.with_suffix('.tmp')
    assert not path.exists()
    put(tmp, data)
    os.rename(tmp, path)


def verify_parents():
    assert all(sha(ROOT/n) == h for n, h in SIGNED_PINS.items())
    v2.verify_parents()
    seal = read(v2.OUT/'delivery_manifest.json')
    assert all(sha(ROOT/n) == h for n, h in seal['sha256'].items())
    b = read(DIAG/'bounds_diag.json')
    assert b['integrity_complete'] and b['largest_tested_passing_yaw_max'] == 4.5
    assert read(DIAG/'receipt.json') == dict(bounds_diag_sha256=DIAG_PIN, source_sha256=b['script_sha256'])
    assert sha(ROOT/'scripts/learn/diag_stage2_world_b_bounds_v1.py') == b['script_sha256']
    assert sha(DIAG/'plan.json') == b['plan_sha256']
    assert all(sha(DIAG/(n+'.json')) == h for n, h in b['case_sha256'].items())
    assert {p.name for p in DIAG.iterdir()} == {'bounds_diag.json', 'plan.json', 'receipt.json',
                                                 *(n+'.json' for n in b['case_sha256'])}
    ramp = [r for r in b['relaxation_matrix'] if r['mode'] == 'ramped_1p5']
    assert len(ramp) == 4 and {r['guide_band_m'] for r in ramp} == set(BANDS)
    assert all(r['outcome'] == 'complete' and r['final_guard'] and r['final_gaps_within_0p12'] for r in ramp)


def plan(k):
    split_ok(k)
    # Execute the sealed deterministic allocator with v3 constants in a private
    # namespace. Do not patch v2 globals or choose a seed from a physical result.
    return FunctionType(v2.plan.__code__, dict(v2.plan.__globals__, SIZES=SIZES, LOW=LOW,
                                               HIGH=HIGH, split_ok=split_ok), 'v3_plan')(k)


def validate_table(table, previous):
    assert set(table) == set(SIZES)
    appearances, seeds = set(), set()
    for k, (n, base) in SIZES.items():
        rows = table[k]
        assert [e['seed'] for e in rows] == list(range(base, base+n))
        assert Counter(e['terminal_target_mm'] for e in rows) == Counter(CYCLE*(n//10))
        if k == 'D2_preflight':
            assert [e['terminal_target_mm'] for e in rows] == list(CYCLE)
            assert [e['ecm_work_ep'] for e in rows[:8]] == [
                [float((LOW, HIGH)[(i >> j) & 1][j]) for j in range(3)] for i in range(8)]
            assert all(e['ecm_work_ep'] == WORK for e in rows[8:])
        else:
            cells = Counter((e['guide_band_m'], e['scenario']) for e in rows)
            assert all(cells[b,c] == n//20 for b in BANDS for c in CASES)
            for new, old in zip(rows, previous[k], strict=True):
                assert new.keys() == old.keys()
                assert all(new[key] == old[key] for key in old
                           if key not in ('ecm_work_ep', 'bias_views', 'parallax_q'))
                assert new['ecm_work_ep'][1:] == old['ecm_work_ep'][1:]
        for e in rows:
            assert e['seed'] not in seeds and e['appearance_seed'] not in appearances
            seeds.add(e['seed']); appearances.add(e['appearance_seed'])
            for view in [e['ecm_work_ep'], *e['bias_views'], *([e['parallax_q']] if e['parallax_q'] else [])]:
                assert np.all(LOW <= view) and np.all(view <= HIGH)


def register():
    lock()
    verify_parents()
    assert not any(p.exists() for p in (PROTO, OUT, STORE, PFSTORE, *SAFETY_OUTPUTS))
    old = read(v2.PROTO)
    table = {k: plan(k) for k in SIZES}
    validate_table(table, old['d2']['plan'])
    old.update(id='markerless_stage2_d2_v3_registered', status='REGISTERED_BY_USER',
        signed_parent_sha256=SIGNED_PINS, source_sha256=sources(), hard_stop='S2-U2 v3',
        signed_scope='Only the +4.5 degree yaw bound and ramped full-amplitude injection are revised. New preflight seed block. No confirmation, training, calibration or online control.',
        relax_injection=dict(mode='ramped_1p5', arm_order=['psm1','psm3'], rounds=5,
            per_arm_per_round_m=-.0003, per_arm_total_m=-.0015, max_recovery_step_m=.00015,
            distinction='The old abrupt_1p5 issued the whole displacement to each arm in order. Five alternating guarded rounds have the same final travel, but different transient spring strains. The diagnostic measured outer (1,22) deficits of 2.87-2.98 mm on its four fixed two-bite states, not a general guarantee.'),
        tear='Unchanged frozen Lua: L/rest > 1.5 (engineering strain > 0.50).',
        calibration_usable='Whole trajectory, not frames: complete or finished_off_target, positive complete paired closed-entrance exposure sequence, hashes/labels/FK/marker/guards/purposes verified, prescribed disturbance captures present. Require all planned relax offsets and command trace, not a particular gap value or requested prefix. Count >=19 separately per guide. No fitting or calibration.')
    old['camera']['work_envelope']['yaw_deg'] = [float(LOW[0]), float(HIGH[0])]
    old['d2'].update(active=True, root=STORE.as_posix(), preflight_root=PFSTORE.as_posix(),
                     splits={k: dict(n=n, seed_base=b) for k,(n,b) in SIZES.items()}, plan=table)
    old['parent_sha256'].update(SIGNED_PINS)
    OUT.mkdir(exist_ok=False)
    put(PROTO, old)
    put(OUT/'registration.json', dict(protocol_sha256=sha(PROTO), source_sha256=old['source_sha256'],
                                      signed_parent_sha256=SIGNED_PINS))
    print('registered', sha(PROTO), flush=True)


def registered_pin():
    pin = sha(PROTO)
    rec = read(OUT/'registration.json')
    assert rec['protocol_sha256'] == pin and rec['signed_parent_sha256'] == SIGNED_PINS
    assert rec['source_sha256'] == sources() == read(PROTO)['source_sha256']
    return pin


def positive_receipt(pin):
    p = OUT/'preflight_audit.json'
    a = read(p)
    receipt = read(OUT/'preflight_receipt.json')
    if not (receipt == dict(sha256=sha(p), passed=True) and a['passed'] is True
            and a['protocol_sha256'] == pin and set(a['gates']) == GATES
            and all(v is True for v in a['gates'].values()) and a['expected'] == len(a['episodes']) == 10):
        raise PermissionError('full collection denied: no matching six-gate preflight')
    return receipt


if __name__ == '__main__':
    register()
