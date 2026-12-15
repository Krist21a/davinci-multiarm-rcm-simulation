"""Audit a new WORK observation during a 15-step interval. All motion remains hypothetical."""
import argparse
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_sag_hold as hold
from phase4_sag_hold import (read, write, require, sha, entry, check, sag, readers, lip)
import run_phase4_sag_refresh as trial
from run_phase4_sag_refresh import OUT, HOME, SLOTS, KEYS

LIGHT, ESTIMATES = OUT/'optical', OUT/'estimates'


@contextmanager
def layout():
    with trial.layout(), patch.multiple(hold, OUT=OUT, LIGHT=LIGHT, ESTIMATES=ESTIMATES), hold.layout():
        yield


def same_motion(slot):
    old = read(trial.PREVIOUS/'finish.json')['slots'][slot]
    files = [root/slot/'support.npz' for root in (trial.ORIGINAL, OUT)]
    require(sha(files[0]) == old['support'], 'changed historical grip')
    with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
        x, y = a['nodes'], b['nodes']
        ta, tb = a['tcp'], b['tcp']
        require(len(x) == len(ta) == 477 and x.shape == y.shape and ta.shape == tb.shape
                and ta.shape[1:] == (2,3,4) and x.shape[-1] == 3, 'different support arrays')
        d = float(1000.*np.linalg.norm(x-y,axis=-1).max())
        t = float(1000.*np.linalg.norm(ta[:,:,:,3]-tb[:,:,:,3],axis=-1).max())
        require(max(d,t) <= .00001 and np.allclose(ta[:,:,:,:3], tb[:,:,:,:3], rtol=0., atol=1.e-8),
                'different motion')
        return dict(node_mm=d, tcp_mm=t)


def window(targets, original, refresh):
    """At the boundary both old and new readings must be usable. No free transition."""
    target = sag.projection.array(targets, (16,3))
    result = dict(fixed=False, passed=False, complete=False)
    if original is None:
        return result
    first = sag.projection.array(original, (3,))
    fixed = np.linalg.norm(target-first,axis=1)
    result.update(fixed=bool(fixed.max() < .05), fixed_mm=fixed.tolist())
    if refresh is None:
        return result
    second = sag.projection.array(refresh, (3,))
    later = np.linalg.norm(target[8:]-second,axis=1)
    change = float(np.linalg.norm(second-first))
    worst = float(max(fixed[:9].max(),later.max()))
    result.update(complete=True, updated_mm=later.tolist(), change_mm=change, worst_mm=worst,
                  passed=bool(worst < .05 and change < .05))
    return result


def score_slot(slot):
    folder = OUT/slot
    frame, log, nodes, track, support = hold.physical(slot)
    agreement = same_motion(slot)
    config = sag.reach.constants()
    initial = np.asarray(read(folder/'uncut.json'))
    images, estimates = [read(d/(slot+'.json')) for d in (LIGHT, ESTIMATES)]
    rows, positions, comparisons = [], [], []
    for i,stop in enumerate(log['stops']):
        k, step = stop['key'], stop['step']
        photo, pred = images[k], estimates[k]
        require(k == KEYS[i] and np.allclose(pred['joints'], estimates[KEYS[0]]['joints'], atol=1.e-6, rtol=0.)
                and abs(track[step]['time_s']-log['captures'][k]['stamp']) < 1.e-8, 'different pose or time')
        row = check.assess(config, folder, log, k, photo, pred, frame, initial)
        if not photo['blade']['issue']:
            obs = photo['blade']['call']['observation']
            require(obs['uncut_hypothesis'] and len(obs['chart']['levels_px']) == 19, 'changed reader')
        xyz = None
        if pred['compatible']:
            q = sag.projection.array(pred['optical']['q'], (6,))
            xyz = 1000.*config[0].pose(q)[:,3]
        positions.append(xyz)
        rows.append(dict(row, index=stop['index'], tick=stop['tick'], step=step,
                         material=sag.material(nodes[step],frame)))
    for i in (0,1,3,4,6,7):
        first, second = rows[i:i+2]
        step = first['step']
        require(first['index'] == second['index'] == i//3 and second['step'] == step+8
                and step+15 <= log['holds'][i//3]['end'], 'window crossed a plateau')
        targets = 500.*(nodes[step:step+16,2,11]+nodes[step:step+16,3,12])-3.10*frame[1]
        timing = window(targets, positions[i], positions[i+1])
        comparisons.append(dict(first=first['key'], second=second['key'], timing=timing))
    return dict(support=support, agreement=agreement, rows=rows, comparisons=comparisons)


def audit(timing, first, second):
    if not first['compatible']:
        require(timing == dict(fixed=False,passed=False,complete=False), 'missing first pose')
        return False, False
    fixed = sag.projection.array(timing['fixed_mm'], (16,))
    require(min(fixed) >= 0. and timing['fixed'] == bool(max(fixed) < .05)
            and abs(fixed[0]-first['stage']['error_mm']) < 1.e-9, 'wrong initial position')
    old = first['ok'] and timing['fixed']
    require(timing['complete'] == second['compatible'], 'unmatched refresh')
    if not timing['complete']:
        require(not timing['passed'] and 'updated_mm' not in timing, 'missing refresh')
        return old, False
    later = sag.projection.array(timing['updated_mm'], (8,))
    worst = max(max(fixed[:9]), max(later))
    distance = timing['change_mm']
    require(min(later) >= 0. and abs(later[0]-second['stage']['error_mm']) < 1.e-9
            and worst == timing['worst_mm'] and np.isfinite(distance) and distance >= 0.
            and abs(fixed[8]-later[0])-1.e-9 <= distance <= fixed[8]+later[0]+1.e-9
            and timing['passed'] == bool(worst < .05 and distance < .05), 'wrong boundary or curve')
    return old, first['ok'] and second['ok'] and timing['passed']


def summarize(data):
    require(list(data) == SLOTS, 'wrong groups')
    photos, coverage, groups = set(), {}, {30:[], 38:[]}
    good = wrong = 0
    for slot, sample in data.items():
        rows = sample['rows']
        require([(r['slot'],r['index'],r['tick'],r['key']) for r in rows] ==
                [(slot,i//3,[30,38,46][i%3],KEYS[i]) for i in range(9)]
                and len(sample['comparisons']) == 6 and sample['support']['steps'] == 477
                and max(sample['agreement'].values()) <= .00001, 'incomplete trial')
        photos.update(r['sha256'] for r in rows)
        good += sum(r['ok'] for r in rows)
        wrong += sum(r['compatible'] and not r['ok'] for r in rows)
        sag_mm = [r['material']['target_mm'] for r in rows if r['tick'] == 38]
        require(np.isfinite(sag_mm).all(), 'invalid deflection')
        coverage[slot] = bool(sag_mm[1] >= .50 and sag_mm[1]-sag_mm[0] >= .30)
        for item,i in zip(sample['comparisons'], (0,1,3,4,6,7), strict=True):
            a,b = rows[i:i+2]
            require(item['first'] == a['key'] and item['second'] == b['key']
                    and b['step'] == a['step']+8, 'incorrect pair')
            time = item['timing']
            old,new = audit(time,a,b)
            groups[a['tick']].append((old,new,time))
    require(len(photos) == 18, 'reused shutter')
    windows = {}
    for tick, group in groups.items():
        valid = [t for _,_,t in group if t['complete']]
        windows[str(tick)] = dict(n=len(group), valid=len(valid), fixed=sum(a for a,_,_ in group),
                                  held=sum(b for _,b,_ in group), gained=sum(b and not a for a,b,_ in group),
                                  lost=sum(a and not b for a,b,_ in group),
                                  fixed_max_mm=max((max(t['fixed_mm']) for _,_,t in group
                                                    if 'fixed_mm' in t), default=None),
                                  max_mm=max((t['worst_mm'] for t in valid), default=None),
                                  change_mm=max((t['change_mm'] for t in valid), default=None))
    covered = all(coverage.values())
    passed = covered and good == 18 and wrong == 0 and windows['38']['held'] == 6 and not any(
        v['lost'] for v in windows.values())
    return dict(n=18, spatial=good, incorrect=wrong, coverage=coverage, windows=windows, passed=passed,
                status='INSUFFICIENT_SAG' if not covered else 'PASS' if passed else 'FAIL')


def verify(pin):
    optical = readers.verify(ESTIMATES,pin)['optical']
    plan = readers.verify(LIGHT,optical)
    require(plan == hold.setup(plan['capture']) and read(OUT/'start.json') == trial.registration()[0],
            'changed inputs')
    return dict(capture=plan['capture'], optical=optical, lock=pin)


def score(pin):
    registration = verify(pin)
    data = {slot:score_slot(slot) for slot in SLOTS}
    report = summarize(data)
    require(verify(pin) == registration, 'inputs changed')
    write(ESTIMATES/'scores.json', data)
    write(ESTIMATES/'summary.json', dict(**report, **registration, scores=sha(ESTIMATES/'scores.json'),
          new_families=0, online=False, qualification=False, closure_authority=False,
          proposed_stage_executed=False))
    print('summary', sha(ESTIMATES/'summary.json'), report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('observe','project','score'))
    parser.add_argument('--pin', required=True)
    args = parser.parse_args()
    with layout():
        dict(observe=hold.observe, project=hold.project, score=score)[args.action](args.pin)
