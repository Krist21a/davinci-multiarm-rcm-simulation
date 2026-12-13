"""Audit native defect fixtures, then score the unchanged RGB-D candidate offline."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_native_wall as native
from run_phase3_native_wall import base, check, first, optics, pilot, split

screen = split.screen
monitor = pilot.live.monitor


def support(folder, r, expected):
    cfg = base.load(base.BASE)
    thickness = r['grip']['layer_m']
    n = cfg['grasp']['min_nodes']
    bands = cfg['tension']
    refs = {a: monitor.reference(c) for a, c in r['checkpoints']['closed']['contacts'].items()}
    retained = {a: set(c) for a, c in refs.items()}
    minimum = {a: 999 for a in refs}
    with np.load(optics.verify(folder/'support.npz', r['support_sha256']), allow_pickle=False) as raw:
        nodes, tcp, u, v = (raw[k] for k in ('nodes', 'tcp', 'u', 'v'))
    check(len(nodes) == len(tcp) == len(r['monitor']) == len(r['tracking']) == 158
          and first.digest(nodes, tcp, u, v, 128) == expected, 'preload or hold mismatch')
    for i, (xyz, pose, entry, log) in enumerate(zip(nodes, tcp, r['monitor'], r['tracking'], strict=True)):
        check(log['phase'] == ('preload' if i < 128 else 'native_control')
              and log['tick'] == (i+1 if i < 128 else i-127)
              and not entry['closures'] and not log['closures'] and entry['time_s'] == log['time_s']
              and bands['low_strain'] <= log['strain'] <= bands['high_strain'], 'monitor sequence')
        points = pilot.parent.policy.supports(xyz, entry['contacts'], u, v, thickness)
        for k, (arm, sign) in enumerate(first.cut.SIDES.items()):
            health = monitor.measure(xyz, pose[k], entry['contacts'][arm], refs[arm], retained[arm],
                                     sign*u, v, 0 if sign == 1 else -1, thickness, n, 2.5,
                                     r['recovery']['slip_mm'])
            check(health['state'] == entry['health'][arm]['state'] == 'stable', 'support lost')
            retained[arm].intersection_update(health['retained'])
            minimum[arm] = min(minimum[arm], len(points[arm]))
    check(min(minimum.values()) >= 2 and all(len(ids) >= n for ids in retained.values()),
          'missing continuous contact')
    return dict(steps=len(nodes), min_deep_nodes=minimum, retained={a: len(c) for a, c in retained.items()})


def structural(folder, r, data, mask):
    original = base.load(optics.verify(folder/'uncut.json', data['uncut_sha256']))
    initial = base.load(optics.verify(folder/'initialized.json', data['initialized_sha256']))
    final = base.load(optics.verify(folder/'final.json', r['final_sha256']))
    native.check_table(original, 0)
    lost = native.check_table(initial, mask)
    stats = r['tissue']
    check(initial == final and not stats['torn'] and not stats['torn_events'] and not stats['cut']
          and not stats['cut_events'] and stats['alive']+lost == stats['constraints']
          and stats['constraints'] == len(screen.seam_damage_v2.KEYS), 'control changed')
    state = screen.seam_damage_v2.DamageBaseline(original).score(final)
    return [('OPEN', 'PARTIAL', 'INTACT')[sum(f)] for f in state['faces'][:5]]


def classify(rgb, depth, far, positive):
    # The candidate has no access to the fixture name, bond table, or camera transform.
    cropped = screen.crop(rgb, depth)
    with patch.object(split.reader, 'row_evidence', split.row_evidence):
        image = split.reader.measure(*cropped, far)
        ablations = split.ablate(*cropped, far) if positive else {}
    return image, {k: dict(states=m['states'], candidate=m['candidate']) for k, m in ablations.items()}


def assess(folder, r, batch, pin):
    name = folder.name
    slot = batch['slots'][name]
    mask = slot['mask']
    preload = batch['native']['preloads'][slot['source']]
    data = base.load(optics.verify(folder/'run.json', r['run_sha256']))
    protocol = base.load(folder/'protocol.json')
    check(data['slot'] == name and data['control'] == slot and data['mode'] == 'native_control'
          and protocol['batch_sha256'] == data['registration_sha256'] == r['batch_sha256'] == pin
          and protocol['grip'] == r['grip'] and preload == data['preload_sha256'] == r['expected_preload']
          and r['dedicated']['exited'] and r['dedicated']['ports_free']
          and r['outcome'] == 'completed' and r['passed'] and not data['closures']
          and not data['moves'] and not r['moves'] and not r['events'] and not r['decisions'],
          'invalid acquisition record')
    check(len(r['rcm']) == 4 and all(not a['failures'] and not a['collision_blocks']
          and a['max_drift_m'] <= .0005 for a in r['rcm']), 'arm fault')
    expected = structural(folder, r, data, mask)
    history = support(folder, r, preload)
    record = data['image']
    reference = screen.run.pose(batch['native']['review'], screen.run.rig(),
                                base.load(screen.run.PLAN)['camera_frame_world'])
    with np.load(optics.verify(folder/'native_review.npz', record['sha256']), allow_pickle=False) as f:
        pose = np.column_stack((f['cam_R'], f['cam_t']))
        check(np.array_equal(pose, record['pose']) and np.allclose(pose, reference, atol=1e-7, rtol=0)
              and np.array_equal(f['ecm'], batch['native']['review']) and np.array_equal(f['ecm'], record['view'])
              and np.array_equal(f['q'], record['q']) and np.allclose(f['q'], data['ready_q'], atol=1e-6, rtol=0)
              and f['stamp'].item() == record['time_s'] == r['monitor'][-1]['time_s']
              and abs(float(f['focal'])-screen.controls.rays.FOCAL) < 1e-7, 'camera or hold mismatch')
        rgb, depth, far = f['rgb'], f['depth'], float(f['far'])
    check(rgb.shape == (1920, 2560, 3) and depth.shape == rgb.shape[:2], 'invalid resolution')
    original = screen.camera.receipt(SimpleNamespace(rgb=rgb, depth=depth, far=far),
                                     None if mask == 0 else 0, 0.)
    positive = mask == 63
    image, ablations = classify(rgb, depth, far, positive)
    gates = dict(rows=image['states'] == expected, decision=image['candidate'] == positive,
                 ablations=len(ablations) == (3 if positive else 0)
                 and not any(x['candidate'] for x in ablations.values()))
    return dict(acquired=True, verified=all(gates.values()), expected=expected, image_sha256=record['sha256'],
                run_sha256=r['run_sha256'], support=history, original=original, states=image['states'],
                candidate=image['candidate'], continuous=image['continuous'], ablations=ablations,
                rows=image['rows'], gates=gates)


def totals(cases):
    acquired = [r for r in cases if r['acquired']]
    positive = [r for r in acquired if r['mask'] == 63]
    negative = [r for r in acquired if r['mask'] != 63]
    counts = Counter(a+'_'+b for r in acquired for a, b in zip(r['expected'], r['states'], strict=True))
    return dict(scheduled=len(cases), acquired=len(acquired), verified=sum(r['verified'] for r in cases),
                positives=len(positive), accepted=sum(r['candidate'] for r in positive),
                negatives=len(negative), false_accepts=sum(r['candidate'] for r in negative),
                refused_ablations=sum(not x['candidate'] for r in positive for x in r['ablations'].values()),
                rows=dict(sorted(counts.items())), passed=len(cases) == 20 and all(r['verified'] for r in cases))


def verify(root, out):
    batch = native.registration()
    pin = base.sha256(root/'registration.json')
    outcomes = base.load(root/'outcomes.json')
    check(pin == optics.digest(batch) and set(outcomes) == set(batch['slots']), 'invalid batch')
    out.mkdir(parents=True, exist_ok=False)
    result = []
    for name, slot in batch['slots'].items():
        folder = root/name
        r = base.load(folder/'result.json')
        check(r['outcome'] == outcomes[name], 'conflicting outcomes')
        item = dict(name=name, **slot, result_sha256=base.sha256(folder/'result.json'),
                    acquired=False, verified=False, outcome=r['outcome'])
        if r['outcome'] == 'completed':
            item.update(assess(folder, r, batch, pin))
        else:
            item['error'] = r.get('error', 'missing reason')
        print(name, item.get('states', item.get('error')), item['verified'], flush=True)
        result.append(item)
    summary = dict(id=batch['stage'], registration_sha256=pin, protocol=batch['native'],
                   sources=batch['native_sources'], cases=result, controller_authorized=False, **totals(result))
    base.write(out/'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print('native wall screen', report['verified'], '/', report['scheduled'], report['passed'])
