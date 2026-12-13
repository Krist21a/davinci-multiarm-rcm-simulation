"""Replay native entrance controls and distinguish missing evidence from misclassification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_entrance_wall as run
from run_phase3_entrance_wall import base, check, fixture, optics, pilot, shadow

native = shadow.native
reader, camera = native.split.reader, shadow.preview.camera


def support(folder, r, data, pin, prefix):
    cfg = base.load(base.BASE)
    thickness = r['grip']['layer_m']
    n = cfg['grasp']['min_nodes']
    refs = {a: native.monitor.reference(c) for a, c in r['checkpoints']['closed']['contacts'].items()}
    retained = {a: set(c) for a, c in refs.items()}
    minimum = {a: 999 for a in refs}
    with np.load(optics.verify(folder/'support.npz', r['support_sha256']), allow_pickle=False) as frame:
        nodes, tcp, u, v, rest = (frame[k] for k in ('nodes', 'tcp', 'u', 'v', 'rest'))
    check(len(nodes) == len(tcp) == len(r['monitor']) == len(r['tracking']) == 294
          and run.first.digest(nodes, tcp, u, v, 128) == pin == r['preload_sha256']
          and np.allclose(tcp[127:], tcp[127], rtol=0, atol=1e-6), 'changed preload or support targets')
    times = np.array([t['time_s'] for t in r['tracking']])
    check(np.allclose(np.diff(times), .05, rtol=0, atol=1e-9)
          and data['entrance_time'] == times[167] and data['defect_time'] == times[225]
          and data['images']['clear']['time_s'] == times[293], 'control timing')
    strain = np.linalg.norm(nodes[:, :, 11]-nodes[:, :, 12], axis=2)/rest-1
    for i, (xyz, pose, entry, log) in enumerate(zip(nodes, tcp, r['monitor'], r['tracking'], strict=True)):
        phase = 'preload' if i < 128 else 'optical' if i < 168 else 'entrance_control'
        active = 0 if i < 226 else prefix
        check(log['phase'] == phase and not entry['closures'] and not log['closures']
              and entry['time_s'] == log['time_s'] and log['pull_mm'] == .2
              and cfg['tension']['low_strain'] <= log['strain'] <= cfg['tension']['high_strain']
              and abs(np.median(strain[i, active+2:13])-log['strain']) < 1e-10, 'hold history')
        points = pilot.parent.policy.supports(xyz, entry['contacts'], u, v, thickness)
        for k, (arm, sign) in enumerate(run.first.cut.SIDES.items()):
            health = native.monitor.measure(xyz, pose[k], entry['contacts'][arm], refs[arm], retained[arm],
                                            sign*u, v, 0 if sign == 1 else -1, thickness, n, 2.5,
                                            r['recovery']['slip_mm'])
            check(health['state'] == entry['health'][arm]['state'] == 'stable', 'support loss')
            retained[arm].intersection_update(health['retained'])
            minimum[arm] = min(minimum[arm], len(points[arm]))
    check(min(minimum.values()) >= 2 and min(map(len, retained.values())) >= n, 'contact count')
    return dict(steps=len(nodes), min_deep_nodes=minimum, retained={a: len(c) for a, c in retained.items()})


def measure(rgb, z, far):
    wall, _ = native.classify(rgb, z, far, False)
    original = camera.receipt(SimpleNamespace(rgb=rgb, depth=z, far=far), 0, 0.)
    return dict(candidate=wall['candidate'], states=wall['states'], reasons=[r['reason'] for r in wall['rows']],
                original=original)


def reference_regions(rgb, z, far, row):
    y, x = np.nonzero(reader.strips.inks(rgb) >= 0)
    roi = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    _, _, _, owner = reader.grid(rgb[roi], z[roi], far)
    dom = owner == row
    check(dom.any(), 'missing clear reference strip')
    return roi, dom


def visibility(delta, region, view):
    active = delta & region
    fraction = float(active.sum()/region.sum())
    core = int(ndimage.binary_erosion(active, structure=reader.strips.FOOTPRINT).sum())
    check(view in ('across', 'tip'), 'unknown challenge')
    return dict(strip_px=int(region.sum()), covered_px=int(active.sum()), fraction=fraction, core_px=core,
                met=bool(core and fraction >= (.50 if view == 'across' else .10)))


def series(folder, data, spec, expected, mask):
    images = data['images']
    check(list(images) == ['clear', *spec['views'], 'restored'], 'missing exposure')
    ref = images['clear']
    rig = native.screen.run
    matrix = rig.pose([0, 4.5, .088], rig.rig(), base.load(rig.PLAN)['camera_frame_world'])
    check(np.allclose(matrix, ref['pose'], atol=1e-7, rtol=0)
          and np.allclose(ref['q'], data['entrance_q'], rtol=0, atol=1e-6)
          and ref['view'] == [0, 4.5, .088], 'entrance registration')
    with np.load(optics.verify(folder/'passive_source.npz', data['mesh_sha256']), allow_pickle=False) as mesh:
        vertices = mesh['vertices']
        check(np.isfinite(vertices).all() and mesh['faces'].size % 3 == 0, 'invalid visual mesh')
        for view in spec['views']:
            xyz = run.camera_vertices(vertices, spec, view)
            check(np.allclose(np.linalg.norm(xyz-xyz[0], axis=1), np.linalg.norm(vertices-vertices[0], axis=1),
                              rtol=0, atol=1e-10), 'visual mesh scaled')
    target = 3 if mask == 127 else 2
    views = {}
    for name, m in images.items():
        check(all(m[k] == ref[k] for k in ('time_s', 'pose', 'q', 'view')), 'motion during observation')
        with np.load(optics.verify(folder/name/'native_review.npz', m['sha256']), allow_pickle=False) as f:
            rgb, z, far = f['rgb'], f['depth'], float(f['far'])
            check(rgb.shape == (1920, 2560, 3) and z.shape == rgb.shape[:2]
                  and np.array_equal(np.column_stack((f['cam_R'], f['cam_t'])), ref['pose'])
                  and np.array_equal(f['q'], ref['q']) and np.array_equal(f['ecm'], ref['view'])
                  and f['stamp'].item() == ref['time_s'] and abs(float(f['focal'])-1280/np.tan(np.deg2rad(10))) < 1e-7,
                  'exposure geometry drift')
        if name == 'restored':
            restored = np.array_equal(rgb, original) and np.array_equal(z, depth) and far == limit
            continue
        row = views[name] = measure(rgb, z, far)
        row['sha256'] = m['sha256']
        if name == 'clear':
            original, depth, limit = rgb, z, far
            roi, domain = reference_regions(rgb, z, far, target)
            row['passed'] = row['states'] == expected and row['candidate'] == (mask == 63)
        else:
            check(far == limit, 'clipping plane drift')
            delta = (depth-z) >= .002
            row['foreground_px'] = int(delta.sum())
            if name == 'away':
                row['unchanged'] = np.array_equal(rgb[roi], original[roi]) and np.array_equal(z[roi], depth[roi])
                row['passed'] = (row['foreground_px'] >= 1000 and row['unchanged']
                                 and row['states'] == expected and row['candidate'] == (mask == 63))
            else:
                row['visibility'] = visibility(delta[roi], domain, name)
                row['passed'] = row['visibility']['met'] and not row['candidate']
    return views, restored


def score(job):
    folder, slot, pin, preload, frames, spec, outcome = job
    r = base.load(folder/'result.json')
    check(r['outcome'] == outcome and r['batch_sha256'] == pin
          and r['dedicated']['exited'] and r['dedicated']['ports_free'], 'unbound run')
    row = dict(name=folder.name, **slot, result_sha256=base.sha256(folder/'result.json'),
               run_sha256=r['run_sha256'], acquired=False, passed=False)
    if outcome != 'completed':
        row['error'] = r.get('error', outcome)
        return row
    data = base.load(optics.verify(folder/'run.json', r['run_sha256']))
    protocol = base.load(folder/'protocol.json')
    check(protocol['batch_sha256'] == data['registration_sha256'] == pin
          and protocol['grip'] == r['grip'] and r['expected_preload'] == preload and r['passed']
          and data['slot'] == folder.name and data['control'] == slot and not data['closures']
          and data['closed'] and not data['ready'] and len(data['moves']) == 1
          and data['moves'][0] == dict(q=data['entrance_q'], closed=True, accepted=True)
          and not r['events'] and not r['decisions'] and not r['moves']
          and len(r['rcm']) == 4 and all(not a['failures'] and not a['collision_blocks']
          and a['max_drift_m'] <= .0005 for a in r['rcm']), 'entrance or arm fault')
    check({k: v['sha256'] for k, v in data['captures'].items()} == frames, 'initial capture drift')
    for name, meta in data['captures'].items():
        optics.verify(folder/(name+'.npz'), meta['sha256'])
    intact, edges, receipt = native.screen.read_frame(folder, data, '002_review', None)
    fixture.check_table(edges, 0)
    check(receipt == ('UNCUT', 0), 'uncut preflight')
    pre, _ = native.classify(intact.rgb, intact.depth, intact.far, False)
    uncut = not pre['candidate'] and pre['states'] == ['INTACT']*5
    expected = native.structural(folder, r, data, slot['mask'])
    history = support(folder, r, data, preload, expected.count('OPEN'))
    views, restored = series(folder, data, spec, expected, slot['mask'])
    row.update(acquired=True, uncut=uncut, support=history, expected=expected, views=views,
               restored=restored, passed=uncut and restored and all(x['passed'] for x in views.values()))
    return row


def totals(cases):
    acquired = [c for c in cases if c['acquired']]
    positives = [c['views']['clear'] for c in acquired if c['mask'] == 63]
    negatives = [c['views']['clear'] for c in acquired if c['mask'] != 63]
    blocked = [c['views'][k] for c in acquired for k in ('across', 'tip')]
    return dict(scheduled=len(cases), acquired=len(acquired), uncut=sum(c['uncut'] for c in acquired),
                positives=len(positives), true_accepts=sum(v['candidate'] for v in positives),
                negatives=len(negatives), false_accepts=sum(v['candidate'] for v in negatives),
                clear=sum(c['views']['clear']['passed'] for c in acquired),
                covered=sum(v['visibility']['met'] for v in blocked),
                accepted_blocked=sum(v['candidate'] for v in blocked),
                blocked_passes=sum(v['passed'] for v in blocked),
                away=sum(c['views']['away']['passed'] for c in acquired),
                restored=sum(c['restored'] for c in acquired), verified=sum(c['passed'] for c in cases),
                passed=len(cases) == 15 and all(c['passed'] for c in cases))


def verify(root, workers):
    batch = run.registration()
    outcomes = base.load(root/'outcomes.json')
    pin = base.sha256(root/'registration.json')
    check(pin == optics.digest(batch) and set(outcomes) == set(batch['slots']), 'incomplete batch')
    jobs = [(root/k, slot, pin, batch['joint']['preload_sha256'][k], batch['expected'][slot['source']],
             batch['entrance'], outcomes[k]) for k, slot in batch['slots'].items()]
    cases = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(score, jobs):
            print(row['name'], row['passed'], row.get('error', ''), flush=True)
            cases.append(row)
    return dict(id=batch['stage'], registration_sha256=pin, protocol=batch['entrance'],
                sources=batch['entrance_sources'], cases=cases, controller_authorized=False, **totals(cases))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1, choices=range(1, 5))
    args = p.parse_args()
    doc = verify(args.root, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, doc)
    print(totals(doc['cases']))
