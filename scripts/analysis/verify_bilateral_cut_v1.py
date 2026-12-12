"""Recompute the mechanical endpoint and contact evidence from a fresh local run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/task'))
import bilateral_grip_audit as audit
from seam_damage_v2 import DamageBaseline, exact_endpoint

ARMS = ('psm1', 'psm3')
PHASES = ('closed', 'loaded', 'cut_3', 'cut_5', 'cut_7', 'cut_9', 'ready')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_table(baseline, current, rows):
    # Exactly one transverse and one diagonal per row. Reject partial
    # damage anywhere else, even if the reported seam length is correct.
    state = baseline.score(current)
    dead = {tuple(sorted((int(a), int(b)))) for a, b, live in np.reshape(current, (-1, 3)) if not live}
    expected = {(i, i+d) for i in range(11, rows*24, 24) for d in (1, 25)}
    require(dead == expected and exact_endpoint(state, rows), 'edge identity or endpoint mismatch')
    return len(dead)


def check_trace(data, arm):
    entries = data['tracking']
    common = {c['node'] for c in data['checkpoints']['closed']['contacts'][arm]}
    require(len(entries) == 442, 'incomplete trace')
    require(all(f['phase'] == 'preload' for f in entries[:128]), 'missing preload')
    require([f['closures'] for f in entries] == [0]*176 + [1]*71 + [2]*71 + [3]*71 + [4]*53,
            'unexpected closure schedule')
    min_depth = float('inf')
    for index, frame in enumerate(entries):
        item = frame[arm]
        ids = item['ids']
        require(len(set(ids)) == len(ids), 'duplicate support')
        common.intersection_update(ids)
        require(len(common) >= 3, 'lost original support')
        require(np.isfinite(item['deepest_mm']) and item['deepest_mm'] >= 2.5, 'shallow support')
        min_depth = min(min_depth, item['deepest_mm'])
        low = .02 if frame['closures'] else .04
        require(low <= frame['strain'] <= .25, 'strain outside band')
        if index == 127:
            require(sorted(common) == data['preload_ids'][arm], 'preload support mismatch')
    require(sorted(common) == data['continuous_ids'][arm], 'continuous support mismatch')
    return dict(continuous_nodes=len(common), min_deepest_mm=min_depth)


def check_mesh(folder, data, arm):
    sign = 1 if arm == 'psm1' else -1
    snapshots = {}
    for phase in PHASES:
        contacts = data['checkpoints'][phase]['contacts'][arm]
        with np.load(folder/f'{arm}_{phase}.npz', allow_pickle=False) as m:
            nodes = m['nodes']
            meshes = [(m[key], m[key+'_faces']) for key in ('yaw_ref1_respondable_visual', 'yaw_ref2_respondable_visual')]
            audit.verify(nodes, m['tcp'], *meshes, contacts, data['grip']['layer_m'], 3)
            edge = nodes.reshape(14, 24, 3)[:, 0 if sign == 1 else -1]
            inward = sign*m['u']
            depth = audit.edge_depths(edge, nodes[[c['node'] for c in contacts]], inward, m['v'])
            require(depth.max() >= 2.5, 'independent contact depth below bound')
            if phase in ('closed', 'loaded'):
                snapshots[phase] = nodes
    ids = data['preload_ids'][arm]
    transport = float(np.median((snapshots['loaded'][ids]-snapshots['closed'][ids])@(-inward))*1000)
    require(transport >= .16 and abs(data['transport_mm'][arm]-transport) < 1e-8, 'transport refused')
    return transport


def verify(folder):
    registration, data = (read(folder/name) for name in ('protocol.json', 'result.json'))
    require(data['passed'] and data['phase'] == 'complete' and data['dedicated']['exited']
            and data['dedicated']['ports_free'], 'incomplete simulator run')
    require(all(data[key] == registration[key] for key in ('protocol', 'grip', 'pull_m', 'hashes')),
            'protocol mismatch')
    for key, name in [('protocol', 'bilateral_cut_v1.json'), ('grip', 'bilateral_grip_v1.json')]:
        require(read(ROOT/'config/task'/name) == data[key] and sha(ROOT/'config/task'/name) == data['hashes'][name],
                'configuration drift')
    require(data['pull_m'] == .0002 and len(data['room_mm']) == 4
            and all(np.isfinite(x) and x > 0 for x in data['room_mm']),
            'preload or blade sweep clearance')
    baseline = DamageBaseline(read(folder/'uncut.json'))
    rows = [3, 5, 7, 9]
    losses = [check_table(baseline, read(folder/f'edges_{n}.json'), n) for n in rows]
    check_table(baseline, read(folder/'final.json'), 9)
    stats = data['tissue']
    events = stats['cut_events']
    require(stats['torn'] == 0 and stats['cut']+stats['seam_releases'] == 18
            and len(events) == 4 and sum(e['constraints'] for e in events) == stats['cut']
            and all(e['arm'] == 'psm2' and e['constraints'] > 0 and abs(e['from_angle']-.5) < 1e-6
                    and abs(e['to_angle']) < 1e-6 for e in events), 'damage attribution mismatch')
    ready = read(ROOT/'config/task/m5_v3_frozen_fixture_v1.json')['ready_q']
    moves = data['moves']
    require(len(moves) == 18 and all(m['accepted'] for m in moves) and moves[-1]['closed']
            and np.allclose(moves[-1]['q'], ready, atol=1e-6, rtol=0), 'cutter withdrawal mismatch')
    for phase in ['outside', 'open']+['release_'+str(i) for i in range(5)]:
        require(data['checkpoints'][phase]['counts'] == dict.fromkeys(ARMS, 0), 'residual contact')
    require(len(data['rcm']) == 4 and all(s['failures'] == s['collision_blocks'] == 0
            and s['max_drift_m'] <= .0005 for s in data['rcm']), 'motion fault')
    support = {a: dict(**check_trace(data, a), transport_mm=check_mesh(folder, data, a)) for a in ARMS}
    return dict(verified=True, protocol_sha256=sha(folder/'protocol.json'), result_sha256=sha(folder/'result.json'),
                controller_sha256=data['controller_sha256'], sources=data['hashes'], rows=rows, losses=losses,
                steps=len(data['tracking']), arms=support, blade_events=events, torn=stats['torn'],
                seam_releases=stats['seam_releases'], min_sweep_clearance_mm=min(data['room_mm']),
                max_rcm_drift_mm=max(s['max_drift_m'] for s in data['rcm'])*1000,
                strain_by_cut=[data['checkpoints'][f'cut_{n}']['strain'] for n in rows],
                released=True, final_sha256=sha(folder/'final.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder), indent=2, allow_nan=False))
