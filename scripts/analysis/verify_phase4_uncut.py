"""Independent replay of the preregistered uncut stock / P2 controls."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_uncut as trial
from run_phase4_uncut import ROOT, base, check, cut, joint
import verify_phase3_bilateral_vision as audit


def topology():
    links = []
    for j in range(14):
        a = 24*j+11
        t = ([f'B{j-1}'] if j else [])+([f'A{j}'] if j < 13 else [])
        links.append(dict(edge=[a, a+1], faces=t, kind='transverse'))
        if j < 13:
            links.append(dict(edge=[a, a+25], faces=[f'A{j}', f'B{j}'], kind='diagonal'))
    return dict(crossings=links, shared_rule='Release the bond if no incident triangle survives.',
                A='a,b,e', B='a,e,d', corner_order='a=24*j+11, b=a+1, d=a+24, e=a+25',
                stock='one solid triangle per supported face per side',
                ligament='six subtriangles around one through-hole per supported face per side')


def inspect(folder, batch):
    r = base.load(folder/'result.json')
    data = base.load(joint.optics.verify(folder/'run.json', r['run_sha256']))
    specimen, name = folder.parent.name, folder.name
    info = dict(case=name, specimen=specimen, outcome=r['outcome'], run_sha256=r['run_sha256'],
                result_sha256=base.sha256(folder/'result.json'), verified=False)
    check(r['batch_sha256'] == base.sha256(folder.parent/'registration.json')
          and base.load(folder.parent/'registration.json') == dict(batch, specimen=specimen),
          'mismatched registration')
    if r['outcome'] != 'completed':
        info.update(error=r.get('error'), phase=r.get('phase'), steps=len(r['tracking']))
        return info
    check(r['passed'] and r['phase'] == 'complete' and r['mode'] == 'fixed'
          and r['slot'] == batch['cases'][name] and not r['events'], 'unexpected control')
    plain = r['plain']
    proxy = plain['tcp_proxy']
    check(plain['removed'] == ['psm2_TipMarker'] and plain['axis_spheres'] == 0
          and proxy['alias'] == 'psm2_tool_tip_visual' and not proxy['layer_after']
          and proxy['properties_after'] == proxy['properties_before'] & ~proxy['render_bit']
          and plain['sheet']['guide_band_m'] == .0001 and plain['sheet']['seam_mode'] == 'surface'
          and not any(k in plain['sheet'] for k in ('indexed_print', 'ruler_print', 'material_bands',
                                                    'visual_gap_m', 'bridge_print'))
          and plain['skins'] == ([1196, 144] if specimen == 'stock' else [1456, 300]),
          'marker or material mismatch')
    initial = base.load(folder/'uncut.json')
    final = base.load(joint.optics.verify(folder/'final.json', r['final_sha256']))
    state = cut.inspect_edges(cut.DamageBaseline(initial), final, r['tissue'], 0, 9)
    check(initial == final and not any(state.values()) and r['tissue']['alive'] == 1219
          and not r['tissue']['cut_events'] and not r['tissue']['torn_events'], 'uncut damage')
    support = audit.supports(folder, r, data, batch, state)
    check(support['steps'] == 278 and min(support['retained'].values()) >= 3
          and min(support['min_deep_nodes'].values()) >= 2 and not support['windows']
          and all(not any(r['checkpoints'][f'release_{j}']['counts'].values()) for j in range(5)),
          'incomplete support or release')
    seq = [data['nominal'][0]]+data['clearance']
    path = [x['q'] for x in seq+seq[-2::-1]]+[base.load(base.GEOMETRY)['ready_q']]
    check(data['ready'] and data['closed'] and data['closures'] == 0
          and len(data['nominal']) == len(data['clearance']) == 4
          and all(0 <= item['error_m'] <= 1e-6 for item in data['nominal']+data['clearance'])
          and r['moves'] == data['moves'] == [dict(q=q, closed=True, accepted=True) for q in path]
          and all(s['failures'] == s['collision_blocks'] == 0 and s['max_drift_m'] <= .0005
                  for s in r['rcm']), 'dry path drift')
    with np.load(folder/'support.npz', allow_pickle=False) as f:
        trace = joint.digest(f['nodes'], f['tcp'], f['u'], f['v'], support['steps'])
    strain = [f['strain'] for f in r['tracking']]
    info.update(verified=True, skins=plain['skins'], trace_sha256=trace,
                support=support, strain=[min(strain), max(strain)], dead=state['newly_dead_edges'],
                peak_drift_mm=max(s['max_drift_m'] for s in r['rcm'])*1000,
                max_slip_mm={a:max(f['health'][a]['drift_mm'] for f in r['monitor']) for a in cut.SIDES},
                poses=path, controller_sha256=r['controller_sha256'])
    return info


def verify(root):
    batch = base.load(root/'registration.json')
    check(batch == trial.registration(), 'changed registration')
    pairs = []
    for name in batch['cases']:
        a, b = [inspect(root/specimen/name, batch) for specimen in trial.plain.SPECIMENS]
        same = (a['verified'] and b['verified'] and a['controller_sha256'] != b['controller_sha256']
                and all(a[k] == b[k] for k in ('trace_sha256', 'strain', 'support', 'poses', 'max_slip_mm')))
        for row in (a, b):
            row.pop('poses', None)
        pairs.append(dict(name=name, matched=same, stock=a, ligament=b))
    return dict(id=batch['stage'], registration_sha256=base.sha256(root/'registration.json'),
                sources=batch['mechanical_sources'], verifier_sha256=base.sha256(Path(__file__)),
                topology=topology(), pairs=pairs, passed=len(pairs) == 2 and all(p['matched'] for p in pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root)
    base.write(args.out, result)
    print('paired mechanical screen:', result['passed'])
