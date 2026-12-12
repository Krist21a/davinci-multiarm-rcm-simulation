"""Reconstruct initial bilateral contact from recorded material and jaw meshes."""
import argparse
from pathlib import Path

import numpy as np

import verify_bilateral_multipoint_v1 as mp
from verify_bilateral_multipoint_v1 import ARMS, START, grid, old, original, prior, read, require, sha, stops
import verify_bilateral_continuous_v1 as audit
import verify_bilateral_continuous_screen as screen
import run_bilateral_initial_v1 as run
import run_bilateral_initial_reverse_v1 as reverse


def registration(folder, batch, pin):
    name = folder.name
    slot = batch['cases'][name]
    grip, recovery = old.expected_settings(name, slot)
    scale = np.clip(6.-10000*grip['layer_m'], 0., 1.)
    grip['arms']['psm3']['shift_mm'] = round(3.25+float(scale)*batch['offsets'][name], 9)
    placement = batch['placements'][name]
    grip['arms']['psm1']['shift_mm'] = round(1.4+placement['offset_mm'], 9)
    if batch['stage'] == 'uncut':
        recovery['scenarios'] = {name:None}
    initial, d = (read(folder/file) for file in ('protocol.json', 'result.json'))
    expected = dict(scenario=name, placement=placement, stage_id=batch['stage'], slot=slot, batch_sha256=pin, grip=grip, recovery=recovery,
                    mode='feedback', pull_m=.0002, adaptation=batch['prior']['adaptation'],
                    hashes=batch['prior']['parent']['parent']['previous']['sources'],
                    protocol=read(run.live.cut.SPEC), control=read(run.live.tension.SPEC), support_step_mm=.005)
    require(all(initial[k] == d[k] == value for k, value in expected.items()), 'unregistered input in '+name)
    require(initial['phase'] == 'start' and not initial['passed'] and initial['outcome'] == 'pending'
            and initial['setup'] == dict(steps=[], probes=[], actions=[])
            and not any(initial[k] for k in ('monitor', 'tracking', 'events', 'moves', 'decisions', 'checkpoints')),
            'nonempty initial evidence')
    require(d['outcome'] in ('completed', 'rejected') and d['passed'] == (d['outcome'] == 'completed')
            and d['passed'] == (d['phase'] == 'complete' and 'error' not in d), 'unscorable outcome')
    require(d['dedicated']['exited'] and d['dedicated']['ports_free'] and prior.guards(d['rcm'])
            and not d['tissue']['torn']
            and d['controller_sha256'] == read(prior.PARENT)['feedback']['mechanics']['controller_sha256'],
            'cleanup, motion guard, damage or physics mismatch')
    for kind, needed in [('support', d['monitor']), ('centre', d['tracking']), ('setup', d['setup']['steps'])]:
        path = folder/(kind+'.npz')
        require(path.exists() == bool(needed) == (kind+'_sha256' in d), 'missing or unexpected '+kind)
        if needed:
            require(sha(path) == d[kind+'_sha256'], 'changed '+kind)
    return d


def sources(root, expected):
    batch = read(root/'registration.json')
    require(batch == expected, 'unregistered run or source drift')
    grid.check_sources(batch['prior']['parent']['parent']['previous'])
    ref = read(run.REFERENCE)
    earlier = read(mp.run.PARENT)
    require(ref['pilot_verifier_sha256'] == sha(Path(audit.__file__))
            and ref['verifier_sha256'] == sha(Path(screen.__file__))
            and read(run.parent.PARENT)['verifier_sha256'] == sha(Path(mp.__file__))
            and earlier['verifier_sha256'] == sha(Path(old.__file__))
            and earlier['stop_verifier_sha256'] == sha(Path(stops.__file__)), 'earlier verifier drift')
    outcomes = read(root/'outcomes.json')
    require(set(outcomes) == set(batch['cases']) == {p.name for p in root.iterdir() if p.is_dir()}
            and all(read(root/n/'result.json')['outcome'] == outcomes[n] for n in outcomes), 'incomplete grid')
    return {r['name']:r for r in ref['cases']}, sha(root/'registration.json')


def entry(folder, d):
    with np.load(folder/'support.npz', allow_pickle=False) as z:
        nodes, tcp, u, v = z['nodes'], z['tcp'], z['u'], z['v']
    n = len(d['monitor'])
    require(nodes.shape == (n, 14, 24, 3) and tcp.shape == (n, 2, 3, 4)
            and np.allclose(np.stack((u,v))@np.stack((u,v)).T, np.eye(2), atol=1e-9), 'support geometry')
    for arm, depth, shift in [('psm1',3.2,1.4), ('psm3',2.6,3.25)]:
        cfg = d['grip']['arms'][arm]
        expected = ARMS[arm]*(cfg['depth_mm']-depth)*u+(cfg['shift_mm']-shift)*v
        name = arm+'_entry.npz'
        with np.load(folder/name, allow_pickle=False) as z, np.load(
                folder.parent/'nominal'/name, allow_pickle=False) as ref:
            diff = (z['tcp'][:,3]-ref['tcp'][:,3])*1000
            require(np.linalg.norm(diff-expected) < .01 and np.array_equal(u,z['u'])
                    and np.array_equal(v,z['v']), 'entry motion mismatch on '+arm)
    return nodes, tcp, u, v


def initial_window(folder, d, nodes, tcp, u, v, count):
    """Frame zero is the accepted closure. Frame one is the first active step."""
    require(len(nodes) >= count and all(f['stage'] == 'active' and f['step_before'] == k
            for k,f in enumerate(d['monitor'][:count])), 'missing initial step')
    poses = []
    closed = None
    for a in ARMS:
        with np.load(folder/(a+'_closed.npz'), allow_pickle=False) as z:
            require((closed is None or np.array_equal(closed,z['nodes']))
                    and np.array_equal(u,z['u']) and np.array_equal(v,z['v']), 'closure mismatch')
            closed = z['nodes']
            poses.append(z['tcp'])
    frames = [dict(stage='closed',contacts=d['checkpoints']['closed']['contacts'])]+d['monitor'][:count]
    local = dict(d,events=[],monitor=frames)
    xyz = np.concatenate((closed.reshape(1,14,24,3),nodes[:count]))
    tools = np.concatenate((np.array([poses]),tcp[:count]))
    hold = mp.hold_window(folder,local,xyz,tools,u,v)
    observed = audit.deep_samples(local,xyz,tools,u,v)
    for a in ARMS:
        hold[a]['second_margin_mm'] = audit.second_margin(observed,a)
        require(hold[a]['min_contacts'] >= 3 and hold[a]['min_deep'] >= 1
                and hold[a]['min_deep'] == min(len(row[a]) for row in observed), 'contact count')
    return hold


def preload(folder, d, nodes, tcp, u, v):
    with np.load(folder/'centre.npz', allow_pickle=False) as z:
        centre, rest = z['centre'], z['rest']
    require(len(nodes) == len(d['tracking']) == 128 and np.array_equal(centre,nodes[:,:,11:13])
            and rest.shape == (14,) and np.all(rest>0) and np.allclose(u,d['inward'],rtol=0,atol=1e-12),
            'invalid preload samples')
    ext = np.linalg.norm(centre[:,:,1]-centre[:,:,0],axis=2)/rest-1
    closed = d['checkpoints']['closed']
    policy = d['recovery']
    refs = {a:prior.monitor.reference(closed['contacts'][a]) for a in ARMS}
    common = {a:set(ref) for a,ref in refs.items()}
    for k,(rec,f) in enumerate(zip(d['monitor'], d['tracking'])):
        require(abs(rec['time_s']-closed['t']-(k+1)*.05)<1e-8 and rec['time_s']==f['time_s']
                and rec['closures']==f['closures']==0 and f['tick']==k+1 and f['pull_mm']==.2
                and abs(f['strain']-np.median(ext[k,2:13]))<1e-10
                and abs(f['fixed_strain']-ext[k,d['control']['sentinel_row']])<1e-10,
                'preload clock or strain')
        for j,(arm,sign) in enumerate(ARMS.items()):
            move = (tcp[k,j,:,3]-d['origins'][arm])*1000
            cs = rec['contacts'][arm]
            h = prior.monitor.measure(nodes[k],tcp[k,j],cs,refs[arm],common[arm],sign*u,v,
                                      0 if sign==1 else -1,d['grip']['layer_m'],policy['minimum_nodes'],
                                      d['protocol']['depth_min_mm'],policy['slip_mm'])
            require(h == rec['health'][arm] and h['state']=='stable'
                    and np.linalg.norm(move+sign*u*min(k//2+1,4)*.05)<.01
                    and f[arm]['ids']==[c['node'] for c in cs]
                    and abs(f[arm]['deepest_mm']-h['deepest_mm'])<1e-9, 'preload health or displacement')
            common[arm].intersection_update(h['retained'])
    for j,arm in enumerate(ARMS):
        require(sorted(common[arm]) == d['preload_ids'][arm], 'lost initial support')
        prior.check_snapshot(folder,d,'loaded',arm,nodes[-1],tcp[-1,j],d['monitor'][-1])
    zero = dict.fromkeys(ARMS,0)
    for i in range(5):
        sample = d['checkpoints']['release_'+str(i)]
        require(sample['counts']==sample['stats']['grasped']==zero and sample['closures']==0
                and not any(sample['edges'].values()) and prior.guards(sample['rcm']), 'release still engaged')
    require(d['tissue']['grasped']==zero, 'retained after withdrawal')


def score(folder, batch, pin, reference):
    d = registration(folder,batch,pin)
    nodes,tcp,u,v = entry(folder,d)
    slot = d['placement']
    row = dict(name=folder.name, **slot, result_sha256=sha(folder/'result.json'),
               protocol_sha256=sha(folder/'protocol.json'), support_sha256=d['support_sha256'],
               outcome=d['outcome'], rejection=d.get('error'), released=False, qualified=False)
    require(not any(d[k] for k in ('moves','events','decisions'))
            and not any(d['tissue'][k] for k in ('cut','cut_events','seam_releases'))
            and read(folder/'uncut.json')==read(folder/'final.json'), 'cut or damage during pilot')
    row['setup'] = original.verify_setup(folder,d,nodes,tcp,u,v)
    effective = dict(d,grip=d['effective_grip'])
    loaded, row['initial'] = grid.initial_support(folder,effective)
    if not loaded:
        old.preload_stop(folder,effective,row,nodes,tcp,u,v)
        return row
    require(d['passed'] and row['setup']['accepted'], 'unverified pilot release')
    preload(folder,d,nodes,tcp,u,v)
    hold = initial_window(folder,d,nodes,tcp,u,v,128)
    row.update(hold=hold,released=True,qualified=all(hold[a]['min_deep']>=2 for a in ARMS))
    if folder.name == 'nominal':
        with np.load(reference, allow_pickle=False) as z:
            require(np.array_equal(z['nodes'][:128],nodes) and np.array_equal(z['tcp'][:128],tcp),
                    'different nominal preload')
        row['replicated'] = True
    return row


def select(rows,batch):
    indexed = {r['name']:r for r in rows}
    require(len(rows)==len(indexed) and indexed.keys()==batch['placements'].keys()
            and indexed['nominal']['replicated'] and indexed['nominal']['qualified'], 'missing pilot or control')
    for name,slot in batch['placements'].items():
        row = indexed[name]
        require(all(row[k]==v for k,v in slot.items()) and row['qualified']==bool(row['released']
                and all(row['hold'][a]['min_deep']>=2 and row['hold'][a]['second_margin_mm']>0
                        for a in ARMS)), 'unsupported pilot score')
    selected = {}
    for family,group in batch['initial_study']['families'].items():
        choices = []
        for i,offset in enumerate(group['offsets_mm']):
            cases = [r for r in rows if r['family']==family and r['offset_mm']==offset]
            require(sorted(r['source'] for r in cases)==sorted(group['source']), 'missing fixture')
            if all(r['qualified'] for r in cases):
                margin = min(r['hold']['psm1']['second_margin_mm'] for r in cases)
                choices.append((margin,-abs(offset),-i,offset))
        selected[family] = max(choices)[-1] if choices else None
    return selected


def verify(root,reference,other=False):
    batch = reverse.manifest() if other else run.manifest()
    ref,pin = sources(root,batch)
    require(sha(reference)==ref['nominal']['support_sha256'], 'wrong nominal reference')
    rows = [score(root/name,batch,pin,reference) for name in batch['cases']]
    selected = select(rows,batch)
    return dict(id=batch['initial_study']['id'],batch_sha256=pin,stage=batch['stage'],
                parent_sha256=sha(run.REFERENCE),verifier_sha256=sha(Path(__file__)),
                selected_mm=selected,scheduled=len(rows),qualified=sum(r['qualified'] for r in rows),
                evidence_verified=True,cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    report = verify(args.root,args.reference,args.reverse)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        run.base.write(args.out,report)
    print({k:v for k,v in report.items() if k!='cases'})
    for case in report['cases']:
        print(case['name'],case['qualified'],case.get('hold',{}).get('psm1',{}).get('second_margin_mm'))
