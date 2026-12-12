"""Independent matched-prefix and terminal audits of the last-unload diagnostic."""
import argparse
from pathlib import Path

import numpy as np

import verify_bilateral_continuous_screen as screen
from verify_bilateral_continuous_screen import ARMS, audit, grid, mp, old, original, prior, read, require, sha
import run_bilateral_last_unload_v1 as run


def decision(d, item, frame, points, pull):
    k = item['step']
    if k != 354:
        after, limited = audit.rate(d, item, points, k>285, pull, frame['strain'])
        require(not limited, 'unexpected parent intervention')
        return after
    require(frame['phase'] == 'review_7' and frame['tick'] == 28 and item['step_limit_mm'] == .005,
            'incorrect treatment window')
    for arm in ARMS:
        obs = item['deep'][arm]
        require([x['node'] for x in obs] == [i for i,_ in points[arm]]
                and all(abs(x['margin_mm']-m)<1e-8 for x,(_,m) in zip(obs,points[arm])), 'wrong deep sample')
    cfg = d['control']
    proposed = prior.tension.decision(cfg, 'feedback', pull, frame['strain'])
    expected = prior.tension.decision(dict(cfg,max_step_mm=.005), 'feedback', pull, frame['strain'])
    require(proposed['delta_mm'] < -.005 and abs(expected['delta_mm']+.005)<1e-12
            and all(item[k] == v for k,v in expected.items()), 'not the single registered unloading cap')
    return expected['after_mm']


def feedback(d, centre, rest, samples, u):
    frames = d['tracking']
    expected = [0]*176+[1]*71+[2]*71+[3]*71+[4]*53
    require(len(frames) in (374,389,442) and [f['closures'] for f in frames]==expected[:len(frames)]
            and centre.shape == (len(frames),14,2,3) and rest.shape==(14,) and np.all(rest>0), 'frame schedule')
    strain = np.linalg.norm(centre[:,:,1]-centre[:,:,0],axis=2)/rest-1
    origins = d['origins'].copy()
    indices = [i for i,r in enumerate(d['monitor']) if r['stage']=='active']
    schedule = {base+t:(i,t) for i, base in enumerate((184,255,326,397),1) for t in (16,19,22,25,28)}
    cursor,pull = 0,.2
    for k,frame in enumerate(frames,1):
        begin = (0,3,5,7,9)[frame['closures']]+2
        actual = float(np.median(strain[k-1,begin:13]))
        require((.02 if frame['closures'] else .04)<=actual<=.25 and abs(actual-frame['strain'])<1e-10
                and abs(strain[k-1,9]-frame['fixed_strain'])<1e-10 and frame['pull_mm']==pull, 'strain or pull')
        if k==286:
            origins['psm1'] = d['events'][0]['origin']
        if k in schedule:
            item = d['decisions'][cursor]
            c,t = schedule[k]
            require((item['step'],item['closures'],item['tick'])==(k,c,t)
                    and frame['phase']=='review_'+str((3,5,7,9)[c-1]) and frame['tick']==t, 'decision location')
            pull = decision(d,item,frame,samples[indices[k-1]],pull)
            prior.tension.check_motion(item,origins,u)
            cursor += 1
    require(cursor==len(d['decisions']), 'extra decisions')


def treated(folder, d, source, ref, batch):
    require(sha(source/'result.json') == ref['result_sha256']
            and sha(source/'support.npz') == ref['support_sha256'], 'unverified matched source')
    baseline = read(source/'result.json')
    require(d['slot']==baseline['slot'] and d['events']==baseline['events']
            and d['decisions'][:14]==baseline['decisions'][:14], 'different initial treatment')
    with np.load(folder/'support.npz') as z, np.load(source/'support.npz') as raw:
        nodes,tcp,u,v = z['nodes'],z['tcp'],z['u'],z['v']
        stop = d['events'][0]['end']+1+354-285
        require(np.array_equal(nodes[:stop],raw['nodes'][:stop]) and np.array_equal(tcp[:stop],raw['tcp'][:stop])
                and np.array_equal(u,raw['u']) and np.array_equal(v,raw['v'])
                and d['monitor'][:stop]==baseline['monitor'][:stop]
                and d['tracking'][:354]==baseline['tracking'][:354], 'unmatched prefix through step 354')
    require(old.prefix(folder,d,nodes,tcp)==ref['prefix'], 'different initial setup')
    with np.load(folder/'centre.npz') as z:
        centre, rest = z['centre'], z['rest']
    require(original.verify_setup(folder,d,nodes,tcp,u,v)['accepted']
            and grid.initial_support(folder,dict(d,grip=d['effective_grip']))[0], 'unconfirmed preload')
    trace = old.depth_trace(d,nodes,u,v)
    grip = audit.check_reentry(folder,d,nodes,u,v,trace,batch['prior']['extension'])
    active = dict(d,grip=grip)
    challenge = grid.check_challenge(active,nodes,tcp,v)
    signals = mp.alarm_flags(d)
    require(challenge['detected'] and len(signals)==1 and signals[0]['signals']['slip']
            and grid.recovery(folder,active,challenge,nodes,tcp,rest,u,v), 'unverified recovery')
    samples = audit.deep_samples(d,nodes,tcp,u,v)
    feedback(active,centre,rest,samples,u)
    hold = mp.hold_window(folder,d,nodes,tcp,u,v)
    old_delta = baseline['decisions'][14]['delta_mm']
    require(old_delta<-.005 and baseline['decisions'][14]['before_mm']==d['decisions'][14]['before_mm'],
            'missing matched adjustment')
    if d['passed']:
        prior.replay(active,nodes,tcp,u,v,centre)
        prior.damage(folder,active)
        last = mp.check_aim(d,nodes,v)[-1]
    else:
        require((d['phase'],d['error']) in [('advance_9','stale target at closure'),
                                             ('align_9','stale before advance')], 'unexplained stop')
        screen.prefix_support(active,nodes,tcp,u,v,centre)
        last = screen.stop_damage(folder,d,nodes,v)
    active_ids = [i for i,f in enumerate(d['monitor']) if f['stage']=='active']
    approach = nodes[active_ids[355:374]]
    pts = (approach[:,8,11]+approach[:,9,12])*.5-.0001*v
    return dict(matched_active_steps=354, matched_frames=stop, previous_delta_mm=old_delta,
                delta_mm=d['decisions'][14]['delta_mm'], prior_released=ref['released'], released=d['passed'],
                continuous_pass=d['passed'] and all(hold[a]['min_deep']>=2 for a in ARMS),
                closures=len(d['tissue']['cut_events']), rejection=d.get('error'), hold=hold,
                after_open_mm=float(np.linalg.norm(pts[-1]-pts[0])*1000), final_aim=last)


def verify(root, comparison):
    batch = read(root/'registration.json')
    receipt = run.PILOT.with_name('summary.json')
    summary = read(receipt)
    require(batch == run.manifest() and summary['evidence_verified']
            and summary['batch_sha256'] == sha(comparison/'registration.json') == batch['comparison_registration']
            and summary['verifier_sha256'] == sha(Path(screen.__file__))
            and summary['pilot_verifier_sha256'] == sha(Path(audit.__file__)), 'different comparison')
    evidence = {r['name']:r for r in summary['cases']}
    outcomes = read(root/'outcomes.json')
    require(set(batch['cases'])==set(outcomes)=={p.name for p in root.iterdir() if p.is_dir()}, 'missing slot')
    rows = {}
    for name in batch['cases']:
        folder = root/name
        d = audit.registration(folder,batch,sha(root/'registration.json'))
        ref = evidence[run.NEGATIVE if name=='unchanged' else name]
        require(d['outcome']==outcomes[name], 'changed outcome')
        if name in ('nominal','unchanged'):
            require(d['support_sha256']==ref['support_sha256'] and d['centre_sha256']==ref['centre_sha256']
                    and d['outcome']==ref['outcome'] and d.get('error')==ref['rejection'], 'control drift')
            if name=='unchanged':
                replay = screen.verified_stop(folder,batch,sha(root/'registration.json'),{name:ref})
                require(replay['stop']==ref['stop'], 'unmatched stop')
            else:
                require(audit.score(folder,batch,sha(root/'registration.json'),{name:ref})['replicated'],
                        'unverified nominal')
            row = dict(replicated=True,released=d['passed'],rejection=d.get('error'))
        else:
            row = treated(folder,d,comparison/name,ref,batch)
        row.update(result_sha256=sha(folder/'result.json'), support_sha256=d['support_sha256'],
                   protocol_sha256=sha(folder/'protocol.json'))
        rows[name] = row
    return dict(id=run.SPEC['id'], evidence_verified=True, verifier_sha256=sha(Path(__file__)),
                comparison_sha256=sha(receipt), batch_sha256=sha(root/'registration.json'),
                target_met=all(rows[n]['continuous_pass'] for n in (run.POSITIVE,run.NEGATIVE)), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('comparison',type=Path)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    result = verify(args.root,args.comparison)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        run.base.write(args.out,result)
    for n,r in result['cases'].items():
        print(n,r['released'],r.get('after_open_mm'),r.get('final_aim',{}).get('tip_error_mm'))
    print('Diagnostic target',result['target_met'])
