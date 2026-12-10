"""Independent, post-actuation evidence join; no controller or observer dependency."""
from collections import Counter
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

import numpy as np

import s2b_protocol as c
from seam_damage_v2 import DamageBaseline,within_envelope

PAIRS=((1,22),(1,14),(9,22))
ROWS=(4,5,6,7)


def profile(x):
    return dict(n=len(x),**{k:float(np.percentile(x,p)) if x else None for k,p in (('p50',50),('p95',95),('max',100))})


def bands(nodes):
    assert nodes.shape==(14,24,3) and np.isfinite(nodes).all()
    return {f'{a},{b}':1000*np.linalg.norm(nodes[list(ROWS),a]-nodes[list(ROWS),b],axis=1) for a,b in PAIRS}


def gaps(ref,cur):
    out={}
    for k in ref:
        d=ref[k]-cur[k];e=np.median(d)
        out[k]=dict(by_row_mm=d.tolist(),median_mm=float(e),mad_mm=float(np.median(abs(d-e))))
    return out


def model_strain(nodes,rest,edges):
    # Reconstruct the frozen safety monitor's statistic after motion, from the actual
    # transverse rest lengths rather than a nominal spacing on the asymmetric cell.
    from seam_topology import material_state
    ahead=material_state(edges)['prefix_rows']+2
    d=np.linalg.norm(nodes[:,12]-nodes[:,11],axis=1)/rest-1
    return float(np.median(d[ahead:-1])) if ahead<len(d)-1 else 0.


def score(job,r,folder):
    assert job==r['job'] and r['attempt']==1
    frames=[];reference=baseline=final_truth=None;camera=None;optical_files=True
    band=c.read(c.ROOT/'config/task/cut_task.json')['tension']
    min_grasp=c.read(c.ROOT/'config/task/cut_task.json')['grasp']['min_nodes']
    for i,f in enumerate(r['frames']):
        d=f['scoring_file'];o=f['optical_file'];assert f['serial']==i and job['rgbd_seeds'][i]==f['rgbd_seed']
        with np.load(c.checked(folder/o['name'],o['sha256']),allow_pickle=False) as pkt:
            assert set(pkt.files)=={'rgb','depth','native_depth','intrinsics'}
            im,z,k=(pkt[n] for n in ('rgb','depth','intrinsics'))
            optical_files &= bool(im.shape==(960,1280,3) and im.dtype==np.uint8 and z.shape==(960,1280) and z.dtype==np.float32 and
                np.isfinite(z).all() and np.allclose(k[:3],[1280,960,640/np.tan(np.deg2rad(35))]) and not np.array_equal(z,pkt['native_depth']))
        with np.load(c.checked(folder/d['name'],d['sha256']),allow_pickle=False) as side:
            cur=bands(side['nodes'])
            if i==0:
                baseline=DamageBaseline(side['edges']);reference=cur;camera=np.array(f['camera_R']),np.array(f['camera_t'])
            damage=baseline.score(side['edges']);strain=float(side['model_strain'])
            reconstructed=model_strain(side['nodes'],side['rest'],side['edges'])
            assert abs(reconstructed-strain)<1e-9
        ff=dict(f,truth_gaps=gaps(reference,cur),truth_prefix_mm=damage['prefix_rows'],envelope=bool(within_envelope(damage,9)),
            model_strain=strain,normal_model_band=bool(band['low_strain_after_cut_start' if i else 'low_strain']<=strain<=band['high_strain']),
            same_camera=bool(np.allclose(camera[0],f['camera_R'],atol=1e-7,rtol=0) and np.allclose(camera[1],f['camera_t'],atol=1e-7,rtol=0)))
        frames.append(ff)
    if (folder/'final_scoring.npz').exists() and reference is not None:
        with np.load(folder/'final_scoring.npz',allow_pickle=False) as side:
            dm=baseline.score(side['edges']);final_truth=dict(gaps=gaps(reference,bands(side['nodes'])),prefix_mm=dm['prefix_rows'],
                within_envelope=bool(within_envelope(dm,9)),model_strain=r['final_strain'],
                model_band=bool(band['low_strain_after_cut_start']<=r['final_strain']<=band['high_strain']))
    obs=[f['optical'] for f in frames if 'optical' in f];wall=[o['wall_ms'] for o in obs]
    lat=dict(wall_ms=profile(wall),cuda_forward_ms=profile([o['cuda_ms'] for o in obs if o['cuda_ms'] is not None]),
        observer_wall_ms=profile([o['observer_wall_ms'] for o in obs if o['observer_wall_ms'] is not None]),shutter_to_reply_ms=profile([f['shutter_to_reply_ms'] for f in frames if 'shutter_to_reply_ms' in f]))
    def usable(o,action):
        return bool(o and o['action']==action and o['wall_ms']<=200 and o['MAD_out_mm'] is not None and
                    0<=o['MAD_out_mm']<=.15 and o['e_out_mm'] is not None and (abs(o['e_out_mm'])<=.12 if action=='in_band' else o['e_out_mm']>.12))
    reference_ok=bool(frames and usable(frames[0].get('optical'),'in_band') and frames[0]['truth_prefix_mm']==0 and frames[0]['role']=='loaded_ref')
    first=frames[1].get('optical') if len(frames)>1 else None
    confirmed=bool(len(frames)>=3 and all(usable(f.get('optical'),'in_band') for f in frames[-2:]) and
                   frames[-2].get('state')=='CONFIRM_SECOND_READ' and frames[-1].get('state')=='COMPLETE')
    commands=r['updates'];injection=r['injection'];arms=r.get('graspers',[])
    actual={a:sum(z['step_m'] for u in commands for z in u['events'] if z['arm']==a and z['accepted']) for a in arms}
    injected={a:sum(z['step_m'] for z in injection if z['arm']==a and z['accepted']) for a in arms}
    inject_ok=(len(arms)==2 and len(injection)==10 and all(z['arm']==arms[i%2] and z['accepted'] and z['step_m']==-.0003
        for i,z in enumerate(injection)) and all(abs(x+.0015)<1e-12 for x in injected.values()))
    last=0.;valid_updates=True;kin=[]
    for u in commands:
        j=u['source_serial'];obs_u=frames[j].get('optical')
        if not usable(obs_u,'would_pull'):valid_updates=False;continue
        expected=min(.0015*obs_u['e_out_mm'],.0006,.0015-last);micro=u['micro_m'];last+=expected
        kin+=u['events']
        valid_updates &= (u['completed'] and abs(u['requested_m']-expected)<1e-12 and len(u['events'])==2*len(micro) and
            all(z['arm']==arms[i%2] and 0<z['step_m']<=.00015+1e-15 and z['accepted'] and z['step_m']==micro[i//2]
                for i,z in enumerate(u['events'])) and frames[j].get('state')=='RECOVER_TENSION')
    events=[(z['arm'],z['step'],z['accepted']) for z in r.get('actuator_log',[]) if z.get('event')=='retract']
    expected_events=[(a,.0002,True) for a in arms]+[(z['arm'],z['step_m'],z['accepted']) for z in [*injection,*kin]]
    matches=bool(events==expected_events)
    post=[f for f in frames if f['role'] in ('checkpoint','post_update')]
    mono=bool(commands and len(post)==1+len(commands) and all(all(b['truth_gaps'][k]['median_mm']<a['truth_gaps'][k]['median_mm']
        for k in reference) for a,b in zip(post,post[1:])))
    within=lambda f:all(abs(row['median_mm'])<=.12 for row in f.values())
    residual_ok=bool(confirmed and final_truth and within(frames[-1]['truth_gaps']) and within(final_truth['gaps']) and
                     frames[-1]['normal_model_band'] and final_truth['model_band'])
    integrity=bool(r.get('strict') and r.get('unauthorized',1)==r.get('policy_io_attempts',1)==0 and r.get('stage_sha256')==c.STAGE and
        r.get('observer_start',{}).get('sha256')==c.PINS[c.WEIGHT] and frames and len(obs)==len(frames) and optical_files and
        all(f['palette']=={'ink_px':0,'marker_colour_px':0} and f['hidden'] and f['no_staged_markers'] and
            f['closed_entrance'] and f['same_camera'] and f['ecm_work']==[3.,0.,.080] for f in frames) and
        all(a['tick']<b['tick'] and a['rgbd_seed']!=b['rgbd_seed'] for a,b in zip(frames,frames[1:])))
    rc=r.get('rcm',[]);tissue=r.get('final_tissue',{})
    mechanics=bool(len(rc)==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in rc)
        and tissue.get('exists') and tissue.get('torn')==0 and not tissue.get('torn_events') and len(arms)==2 and
        all(tissue.get('grasped',{}).get(a,0)>=min_grasp for a in arms) and final_truth and final_truth['within_envelope'] and
        all(f['envelope'] for f in frames) and not r.get('mechanical_veto') and r.get('outcome')!='mechanical_veto'
        and r['simulator_exited'] and r['observer_exited'] and r['ports_free'])
    checkpoint=bool(r.get('checkpoint',{}).get('prefix_mm')==5 and r.get('closures')==2 and final_truth and final_truth['prefix_mm']==5
        and len(frames)>1 and all(f['truth_prefix_mm']==5 for f in frames[1:]))
    common=reference_ok and checkpoint and confirmed and matches and r['normal_guard'] and r['ready_closed'] and r['outcome']=='complete'
    success=bool(common and (not commands and not injection and usable(first,'in_band') if job['scenario']=='nominal' else
        usable(first,'would_pull') and inject_ok and 0<len(commands)<=4 and valid_updates and all(0<x<=.0015+1e-15 for x in actual.values()) and mono and residual_ok))
    time_ok=bool(len(obs)==len(frames)>0 and lat['wall_ms']['p95']<=200 and all(
        o['wall_ms']<=200 or o['action']=='timeout' and f.get('state') not in ('RECOVER_TENSION','COMPLETE') for f,o in zip(frames,obs)))
    return dict(job=job,outcome=r['outcome'],error=r.get('error'),reference_ok=reference_ok,checkpoint_ok=checkpoint,
        integrity=integrity,mechanics=mechanics,scenario_pass=success,timing_pass=time_ok,latency=lat,frames=frames,
        confirmed=confirmed,normal_guard=r['normal_guard'],ready_closed=r['ready_closed'],injected_m_per_arm=injected,
        updates=commands,actual_m_per_arm=actual,matched_native_actuator_log=matches,true_gap_strictly_decreasing=mono,
        true_recovery_within_band=residual_ok,final=final_truth,truth=r.get('truth'),unauthorized=r.get('unauthorized'),policy_io_attempts=r.get('policy_io_attempts'),
        max_drift_m=max((x['max_drift_m'] for x in rc),default=None),torn=tissue.get('torn'),grasped=tissue.get('grasped'),
        ports_free=r['ports_free'],simulator_exited=r['simulator_exited'],observer_exited=r['observer_exited'])


def regress(which):
    g=c.start('regression');g.allow.update(c.MODELS/f'detector_v4_2_world_b_{v}.pt' for v in ('main','hd'))
    g.allow.add(c.MODELS.with_name('u3a_1')/'hits_v1.dll')
    dest=c.LEARN
    if which=='learning_bound_dll':
        from s2u3a_io_v1 import CAD,DLL,PINS
        initial=c.read(c.LEARN)
        assert initial['errors']==4 and not initial['failures'] and not initial['skipped'] and all(
            'PermissionError: unbound external read' in t and ('raster_v3_1.py' in t or 'io.checked(io.CAD,io.PINS[io.CAD])' in t)
            for t in initial['details'])
        for path in (CAD,DLL):g.allow.add(path);c.checked(path,PINS[path])
        dest=c.OUT/'learning_regression_bound_dll.json'
    if which=='main':
        p=c.ROOT/'scripts/tests/run_regressions.py';sys.path.insert(0,str(p.parent));sys.argv=[str(p),'--out',str(c.REG)]
        runpy.run_path(str(p),run_name='__main__')
    else:
        loader=unittest.defaultTestLoader;suite=loader.discover(str(c.HERE),pattern='test_*.py')
        suite.addTests(loader.loadTestsFromName('s2u3b1_learning_tests'))
        sys.path.insert(0,str(c.ROOT/'scripts/tests'))
        for n in ('test_stage2_u3b_1_v1','test_stage2_s2b_m6a_v1'):suite.addTests(loader.loadTestsFromName(n))
        def ids(s):return [n for x in s for n in ids(x)] if isinstance(s,unittest.TestSuite) else [s.id()]
        names=ids(suite);r=unittest.TextTestRunner(verbosity=1).run(suite)
        c.put(dest,dict(tests_run=r.testsRun,tests=names,success=r.wasSuccessful() and not r.skipped,errors=len(r.errors),
            failures=len(r.failures),skipped=len(r.skipped),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
        if not c.read(dest)['success']:raise RuntimeError('learning test failure')


def seal():
    from diag_stage2_world_b_bounds_v1 import history,pid_list
    from throughput_probe import port_open
    g=c.start('seal');binding=c.read(c.OUT/'live_started.json');assert binding['protocol']==c.sha(c.PROTO)
    for n,h in binding['sources'].items():c.checked(c.ROOT/n,h)
    results=[];ext={};jobs=c.read(c.PROTO)['jobs']
    for j in jobs:
        folder=c.STORE/j['id'];p=folder/'episode.json'
        if not p.exists():continue
        r=c.read(p);assert r['binding']==binding
        results.append(score(j,r,folder))
        for f in folder.iterdir():ext[f.relative_to(c.STORE).as_posix()]=c.sha(f)
    by=lambda name:[r for r in results if r['job']['scenario']==name]
    clocks=[f['optical']['wall_ms'] for r in results for f in r['frames'] if 'optical' in f]
    gates=dict(isolation=len(results)==8 and all(r['integrity'] for r in results),mechanics=len(results)==8 and all(r['mechanics'] for r in results),
        nominal=len(by('nominal'))==4 and all(r['scenario_pass'] for r in by('nominal')),
        relax_large=len(by('relax_large'))==4 and all(r['scenario_pass'] for r in by('relax_large')),
        decision_latency=len(results)==8 and all(r['timing_pass'] for r in results) and profile(clocks)['p95']<=200)
    regs={n:c.read(p) for n,p in (('main',c.REG),('learning',c.OUT/'learning_regression_bound_dll.json'))}
    original=c.read(c.LEARN)
    assert set(original['tests'])==set(regs['learning']['tests']) and original['tests_run']==regs['learning']['tests_run']
    gates['regression']=all(r['success'] for r in regs.values())
    assert not pid_list() and not any(port_open(n) for n in (c.PORT,c.PORT+20))
    hist=history();prior=c.read(c.B1);assert hist==prior['historical'];archives={}
    for f in [c.D/'delivery_manifest.json',c.D.with_name('s2u3a_v1')/'delivery_manifest.json',c.A1,c.D.with_name('s2u3b_v1')/'delivery_manifest.json',c.B1]:
        d=c.read(f);folder=f.parent;hs=d['sha256']
        for n,h in hs.items():c.checked(c.ROOT/n,h)
        assert {c.ROOT/n for n in hs if (c.ROOT/n).is_relative_to(folder)}|{f}=={p for p in folder.rglob('*') if p.is_file()}
        archives[folder.name]=len(hs)
    for n,h in c.read(c.D.with_name('s2u3b_v1')/'delivery_manifest.json')['external_sha256'].items():
        p=c.MODELS.with_name('u3b')/n;g.allow.add(p);c.checked(p,h)
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=c.ROOT).strip()==c.HEAD
    c.put(c.OUT/'s2b_summary.json',dict(binding=binding,episodes=results,not_run=[j['id'] for j in jobs if not (c.STORE/j['id']/'episode.json').exists()],
        decision_wall_ms=profile(clocks),cuda_forward_ms=profile([f['optical']['cuda_ms'] for r in results for f in r['frames'] if f.get('optical',{}).get('cuda_ms') is not None]),
        scope='Paired four-band simulation development matrix, neither independent confirmation nor certification. Acquisition/rendering clock separately reported.'))
    c.put(c.OUT/'decision.json',dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,attempted=len(results),retries=0,
        protocol=c.sha(c.PROTO),summary=c.sha(c.OUT/'s2b_summary.json'),hard_stop=True,S2C=False,holdouts=False,
        regression_evidence=dict(original_learning_success=original['success'],original_learning_errors=original['errors'],
            original_sha256=c.sha(c.LEARN),corrected_learning_sha256=c.sha(c.OUT/'learning_regression_bound_dll.json'),
            correction='Regression process only: authorize SHA-pinned native raster DLL and rigid CAD fixture. Same test inventory, no change to online permissions.')))
    files=[*c.SOURCES,c.PROTO,c.REG,c.COV,c.LEARN,*c.OUT.glob('*.json')]
    assert all(b'\r' not in p.read_bytes() for p in files)
    c.put(c.OUT/'delivery_manifest.json',dict(status='S2B_HARD_STOP',parents={c.key(p):h for p,h in c.PINS.items()},
        sha256={c.key(p):c.sha(p) for p in files},external_root=c.STORE.as_posix(),external_sha256=ext,head=c.HEAD,
        historical=hist,archive_entries_verified=archives,ports_free=[c.PORT,c.PORT+20],simulator_pids=[],decision=c.sha(c.OUT/'decision.json')))
    print(c.read(c.OUT/'decision.json'),c.sha(c.OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1] in ('main','learning','learning_bound_dll'):regress(sys.argv[1])
    else:raise ValueError('phase')
