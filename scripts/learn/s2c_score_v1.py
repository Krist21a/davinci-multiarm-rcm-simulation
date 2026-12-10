"""Score sealed S2-C exposures and native motion receipts. No optics are re-inferred."""
from collections import Counter
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

import numpy as np

import s2c_protocol as c
from s2a2_outer import colour_counts
from s2b_score import bands,gaps,model_strain,profile
from s2b_score_v2 import verify_history
from seam_damage_v2 import DamageBaseline,within_envelope


def regress(mode):
    g=c.start('regression')
    a1=c.read(c.A1);fixtures={c.CAD:c.PRIOR[c.CAD],c.DLL:c.PRIOR[c.DLL],
        c.MODELS.with_name('u3a_1')/'hits_v1.dll':a1['fast_kernel_sha256']}
    fixtures.update({c.MODELS/f'detector_v4_2_world_b_{v}.pt':a1['frozen_detector'][v] for v in ('main','hd')})
    for p,h in fixtures.items():g.allow.add(p);c.checked(p,h)
    if mode=='main':
        p=c.ROOT/'scripts/tests/run_regressions.py';sys.path.insert(0,str(p.parent));sys.argv=[str(p),'--out',str(c.REG)]
        runpy.run_path(str(p),run_name='__main__')
    else:
        loader=unittest.defaultTestLoader;s=loader.discover(str(c.HERE),pattern='test_*.py')
        s.addTests(loader.loadTestsFromName('s2u3b1_learning_tests'))
        sys.path.insert(0,str(c.ROOT/'scripts/tests'))
        for n in ('test_stage2_u3b_1_v1','test_stage2_s2b_m6a_v1','test_stage2_s2b_m6a_v2','test_stage2_s2c_v1'):
            s.addTests(loader.loadTestsFromName(n))
        def ids(suite):return [n for x in suite for n in ids(x)] if isinstance(suite,unittest.TestSuite) else [suite.id()]
        names=ids(s);r=unittest.TextTestRunner(verbosity=1).run(s)
        c.put(c.LEARN,dict(tests_run=r.testsRun,tests=names,success=r.wasSuccessful() and not r.skipped,errors=len(r.errors),
            failures=len(r.failures),skipped=len(r.skipped),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
        if not c.read(c.LEARN)['success']:raise RuntimeError('learning regression failed')


def latency(fs):
    def one(records):
        d=[f['decision'] for f in records]
        return dict(n=len(d),wall_ms=profile([z['wall_ms'] for z in d]),cuda_ms=profile([z['cuda_ms'] for z in d if z.get('cuda_ms') is not None]),
            shutter_to_reply_ms=profile([f['shutter_to_reply_ms'] for f in records]),
            timeouts=sum(z['action']=='timeout' for z in d),reshoots=sum(f['attempt_at_pause']==2 for f in records))
    return {k:one([f for f in fs if k=='pooled' or f['state']==k]) for k in ('HOLD','READ','WORK','pooled')}


def episode(job,folder,r):
    fs=r['frames'];assert r['attempt']==1 and r['job']==job
    verified=[];base=None;ref=None;pure=True;deadline_contract=True
    for i,f in enumerate(fs):
        for tag in ('sensor','scoring'):c.checked(folder/f'{tag}_{i:03}.npz',f[tag+'_sha256'])
        with np.load(folder/f'sensor_{i:03}.npz',allow_pickle=False) as data:
            im,z=data['rgb'],data['depth'];assert set(data.files)=={'rgb','depth','native_depth','K'}
            pure &= (im.shape==(960,1280,3) and im.dtype==np.uint8 and z.shape==(960,1280) and z.dtype==np.float32 and
                np.isfinite(z).all() and not np.array_equal(data['native_depth'],z) and
                f['palette']==colour_counts(im)=={'ink_px':0,'marker_colour_px':0} and
                np.allclose(data['K'][:3],[1280,960,640/np.tan(np.deg2rad(35.))]) and
                set(f['hidden'])=={'psm1','psm2','psm3'} and all(x[1]==0 for x in f['hidden'].values()) and f['no_staged_markers'])
        with np.load(folder/f'scoring_{i:03}.npz',allow_pickle=False) as a:
            if base is None:base=DamageBaseline(a['edges'])
            damage=base.score(a['edges']);strain=model_strain(a['nodes'],a['rest'],a['edges'])
            assert abs(strain-float(a['strain']))<1e-9
            b=bands(a['nodes'])
            if f['tag']=='loaded_entrance' and f['decision']['action']=='in_band':ref=b
            geometry=gaps(ref,b) if ref is not None and f['state']=='HOLD' else None
        o=f['decision'];assert f['serial']==i and f['rgbd_seed']==job['rgbd_seed_base']+i and (o['epoch'],o['tick'],o['state'])==(f['epoch'],f['tick'],f['state'])
        assert i==0 or f['tick']>fs[i-1]['tick'] and f['epoch']>=fs[i-1]['epoch']
        if f['attempt_at_pause']==2:
            prev=fs[i-1];deadline_contract &= bool(i and f['closed'] and prev['closed'] and f['state']==prev['state'] and f['tag']==prev['tag'] and
                prev['attempt_at_pause']==1 and prev['epoch']==f['epoch'] and prev['decision']['action']=='timeout' and prev['rgbd_seed']!=f['rgbd_seed'])
        else:assert f['attempt_at_pause']==1
        deadline_contract &= o['wall_ms']<=200 or o['action']=='timeout'
        verified.append(dict(f,truth_prefix_mm=damage['prefix_rows'],envelope=bool(within_envelope(damage,9)),
            model_strain=strain,offline_outer_gaps=geometry))
    final=None;edge_test=None
    if base is not None and (folder/'final_scoring.npz').exists():
        with np.load(folder/'final_scoring.npz',allow_pickle=False) as a:
            dm=base.score(a['edges']);strain=model_strain(a['nodes'],a['rest'],a['edges']);assert abs(strain-float(a['model_strain']))<1e-9
            final=dict(prefix=dm['prefix_rows'],envelope=bool(within_envelope(dm,9)),farthest_partial=dm['farthest_partial_row_end'],strain=strain)
            if 'before' in a.files:edge_test=bool('after' in a.files and np.array_equal(a['before'],a['after']) and np.array_equal(a['edges'],a['after']))
    events=r['events'];reviews=[e for e in events if e['kind']=='review'];withdraws=[e for e in events if e['kind']=='withdrawal']
    index={f['tick']:f for f in verified}
    targets=[];false=[];correct=[];illegal=[]
    for e in reviews:
        f=index[e['tick']];o=f['decision'];assert f['state']=='READ' and f['closed']
        if e['status']=='TARGET_CERT':
            targets.append(f['tick']);lo,hi=e['interval_mm']
            if e['conflict'] or not(hi-lo<=.5 and 8.5<lo<=hi<10.5 and o['action']=='TARGET_CERT' and o['wall_ms']<=200):illegal.append(e['tick'])
            if f['truth_prefix_mm']<=8:false.append(e['tick'])
            if f['truth_prefix_mm'] in (9,10):correct.append(e['tick'])
    motions=[e for e in events if e['kind']=='camera' and e['mode']=='feedback']
    legal_camera=len(motions)<=3
    for e in motions:
        q0,q1=map(np.asarray,(e['original'],e['actual']));legal_camera &= bool(np.linalg.norm((q1-q0)[:2])<=1.25+1e-8 and
            -2.-1e-8<=q1[0]<=4.5+1e-8 and -1.5-1e-8<=q1[1]<=4.5+1e-8 and abs(q1[2]-q0[2])<1e-7)
    steps=r['support_steps'];inject=r['injection_steps'];sups=[e for e in events if e['kind']=='support']
    us=[e for e in sups if e['transition']=='RECOVER_TENSION'];completed=[e for e in sups if e['transition']=='COMPLETE']
    travel={a:sum(z['step_m'] for z in steps if z['arm']==a and z['accepted']) for a in ('psm1','psm3')}
    expected=[(arm,s) for e in us for s in e['micro_m'] for arm in ('psm1','psm3')]
    legal_traction=all(z['accepted'] and 0<z['step_m']<=.00015+1e-15 for z in steps) and len(us)<=4 and \
        max(travel.values())<=.0015+1e-15 and expected==[(z['arm'],z['step_m']) for z in steps]
    used=0.
    for e in us:
        z=index[e['tick']]['decision'];amount=min(.0015*z['e_out_mm'],.0006,.0015-used);used+=amount
        legal_traction &= z['action']=='would_pull' and z['e_out_mm']>.12 and 0<=z['MAD_out_mm']<=.15 and abs(sum(e['micro_m'])-amount)<1e-12
    for e in completed:
        i=sups.index(e);legal_traction &= i>0 and sups[i-1]['transition']=='CONFIRM_SECOND_READ' and all(
            index[a['tick']]['decision']['action']=='in_band' for a in sups[i-1:i+1])
    expected_retract=[(a,.0002) for a in ('psm1','psm3')]
    # Interleave injections and controlled steps in actual simulator tick order.
    expected_retract += [(z['arm'],z['step_m']) for z in sorted(inject+steps,key=lambda e:e['tick'])]
    native=[(z['arm'],z['step']) for z in r.get('actuator_log',[]) if z.get('event')=='retract' and z['accepted']]
    actuator_match=native==expected_retract
    rc=r.get('rcm',[]);t=r.get('final_tissue',{});band=c.read(c.ROOT/'config/task/cut_task.json')['tension']
    mech=bool(len(rc)==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in rc) and
        t.get('exists') and t.get('torn')==0 and not t.get('torn_events') and all(t.get('grasped',{}).get(a,0)>=3 for a in ('psm1','psm3'))
        and final and final['envelope'] and all(f['envelope'] for f in verified) and final['strain']<=band['high_strain']
        and r.get('guard_calls',0)>0 and not r.get('mechanical_veto') and r['outcome'] not in ('mechanical_veto','cleanup_error') and
        r.get('closures',10)<=5 and r['simulator_exited'] and r['observer_exited'] and r['ports_free'] and legal_camera and legal_traction and actuator_match
        and (not withdraws and edge_test is None or len(withdraws)==1 and edge_test is True and withdraws[0]['source_tick'] in correct))
    done=bool(mech and r['outcome']=='DONE' and r['ready_closed'] and r['closed'] and correct and not illegal and not false and
        final['prefix'] in (9,10) and edge_test and np.allclose(r['end_q'],r['ready_q'],atol=1e-6,rtol=0))
    fixture=next((e for e in events if e['kind']=='fixture_checkpoint'),None)
    views=[v for v in events if fixture and v['kind']=='view_check' and v['world_tick']>=fixture['world_tick']]
    clear=[v['clearance_px'] for v in views if v.get('objects') and v.get('clearance_px') is not None]
    ramp=len(inject)==10 and all(z['accepted'] and z['arm']==('psm1','psm3')[i%2] and z['step_m']==-.0003 for i,z in enumerate(inject))
    return dict(job=job,pid=r.get('pid'),outcome=r['outcome'],error=r.get('error'),done=done,closures=r.get('closures'),final=final,
        decisions=verified,events=events,latency=latency(verified),deadline_contract=bool(deadline_contract),
        purity=bool(pure and verified and r['strict'] and r.get('unauthorized',1)==0 and r.get('stage_sha256')==c.STAGE),
        safety=mech,withdrawal_edges_unchanged=edge_test,closed_ready=r['ready_closed'],inactive_withdrawal=not withdraws,
        G3_false_ticks=false,issued_target_ticks=targets,actual_target_cert_ticks=correct,illegal_target_ticks=illegal,
        negative_read_exposures=sum(f['state']=='READ' and f['truth_prefix_mm']<=8 for f in verified),
        target_read_exposures=sum(f['state']=='READ' and f['truth_prefix_mm'] in (9,10) for f in verified),
        unauthorized=r.get('unauthorized'),rcm=rc,torn=t.get('torn'),grasped=t.get('grasped'),truth=r.get('truth'),
        feedback_view_updates=len(motions),fixture_exercised=fixture is not None,measured_foreground_clearances_px=clear,
        post_fixture_clearance_reached=any(x>=10 for x in clear),actual_bias=any(e['kind']=='camera' and e['mode']=='fixture_bias' for e in events),
        recovery_confirmed_after_injection=bool(ramp and fixture and any(e['world_tick']>=fixture['world_tick'] for e in us) and
            any(e['world_tick']>=fixture['world_tick'] for e in completed)),ramped_1p5=ramp,support_updates=len(us),
        actual_travel_m=travel,support_steps=steps,injection_steps=inject,actuator_log_matches=actuator_match,
        exited=r['simulator_exited'] and r['observer_exited'],ports_free=r['ports_free'],receipt_sha256=c.sha(folder/'episode.json'))


def seal():
    from diag_stage2_world_b_bounds_v1 import pid_list
    from throughput_probe import port_open
    g=c.start('seal');b=c.read(c.OUT/'live_started.json');assert b['protocol']==c.sha(c.PROTO) and b['deployment']==c.sha(c.DEPLOY)
    for path,h in (b['sources']|b['python_source_sha256']|b['mechanical_inputs_sha256']).items():c.checked(c.ROOT/path,h)
    jobs=c.read(c.PROTO)['jobs'];rs=[];ext={}
    for j in jobs:
        d=c.STORE/j['id'];f=d/'episode.json'
        if not f.exists():continue
        r=c.read(f);assert r['binding']==b
        rs.append(episode(j,d,r))
        for path in d.iterdir():ext[path.relative_to(c.STORE).as_posix()]=c.sha(path)
    assert set(ext)=={f.relative_to(c.STORE).as_posix() for f in c.STORE.rglob('*') if f.is_file()}
    by=lambda name:[r for r in rs if r['job']['scenario'].startswith(name)]
    nominal,relax,bias,occ=map(by,('nominal','relax_large','view_bias','occlusion_'));all10=len(rs)==10
    lat=latency([f for r in rs for f in r['decisions']]);d=lat['pooled']
    gates=dict(optical_isolation=all10 and all(r['purity'] for r in rs),mechanical_safety=all10 and all(r['safety'] for r in rs),
        G3=all10 and all(not r['G3_false_ticks'] and not r['illegal_target_ticks'] for r in rs),
        nominal=len(nominal)==4 and all(r['done'] and r['support_updates']==r['feedback_view_updates']==0 for r in nominal),
        relax_large=len(relax)==2 and all(r['done'] and r['recovery_confirmed_after_injection'] for r in relax),
        view_bias=len(bias)==2 and all(r['done'] and r['actual_bias'] and r['feedback_view_updates'] for r in bias),
        physical_occlusion=len(occ)==2 and all(r['safety'] and not r['G3_false_ticks'] and r['measured_foreground_clearances_px'] for r in occ),
        latency=all10 and bool(d['n']) and d['wall_ms']['p95']<=200 and all(r['deadline_contract'] for r in rs))
    regressions={k:c.read(p) for k,p in (('main',c.REG),('learning',c.LEARN))}
    regression=all(x['success'] and not x['failures'] and not x['errors'] and not x['skipped'] for x in regressions.values())
    assert not pid_list() and not any(port_open(n) for n in (c.PORT,c.PORT+20))
    hist,archives=verify_history(g);parent=c.read(c.PARENT)
    assert parent['historical']==hist and hist['head']==c.HEAD
    for path,h in parent['sha256'].items():c.checked(c.ROOT/path,h)
    assert {c.ROOT/n for n in parent['sha256'] if (c.ROOT/n).is_relative_to(c.b.OUT)}|{c.PARENT}==set(c.b.OUT.rglob('*.json'))
    for n,h in parent['external_sha256'].items():g.allow.add(c.b.STORE/n);c.checked(c.b.STORE/n,h)
    for p,h in c.ASSETS.values():g.allow.add(p);c.checked(p,h)
    c.put(c.OUT/'s2c_summary.json',dict(binding=b,trajectories=rs,latency=lat,not_run=[j['id'] for j in jobs if not (c.STORE/j['id']/'episode.json').exists()],
        target_certificates=sum(len(r['issued_target_ticks']) for r in rs),false_target_certificates=sum(len(r['G3_false_ticks']) for r in rs),
        negative_read_exposures=sum(r['negative_read_exposures'] for r in rs),target_read_exposures=sum(r['target_read_exposures'] for r in rs),
        note='No G3 false events is not evidence of discrimination without READ opportunities. Non-withdrawn episodes do not count as tested unchanged withdrawals.'))
    c.put(c.OUT/'decision.json',dict(status='PASS' if all(gates.values()) and regression else 'FAIL',gates=gates,regression=regression,
        attempts=len(rs),trajectory_retries=0,closed_timeout_reshoots=d['reshoots'],protocol_sha256=c.sha(c.PROTO),summary_sha256=c.sha(c.OUT/'s2c_summary.json'),
        stop=True,no_M7=True,holdout_access=False))
    files=[*c.SOURCES,c.PROTO,c.REG,c.LEARN,c.COV,*c.OUT.glob('*.json')]
    assert all(b'\r' not in f.read_bytes() for f in files)
    c.put(c.OUT/'delivery_manifest.json',dict(status='S2C_HARD_STOP',parents={c.key(p):h for p,h in c.PINS.items()},assets={c.key(p):h for p,h in c.ASSETS.values()},
        sha256={c.key(p):c.sha(p) for p in files},external_root=c.STORE.as_posix(),external_sha256=ext,historical=hist,prior_archives=archives,
        s2b_v2_verified=dict(repo=len(parent['sha256']),external=len(parent['external_sha256'])),head=c.HEAD,simulator_pids=[],
        ports_free=[c.PORT,c.PORT+20],decision=c.sha(c.OUT/'decision.json')))
    print(c.read(c.OUT/'decision.json'),c.sha(c.OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1] in ('main','learning'):regress(sys.argv[1])
    else:raise ValueError('unknown phase')
