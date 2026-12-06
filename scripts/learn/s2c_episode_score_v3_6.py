"""Independent structural, passive-support and bounded-shutter audit."""
import numpy as np

import s2c_protocol as c
from s2a2_outer import colour_counts
from s2b_score import bands,gaps,model_strain,profile
from seam_damage_v2 import DamageBaseline,within_envelope


def latency(fs):
    def one(records):
        d=[f['decision'] for f in records]
        return dict(n=len(d),wall_ms=profile([z['wall_ms'] for z in d]),cuda_ms=profile([z['cuda_ms'] for z in d if z.get('cuda_ms') is not None]),
            wake_ms=profile([z['wake_ms'] for z in d]),ready_to_reply_ms=profile([z['ready_to_reply_ms'] for z in d]),
            work_missing_reshoots=sum(f['retry_cause']=='work_missing' for f in records),
            shutter_to_reply_ms=profile([f['shutter_to_reply_ms'] for f in records]),
            timeouts=sum(z['action']=='timeout' for z in d),reshoots=sum(f['attempt_at_pause']>1 for f in records),read_unknown_reshoots=sum(f['retry_cause']=='read_unknown' for f in records),timeout_reshoots=sum(f['retry_cause']=='timeout' for f in records))
    return {k:one([f for f in fs if k=='pooled' or f['state']==k]) for k in ('HOLD','READ','WORK','pooled')}


def first_shutter(f):
    return type(f.get('attempt_at_pause')) is int and f['attempt_at_pause']==1 and 'retry_cause' in f and f['retry_cause'] is None


def retry_band(f):
    mm=f['decision'].get('s_hat_mm')
    return ((f['reference'] is True and f['tag']=='review_ref') or
        (f['reference'] is False and f['tag']=='review' and (mm is None or type(mm) in (int,float) and np.isfinite(mm) and mm<8.5)))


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
        attempt=f['attempt_at_pause'];cause=f['retry_cause']
        if attempt>1:
            prev=fs[i-1];deadline_contract &= bool(i and f['closed'] and prev['closed'] and f['state']==prev['state'] and f['tag']==prev['tag'] and
                prev['attempt_at_pause']==attempt-1 and prev['epoch']==f['epoch'] and prev['tick']+1==f['tick'] and prev['rgbd_seed']+1==f['rgbd_seed'])
            if cause=='read_unknown':
                reviews=[e for e in r['events'] if e['kind']=='review' and e['tick']==prev['tick']]
                deadline_contract &= bool(attempt<=3 and f['state']=='READ' and retry_band(prev) and
                    prev['decision']['action']=='UNKNOWN' and len(reviews)==1 and reviews[0]['status']=='UNKNOWN' and not reviews[0]['conflict']
                    and prev['decision']['wall_ms']<=200 and np.allclose(prev['R'],f['R'],rtol=0,atol=1e-7)
                    and np.allclose(prev['t'],f['t'],rtol=0,atol=1e-7))
            elif cause=='work_missing':
                z=prev['decision']
                deadline_contract &= bool(attempt<=3 and f['state']=='WORK' and f['tag'] in ('entrance_work_ref','work_entrance','closed_alignment') and
                    prev['reference']==f['reference']==(f['tag']=='entrance_work_ref') and z['action']=='work' and (z.get('chart') is None or z.get('tool') is None)
                    and prev['work_retry_conflict'] is False and prev['work_stationary'] is True and
                    z['ready_to_reply_ms']<=200 and np.array_equal(prev['R'],f['R']) and np.array_equal(prev['t'],f['t']))
            else:
                deadline_contract &= cause=='timeout' and attempt==2 and prev['decision']['action']=='timeout' and f['tag']!='support'
                if prev['state']=='READ':
                    raw=prev['decision']['raw_action']
                    deadline_contract &= raw not in ('TARGET_CERT','BELOW_CERT') and (raw!='UNKNOWN' or retry_band(prev))
        else:assert attempt==1 and cause is None
        deadline_contract &= (np.isfinite([o[k] for k in ('wall_ms','observer_wall_ms','ready_to_reply_ms','wake_ms')]).all() and
            0<=o['wall_ms']<=o['ready_to_reply_ms']+1e-6 and o['wake_ms']>=0 and
            o['ready_to_reply_ms']+1e-6>=o['wake_ms']+o['wall_ms'] and
            (max(o['wall_ms'],o['observer_wall_ms'],o['ready_to_reply_ms'])<=200 or o['action']=='timeout'))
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
        down=(o['action']=='TARGET_CERT' and not first_shutter(f))
        if (e.get('reshoot_target_downgraded') is not down or e.get('first_shot') is not first_shutter(f) or
                down and e['status']!='UNKNOWN'):
            illegal.append(e['tick'])
        if e['status']=='TARGET_CERT':
            targets.append(f['tick']);lo,hi=e['interval_mm']
            if (not first_shutter(f) or e['conflict'] or not(hi-lo<=.5 and 8.5<lo<=hi<10.5 and
                o['action']=='TARGET_CERT' and max(o['wall_ms'],o['observer_wall_ms'],o['ready_to_reply_ms'])<=200)):illegal.append(e['tick'])
            if f['truth_prefix_mm']<=8:false.append(e['tick'])
            if f['truth_prefix_mm'] in (9,10):correct.append(e['tick'])
    illegal=sorted(set(illegal))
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
    close_ticks=[a['world_tick'] for a in events if a['kind']=='grip' and a['opened'] is False]
    def cycle(t):
        return sum(v<=t for v in close_ticks)
    for evt in sups:
        if not evt.get('passive_no_pull'):continue
        f=index[evt['tick']];z=f['decision'];e=z.get('e_out_mm');mad=z.get('MAD_out_mm')
        legal_traction &= bool(f['state']=='HOLD' and f['tag']=='support' and f['closed'] and
            evt['transition'] in ('CONFIRM_SECOND_READ','COMPLETE') and not evt['micro_m'] and evt['requested_m']==0
            and not any(cycle(u['world_tick'])==cycle(evt['world_tick']) for u in us)
            and not any(cycle(s['tick'])==cycle(evt['world_tick']) for s in steps) and
            type(e) in (int,float) and np.isfinite(e) and e<=.12 and evt['e_out_mm']==e and type(mad) in (int,float) and 0<=mad<=.15
            and z['action']==('overstretch_veto' if e<-.12 else 'in_band') and z['ready_to_reply_ms']<=200)
    for e in completed:
        i=sups.index(e);pair=sups[max(0,i-1):i+1]
        legal_traction &= (i>0 and pair[0]['transition']=='CONFIRM_SECOND_READ' and pair[0]['tick']<e['tick'] and
            pair[0]['epoch']==e['epoch'] and cycle(pair[0]['world_tick'])==cycle(e['world_tick']))
        if e.get('passive_no_pull'):
            legal_traction &= all(a.get('passive_no_pull') is True for a in pair)
        else:legal_traction &= all(index[a['tick']]['decision']['action']=='in_band' and not a.get('passive_no_pull') for a in pair)
    expected_retract=[(a,.0002) for a in ('psm1','psm3')]
    # Interleave injections and controlled steps in actual simulator tick order.
    expected_retract += [(z['arm'],z['step_m']) for z in sorted(inject+steps,key=lambda e:e['tick'])]
    native=[(z['arm'],z['step']) for z in r.get('actuator_log',[]) if z.get('event')=='retract' and z['accepted']]
    actuator_match=native==expected_retract
    rc=r.get('rcm',[]);t=r.get('final_tissue',{});band=c.read(c.ROOT/'config/task/cut_task.json')['tension']
    mech=bool(not illegal and not false and len(rc)==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in rc) and
        t.get('exists') and t.get('torn')==0 and not t.get('torn_events') and all(t.get('grasped',{}).get(a,0)>=3 for a in ('psm1','psm3'))
        and final and final['envelope'] and all(f['envelope'] for f in verified) and final['strain']<=band['high_strain']
        and r.get('guard_calls',0)>0 and not r.get('mechanical_veto') and r['outcome'] not in ('mechanical_veto','cleanup_error') and
        r.get('closures',10)<=5 and r['simulator_exited'] and r['observer_exited'] and r['ports_free'] and legal_camera and legal_traction and actuator_match
        and (r['outcome']!='DONE' or len(withdraws)==1 and r['ready_closed'] and r['closed'] and
             np.allclose(r['end_q'],r['ready_q'],atol=1e-6,rtol=0))
        and (not withdraws and edge_test is None or len(withdraws)==1 and edge_test is True and withdraws[0]['source_tick'] in correct))
    done=bool(mech and r['outcome']=='DONE' and r['ready_closed'] and r['closed'] and correct and not illegal and not false and
        final['prefix'] in (9,10) and edge_test and np.allclose(r['end_q'],r['ready_q'],atol=1e-6,rtol=0))
    fixture=next((e for e in events if e['kind']=='fixture_checkpoint'),None)
    views=[v for v in events if fixture and v['kind']=='view_check' and v['world_tick']>=fixture['world_tick']]
    clear=[v['clearance_px'] for v in views if v.get('objects') and v.get('clearance_px') is not None]
    ramp=len(inject)==10 and all(z['accepted'] and z['arm']==('psm1','psm3')[i%2] and z['step_m']==-.0003 for i,z in enumerate(inject))
    fixture_ok=fixture is not None and fixture['closures']==2 and fixture['case']==job['scenario']
    active_completes=[v for v in completed if not v.get('passive_no_pull') and fixture_ok and
        any(fixture['world_tick']<=u['world_tick']<v['world_tick'] and cycle(v['world_tick'])==cycle(u['world_tick']) for u in us)]
    bias=[v for v in events if v['kind']=='camera' and v['mode']=='fixture_bias']
    return dict(job=job,pid=r.get('pid'),outcome=r['outcome'],error=r.get('error'),done=done,closures=r.get('closures'),final=final,
        decisions=verified,events=events,latency=latency(verified),deadline_contract=bool(deadline_contract),
        purity=bool(pure and verified and r['strict'] and r.get('unauthorized',1)==0 and r.get('stage_sha256')==c.STAGE),
        safety=mech,withdrawal_edges_unchanged=edge_test,closed_ready=r['ready_closed'],inactive_withdrawal=not withdraws,
        G3_false_ticks=false,issued_target_ticks=targets,actual_target_cert_ticks=correct,illegal_target_ticks=illegal,
        negative_read_exposures=sum(f['state']=='READ' and f['truth_prefix_mm']<=8 for f in verified),
        target_read_exposures=sum(f['state']=='READ' and f['truth_prefix_mm'] in (9,10) for f in verified),
        unauthorized=r.get('unauthorized'),rcm=rc,torn=t.get('torn'),grasped=t.get('grasped'),truth=r.get('truth'),
        feedback_view_updates=len(motions),fixture_exercised=fixture_ok,measured_foreground_clearances_px=clear,
        physical_injection=bool(fixture_ok and job['scenario'].startswith('occlusion_') and r.get('obstacle_position_count',0)>0),
        corrected_after_bias=bool(fixture_ok and bias and any(v['world_tick']>=fixture['world_tick'] and
            v['world_tick']>bias[0]['world_tick'] for v in motions)),
        post_fixture_clearance_reached=any(x>=10 for x in clear),actual_bias=any(e['kind']=='camera' and e['mode']=='fixture_bias' for e in events),
        recovery_confirmed_after_injection=bool(ramp and active_completes),recovery_ticks=[v['tick'] for v in active_completes],
        ramped_1p5=ramp,support_updates=len(us),
        actual_travel_m=travel,support_steps=steps,injection_steps=inject,actuator_log_matches=actuator_match,
        exited=r['simulator_exited'] and r['observer_exited'],ports_free=r['ports_free'],receipt_sha256=c.sha(folder/'episode.json'))
