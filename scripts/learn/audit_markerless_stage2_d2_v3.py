"""Independent disk audit: verify actual frames/edges, not the collector's intended prefix."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import shutil

import numpy as np

import stage2_d2_protocol_v3 as cfg
import stage2_world_b_capture as native
import run_stage2_u1_smoke as prior
from seam_damage_v2 import DamageBaseline, KEYS, ROW_ENDS, within_envelope
from throughput_probe import port_open


def pct(x):
    return dict(n=len(x),**dict(zip(('min','p05','p50','p95','max'),map(float,np.percentile(x,[0,5,50,95,100]))))) if len(x) else dict(n=0,min=None,p05=None,p50=None,p95=None,max=None)


def points(cad,features):
    pin=cad['420179_hinge_Y'];assert len(features)==32
    v=np.stack([cad['420179_'+e['name'].split('_v')[0]+'_V'][int(e['name'].split('_v')[1])] for e in features])
    assert np.allclose((v+pin)*1000,[e['xyz_closed_yaw_mm'] for e in features],rtol=0,atol=1e-10)
    return pin,v,np.array([e['side'] for e in features])


def accum():
    return dict(n=0,on_sensor=0,visible=0,inside=0,dist=[])


def margins(bank,xyz,z,intr,tol,cam,family):
    w,h,f,far=intr;den=xyz[:,2]
    uv=np.array([w,h])/2-.5-f*xyz[:,:2]/np.where(den>0,den,1)[:,None]
    on=(den>0)&(den<far)&np.isfinite(uv).all(1)&(uv>=0).all(1)&(uv<=[w-1,h-1]).all(1)
    x,y=np.rint(np.where(on[:,None],uv,0)).astype(int).T;dz=z[y,x]
    vis=on&np.isfinite(dz)&(dz>0)&((abs(dz-den)<tol) if family=='material' else (abs(dz-den)<=tol))
    for n,sc in ((384,1),(512,1),(384,2)) if cam=='hd' else ((384,1),):
        q=(uv[vis]+.5)/sc-.5-(np.array([w,h])/sc-n)/2
        d=np.min(np.column_stack((q,n-1-q)),axis=1);name=f'{cam}/{family}/{n}@{sc}'
        x=bank.setdefault(name,accum())
        x['n']+=len(on);x['on_sensor']+=int(on.sum());x['visible']+=len(d);x['inside']+=int((d>=0).sum());x['dist'].extend(d.tolist())
    return bool(on.all()) and vis.any()


def reduced(b):
    return {k:dict(n=x['n'],on_sensor=x['on_sensor'],visible=x['visible'],inside=x['inside'],
        fraction_in_crop=x['inside']/x['visible'] if x['visible'] else None,margin_px=pct(x['dist'])) for k,x in b.items()}


def combine(out,b):
    for k,v in b.items():
        x=out.setdefault(k,accum())
        for n in ('n','on_sensor','visible','inside'): x[n]+=v[n]
        x['dist'].extend(v['dist'])


def structural(edges,nodes,a):
    # Reconstruct a fully live baseline from the canonical topology, never from
    # requested/recorded outcome. Verify masks as well as the centreline prefix.
    base=DamageBaseline(np.column_stack([KEYS,np.ones(len(KEYS),dtype=int)]))
    s=base.score(edges);prefix=s['prefix_rows']
    deads={tuple(sorted(map(int,x[:2]))) for x in edges if not x[2]}
    ends=set(int(t-1) for k,t in zip(KEYS,ROW_ENDS,strict=True) if tuple(k) in deads)
    full=set()
    for j,faces in enumerate(s['faces']):
        if not any(faces) or any({(k,k+1),(k,k+25),(k+1,k+24)}<=deads for k in (j*24+i for i in (8,9,10,12,13,14))):
            full.add(j)
    return int(prefix),bool(int(a['label_prefix_mm'])==prefix and np.array_equal(a['label_full_rows'],sorted(full))
        and np.array_equal(a['label_partial_rows'],sorted(ends-full)) and int(a['label_farthest_full_row_end'])==s['farthest_row_end']
        and int(a['label_farthest_partial_row_end'])==s['farthest_partial_row_end']
        and all(bool(a['label_damage_within_'+str(g)])==within_envelope(s,g) for g in (9,10))
        and float(a['label_cut_length_m'])==prefix*.001 and np.allclose(a['label_cut_front'],nodes[prefix,11:13].mean(0),atol=1e-14,rtol=0))


def relax_trace(e,m,observations):
    if not e['relax_stages_mm']:
        return not m.get('relax_commands') and not observations
    trace=m.get('relax_commands',[])
    if len(trace)!=len(observations) or len(trace)!=len(e['relax_stages_mm']):
        return False
    last=0.
    for i,(stage,move,obs) in enumerate(zip(e['relax_stages_mm'],trace,observations,strict=True)):
        delta=(stage-last)*.001
        # Independent observed arm events, not the planned microstep count alone.
        n=5 if i==0 else int(np.ceil(abs(delta)/.00015))
        if i==0 and stage!=-1.5 or move['n']!=n or move['delta_m']!=delta:
            return False
        events=move['events']
        if [x['arm'] for x in events]!=['psm1','psm3']*n or any(
                x['accepted'] is not True or abs(x['step_m']-delta/n)>1e-15 for x in events):
            return False
        if len(obs['per_arm_offset_mm'])!=2 or not np.allclose(obs['per_arm_offset_mm'],stage,atol=1e-8,rtol=0):
            return False
        last=stage
    return last==0.


def inspect_ep(e,m,folder,cad,fk,seen_seeds,all_crops,work_crops):
    assert m['episode']==e and m['attempt']==1 and m['protocol_sha256']==cfg.sha(cfg.PROTO)
    hist=Counter();total=0;frames=m['frames'];palette=Counter();pairs={};ref=None;labels_ok=clean=seeds_ok=True
    if frames:
        assert m['stage_sha256']=='ab79740061a8a7551dee3de89cc9edc01bd7165e85c7f558f8326834320f18c8'
    pin,v,side=cad;corner=None;crops={};rel=[];names=set();hidden_frames=zero_palette_frames=0
    for j,f in enumerate(frames):
        path=folder/f['name']
        assert path.parent==folder and path.name not in names and path.name==f'frame_{j:03d}.npz'
        names.add(path.name);assert cfg.sha(path)==f['sha256'] and path.stat().st_size==f['bytes']
        total+=f['bytes']
        seeds=cfg.frame_seeds(e['seed'],j)
        assert not (seen_seeds&set(seeds.values())) and all(f[k]==n for k,n in seeds.items())
        seen_seeds.update(seeds.values())
        with np.load(path,allow_pickle=False) as a:
            n=a['label_nodes'];assert n.shape==(14,24,3) and np.isfinite(n).all()
            k,ok=structural(a['label_tissue_alive'],n,a);labels_ok &= ok and k==f['prefix_mm']
            for key in ('label_tcp_M','label_yaw_M','sensor_fk_tcp_M'):
                assert a[key].shape==(4,4) and np.isfinite(a[key]).all()
            assert np.isfinite([float(a[k]) for k in ('label_grip','label_jaw_rad','sensor_fk_jaw_rad')]).all()
            fk_M=np.eye(4);fk_M[:3]=fk.pose(f['encoder_q'])
            expected=native.make_stream_rgb_fk(np.zeros((1,1,3),np.uint8),a['intrinsics'],fk_M,f['encoder_jaw_rad'],seeds['fk_seed'])
            seeds_ok &= np.array_equal(expected['corrupted_tcp_M'],a['sensor_fk_tcp_M']) and float(a['sensor_fk_jaw_rad'])==expected['corrupted_jaw_rad']
            if f['role']=='loaded_ref':
                assert ref is None and k==0;ref=n.copy()
            if f['role'] in ('review_closed','review_closed_ref') and f['closed'] and f['at_entrance']:
                hist[k]+=1
            if f['role'] in ('loaded_ref','review_closed_ref','review_closed','work_closed_entrance'):
                pairs.setdefault(f['closures'],[]).append((f['role'],k,f['closed'] and f['at_entrance'],f['ecm_q']))
            if f['role']=='relax_hold':
                assert ref is not None
                rr=[4,6,8,10];gaps={}
                for l,r in ((1,22),(1,14),(9,22)):
                    diff=1000*(np.linalg.norm(ref[rr,l]-ref[rr,r],axis=1)-np.linalg.norm(n[rr,l]-n[rr,r],axis=1))
                    gaps[f'{l},{r}']=float(np.median(diff))
                rel.append(dict(frame=j,gaps_mm=gaps,per_arm_offset_mm=[1000*(v[0]-.0002) for v in f['travel_m'].values()]))
            theta=side*float(a['label_jaw_rad'])/2;c,s=np.cos(theta),np.sin(theta);Y=a['label_yaw_M']
            jaw=(np.column_stack((c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1],v[:,2]))+pin)@Y[:3,:3].T+Y[:3,3]
            material=n[np.ix_([0,2,4,6,8,10],[1,9,14,22])].reshape(-1,3)
            this={};all_hd=True
            for cam,pre,w,h in [('main','',640,480),('hd','hd_',1280,960)]:
                R,t,z,intr,rgb=[a[pre+x] for x in ('cam_R','cam_t','depth','intrinsics','rgb')]
                assert z.shape==(h,w) and rgb.shape==(h,w,3) and rgb.dtype==np.uint8 and z.dtype==np.float32
                assert np.isfinite(z).all() and np.allclose(intr[:3],[w,h,w*.5/np.tan(np.deg2rad(35))])
                assert np.array_equal(R,a['cam_R']) and np.array_equal(t,a['cam_t'])
                vals=native.colour_counts(rgb);assert vals==f['palette'][pre or 'main']
                clean &= not any(vals.values())
                palette.update({cam+'_'+s:n for s,n in vals.items()})
                for fam,pts,tol in [('material',material,.003),('jaw',jaw,.0005)]:
                    on=margins(this,(pts-t)@R,z,intr,tol,cam,fam)
                    if cam=='hd': all_hd &= bool(on)
            combine(crops,this)
            if f['role'] not in ('review_closed','review_closed_ref'):
                assert np.all(cfg.LOW<=f['ecm_q']) and np.all(f['ecm_q']<=cfg.HIGH)
                combine(work_crops,this)
            if f['role']=='loaded_ref' and e['extreme_corner'] is not None:
                corner=dict(id=e['extreme_corner'],actual=f['ecm_q'],on_hd=all_hd,crop=reduced(this))
            hidden=f['three_green_hidden'] and set(f['green_readback'])=={'psm1','psm2','psm3'} and all(
                v==m['green'][arm]['after'] and v[1]==0 and not v[0]&m['green'][arm]['render_bit'] and v[2:]==m['green'][arm]['before'][2:] for arm,v in f['green_readback'].items())
            clean &= hidden
            hidden_frames+=int(hidden)
            zero_palette_frames+=int(all(not any(counts.values()) for counts in f['palette'].values()))
    assert names=={p.name for p in folder.glob('*.npz')} and not list(folder.glob('*.tmp*'))
    combine(all_crops,crops)
    roles=Counter(f['role'] for f in frames);clos=m.get('closures',0)
    pair_ok=set(pairs)==set(range(clos+1))
    for i,x in pairs.items():
        pair_ok &= (len(x)==2 and x[0][0]==('loaded_ref' if i==0 else 'work_closed_entrance') and x[1][0]==('review_closed_ref' if i==0 else 'review_closed')
                    and x[0][1]==x[1][1] and x[0][2] and x[1][2] and np.allclose(x[0][3],e['ecm_work_ep'],rtol=0,atol=1e-6)
                    and np.allclose(x[1][3],native.REVIEW,rtol=0,atol=1e-6))
    truth=m['truth'];unpermitted=cfg.unauthorized(m)
    assert m['truth_strict'] is True and unpermitted>=0
    rcm=m.get('rcm',[]);tissue=m.get('tissue',{})
    safe=len(rcm)==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in rcm) and not tissue.get('torn',1) and not unpermitted and 'dataset_label' in truth and 0<clos<=5 and not m.get('mechanical_veto')
    relax_ok=True
    if e['scenario']=='relax_large':
        relax_ok=len(rel)==len(e['relax_stages_mm']) and all(np.allclose(z['per_arm_offset_mm'],step,rtol=0,atol=1e-8) for z,step in zip(rel,e['relax_stages_mm']))
        if relax_ok:
            for pair in ('1,22','1,14','9,22'):
                g=[z['gaps_mm'][pair] for z in rel]
                relax_ok &= g[0]>.12 and abs(g[-1])<=.12 and all(a>b for a,b in zip(g,g[1:]))
    scenario_ok=True
    if e['scenario']=='view_bias':
        scenario_ok=roles['bias_closed']==1 and roles['bias_correction_closed']==2
    if e['scenario'].startswith('occlusion_'):
        pos=m.get('obstacle_positions',[])
        scenario_ok=bool(pos) and roles['occlusion_closed']==1 and (len(pos)==1 if e['scenario']=='occlusion_fixed' else len({x['offset_m'] for x in pos})>=2)
    if e['parallax_q'] is not None:
        scenario_ok &= roles['parallax_closed']==1 and all(f['at_entrance'] and f['closed'] and np.allclose(f['ecm_q'],e['parallax_q'],atol=1e-6,rtol=0) for f in frames if f['role']=='parallax_closed')
    trace_ok=relax_trace(e,m,rel)
    usable=(m['outcome'] in ('complete','finished_off_target') and bool(frames) and pair_ok and
            labels_ok and seeds_ok and clean and safe and scenario_ok and trace_ok)
    assert m['outcome'] not in ('complete','finished_off_target') or (
        m['last_prefix_mm'] in hist and pairs[clos][1][1]==m['last_prefix_mm']
        and (m['outcome']=='complete')==(m['last_prefix_mm']==e['terminal_target_mm']))
    return dict(split=e['split'],index=e['index'],seed=e['seed'],guide=e['guide_band_m'],scenario=e['scenario'],target=e['terminal_target_mm'],work=e['ecm_work_ep'],
        outcome=m['outcome'],reason=m.get('error'),actual=m.get('last_prefix_mm'),frames=len(frames),closures=clos,closed_review_hist=dict(hist),
        roles=roles,paired=bool(pair_ok),scenario_exercised=bool(scenario_ok),ports_free=m['ports_free'],simulator_exited=m['simulator_exited'],pid=m.get('pid'),
        wall_s=m['wall_s'],start_epoch_s=m['start_epoch_s'],end_epoch_s=m['end_epoch_s'],npz_bytes=total,crop=reduced(crops),corner=corner,
        palette=palette,clean=bool(clean) and bool(frames),labels_verified=bool(labels_ok and seeds_ok),safety=bool(safe),unauthorized_truth_reads=unpermitted,
        model_torn=tissue.get('torn'),rcm_failures=[x['failures'] for x in rcm],collision_blocks=[x['collision_blocks'] for x in rcm],
        zero_palette_frames=zero_palette_frames,three_green_hidden_frames=hidden_frames,usable=bool(usable),
        relax=rel,relax_commands_verified=bool(trace_ok),relax_pass=bool(relax_ok and trace_ok))


def histogram(rows):
    return {str(i):dict(episodes=sum(i in r['closed_review_hist'] for r in rows),review_frames=sum(r['closed_review_hist'].get(i,0) for r in rows)) for i in range(11)}


def audit_batch(preflight):
    cfg.lock();p=cfg.read(cfg.PROTO);splits=['D2_preflight'] if preflight else ['D2_train','D2_cal','D2_val']
    base=cfg.PFSTORE if preflight else cfg.STORE;progress=cfg.read(cfg.OUT/('preflight_progress.json' if preflight else 'progress.json'))
    assert not progress['active'];by_key={(r['split'],r['index']):r for r in progress['results']};assert len(by_key)==len(progress['results'])
    assert cfg.sha(prior.CAD)==prior.CAD_SHA
    with np.load(prior.CAD,allow_pickle=False) as cad: features=points(cad,cfg.read(cfg.ROOT/cfg.parent.FEAT)['features'])
    fk=native.CutterFK(**{k:np.array(v) if isinstance(v,list) else v for k,v in cfg.read(cfg.ROOT/cfg.parent.FK)['calibration'].items()})
    allrows=[];groups={};seeds=set();fps=set();problems=[];disk=0
    plans=p['d2']['plan'];cfg.validate_table(plans,cfg.read(cfg.v2.PROTO)['d2']['plan'])
    eligible=set();outcomes=Counter();allwork={}
    expected_keys={(k,e['index']) for k in splits for e in plans[k]}
    assert set(by_key)<=expected_keys
    for k in splits:
        rows=[];byband={};work_byband={}
        for e in plans[k]:
            j=e['index'];mfile=cfg.OUT/k/f'ep{j:05d}.json';prog=by_key.get((k,j))
            if not prog or not mfile.exists():
                problems.append(dict(split=k,index=j,error=prog or 'not dispatched'));continue
            try:
                assert cfg.sha(mfile)==prog['manifest_sha256']
                assert e['seed'] not in seeds;seeds.add(e['seed'])
                band=str(e['guide_band_m'])
                r=inspect_ep(e,cfg.read(mfile),(base if preflight else base/k)/mfile.stem,features,fk,fps,
                             byband.setdefault(band,{}),work_byband.setdefault(band,{}))
                assert (prog['outcome'],prog['frames'])==(r['outcome'],r['frames'])
                rows.append(r);allrows.append(r);disk+=r['npz_bytes']
            except Exception as exc:
                problems.append(dict(split=k,index=j,error=repr(exc)))
        cells=Counter((r['guide'],r['scenario']) for r in rows)
        for band in cfg.BANDS:
            rs=[r for r in rows if r['guide']==band]
            relax=[r for r in rs if r['scenario']=='relax_large']
            usable=[r['seed'] for r in rs if r['usable']]
            eligible.update(usable);outcomes.update(r['outcome'] for r in rs)
            work=work_byband.get(str(band),{});combine(allwork,work)
            groups[k+'/'+str(band)]=dict(n=len(rs),completed=sum(r['outcome'] in ('complete','finished_off_target') for r in rs),
                on_target=sum(r['outcome']=='complete' for r in rs),outcomes=Counter(r['outcome'] for r in rs),scenarios=Counter(r['scenario'] for r in rs),
                frames=sum(r['frames'] for r in rs),review_hist=histogram(rs),crops=reduced(byband.get(str(band),{})),
                planned=sum(e['guide_band_m']==band for e in plans[k]),usable=len(usable),usable_seeds=usable,
                work_envelope_crops=reduced(work),
                relax_initial_gap_mm={pair:pct([r['relax'][0]['gaps_mm'][pair] for r in relax if r['relax']
                    and np.allclose(r['relax'][0]['per_arm_offset_mm'],-1.5,atol=1e-8,rtol=0)]) for pair in ('1,22','1,14','9,22')},
                relax_final_residual_mm={pair:pct([r['relax'][-1]['gaps_mm'][pair] for r in relax if r['relax']
                    and np.allclose(r['relax'][-1]['per_arm_offset_mm'],0.,atol=1e-8,rtol=0)]) for pair in ('1,22','1,14','9,22')},
                unauthorized_truth_reads=sum(r['unauthorized_truth_reads'] for r in rs))
        if not preflight and any(cells[b,c]!=len(plans[k])//20 for b,c in product(cfg.BANDS,cfg.CASES)): problems.append(dict(split=k,error='incomplete factorial'))
        raw_split=base if preflight else base/k
        names={f"ep{e['index']:05d}" for e in plans[k]}
        if names!={d.name for d in raw_split.iterdir()} or {s+'.json' for s in names}!={d.name for d in (cfg.OUT/k).iterdir()}:
            problems.append(dict(split=k,error='episode directory/manifest set mismatch'))
    if not preflight and {d.name for d in base.iterdir()}!=set(splits):
        problems.append(dict(error='unexpected external split directory'))
    hist=histogram(allrows);corners=[r['corner'] for r in allrows if r['corner']]
    slots_clean=not any(port_open(n) for port in cfg.PORTS for n in (port,port+20))
    parallel=max([sum(r['start_epoch_s']<=q['start_epoch_s']<r['end_epoch_s'] for r in allrows) for q in allrows],default=0)
    n_expected=sum(len(plans[k]) for k in splits)
    infra=not problems and len(allrows)==n_expected and parallel==4 and progress['halt'] is None and slots_clean and all(
        r['ports_free'] and r['simulator_exited'] and r['outcome'] in ('complete','finished_off_target','physical_veto') for r in allrows)
    if preflight:
        gates=dict(infrastructure=infra,zero_marker=len(allrows)==10 and all(r['clean'] for r in allrows),
            actual_8_9_10=all(hist[str(t)]['episodes']>=2 for t in (8,9,10)),
            relax=len([r for r in allrows if r['scenario']=='relax_large'])==2 and all(r['relax_pass'] for r in allrows),
            corner_sensor=set(c['id'] for c in corners)==set(range(8)) and all(c['on_hd'] for c in corners),
            all_interlocks=len(allrows)==10 and all(r['safety'] and r['labels_verified'] and r['paired'] and r['scenario_exercised'] and r['outcome'] in ('complete','finished_off_target') for r in allrows))
    else:
        gates=dict(infrastructure=infra,hash_and_labels=not problems and all(r['labels_verified'] for r in allrows),
            no_pollution=all(not any(r['palette'].values()) and (r['clean'] or not r['frames']) for r in allrows),
            purpose=all(not r['unauthorized_truth_reads'] for r in allrows),
            complete_records=all(r['usable'] for r in allrows if r['outcome'] in ('complete','finished_off_target')))
    audit=dict(passed=bool(all(gates.values())),gates=gates,protocol_sha256=cfg.sha(cfg.PROTO),issues=problems,groups=groups,
        expected=n_expected,episodes=allrows,review_hist=hist,corners=corners,process_overlap_max=parallel,ports_free=slots_clean,
        batch_wall_s=progress['wall_s'],total_frames=sum(r['frames'] for r in allrows),npz_bytes=disk,
        disk_bytes=sum(f.stat().st_size for f in base.rglob('*') if f.is_file()),storage_free_bytes=shutil.disk_usage(base).free,
        palette_totals={cam+'_'+key:sum(r['palette'].get(cam+'_'+key,0) for r in allrows) for cam in ('main','hd') for key in ('ink_px','marker_colour_px')},
        unauthorized_truth_reads=sum(r['unauthorized_truth_reads'] for r in allrows))
    audit.update(unique_trajectory_seeds=len(seeds),unique_frame_seeds=len(fps),observed_outcomes=outcomes,
        usable_trajectories=len(eligible),work_envelope_crops=reduced(allwork),
        zero_palette_frames=sum(r['zero_palette_frames'] for r in allrows),
        three_green_hidden_frames=sum(r['three_green_hidden_frames'] for r in allrows),
        calibration_by_band=None if preflight else {str(b):dict(usable=groups['D2_cal/'+str(b)]['usable'],
             planned=20,at_least_19=groups['D2_cal/'+str(b)]['usable']>=19) for b in cfg.BANDS})
    path=cfg.OUT/('preflight_audit.json' if preflight else 'audit_d2_v3.json');cfg.put(path,audit)
    if preflight: cfg.put(cfg.OUT/'preflight_receipt.json',dict(sha256=cfg.sha(path),passed=audit['passed']))
    print('audit',gates,'histogram',hist,flush=True)
    return audit


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true')
    raise SystemExit(0 if audit_batch(parser.parse_args().preflight)['passed'] else 1)
