"""Frozen calibration and one write-once validation pass; independent scorer runs after inference."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

import s2u3a_io_v1 as io
from s2u3a_detector_world_b import DetectorWorldB,Reader,Jaws
from s2u3a_outboard_net_v2 import OutboardTrackerV2
from s2u3a_inference_v1 import detect,observe,estimate_rgbd,estimate_fk
from s2u3a_sensors_v1 import read_stream
from s2u3a_supervision_v1 import geometry,jaw_labels
from s2a2_outer import sanitize
from s2a2_screen import fixture
from s2a4_study import spans
from render_twin_unprinted import make_stream_rgbd


SELF=Path(__file__)
DOMAINS=[v+'_'+s for v in io.VIEWS for s in io.STREAMS]
SIG=io.OUT/'sigma_uv_world_b.json'


def source_pins():
    return {io.key(p):io.sha(p) for p in [SELF,*[io.HERE/n for n in ('s2u3a_outboard_net_v2.py',
        's2u3a_outboard_reader_v2.py','s2u3a_detector_world_b.py','s2u3a_inference_v1.py','s2u3a_supervision_v1.py','s2u3a_sensors_v1.py')]]}


def load():
    reg=io.read(io.OUT/'frozen_weights.json');train=io.read(io.checked(io.OUT/'training_registration.json',reg['registration_sha256']))
    for n,h in train['sources'].items(): io.checked(io.ROOT/n,h)
    assert reg['protocol_sha256']==io.sha(io.PROTO) and len(reg['weights'])==4
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');nets={}
    for k,r in reg['weights'].items():
        kind,v=k.split('_');model=(DetectorWorldB if kind=='detector' else OutboardTrackerV2)(v)
        state=torch.load(io.checked(Path(r['path']),r['sha256']),map_location='cpu',weights_only=True)
        assert state['view']==v and state['kind']==kind and state['training_registration_sha256']==reg['registration_sha256']
        model.load_state_dict(state['model'],strict=True)
        nets[k]=model.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    return nets


def quant(xs):
    x=list(xs)
    return dict(n=len(x),**{k:float(np.percentile(x,q)) if x else None for k,q in (('min',0),('p50',50),('p95',95),('p99',99),('max',100))})


def phase(mode):
    g=io.start(mode);nets=load();geo=geometry()
    return g,nets,geo,{v:Reader(geo[0],geo[1],size) for v,size in zip(io.VIEWS,(384,512))}


def sensors(a,v,e,f):
    return (read_stream(a,v,'stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed']),read_stream(a,v,'stream_rgb_fk'))


def calibrate():
    g,nets,geo,readers=phase('cal');acc=defaultdict(list);counts=Counter();fr=0
    pin=dict(protocol=io.sha(io.PROTO),weights=io.sha(io.OUT/'frozen_weights.json'),sources=source_pins())
    io.put(io.OUT/'calibration_started.json',pin)
    for m,_ in io.episodes(g,'D2_cal'):
        e=m['episode']
        for f in m['frames']:
            with io.packet(g,m,f) as a:
                for v in io.VIEWS:
                    dp,fp=sensors(a,v,e,f)
                    obs=[detect(nets['detector_'+v],dp[0],dp[2],dp[1]),detect(nets['detector_'+v],fp[0],fp[1])]
                    target=jaw_labels(a,m,f,v,geo,readers[v].mesh)
                    if target['explicit'] or target['status']!='coarse_clear': continue
                    for s,(_,uv,seen) in zip(io.STREAMS,obs):
                        k=v+'_'+s;ok=seen&target['ok'];acc[k].append((uv[ok]-target['xy'][ok]).astype(float))
                        counts[k]+=1
            fr+=1
    assert fr==1405;domains={}
    for k in DOMAINS:
        err=np.concatenate(acc[k]) if acc[k] else np.empty((0,2))
        sig=float(np.sqrt(err.var(0).mean())) if len(err)>1 else None
        domains[k]=dict(sigma_coord_px=sig if sig and np.isfinite(sig) else None,clear_frames=counts[k],matched=len(err),
                        mean_signed_uv_px=err.mean(0).tolist() if len(err) else None,radial_px=quant(np.linalg.norm(err,axis=1)))
    diag=io.S1/'s1c_detector_v3_1/diag_bias_and_gates_v3_2.json'
    limits=io.read(io.checked(diag,'8fd7a04a79d9747c7a9811a7b7aaf619fcd189a13cd9690766fe64141d3c8f63'))['geometry']
    checks={}
    for v in io.VIEWS:
        cap=limits[v]['32']['angular_priors_only']['max_sigma_px']['p90']['1.5'];value=domains[v+'_stream_rgb_fk']['sigma_coord_px']
        checks[v]=dict(frozen_max_sigma_px=cap,observed=value,within_limit=value is not None and 0<value<=cap)
    io.put(SIG,dict(**pin,frames=fr,episodes=80,domains=domains,updates=0,thresholds_changed=False,stage1_sigma_check=checks))
    print('frozen sigma',io.sha(SIG),domains,flush=True)


def work_stats(rows):
    ok=[r for r in rows if r['reading']['usable']]
    return dict(n=len(rows),usable=len(ok),available=len(ok)/len(rows) if rows else None,
        actions=dict(Counter(r['reading']['action'] for r in rows)),would_pull=sum(r['reading']['action']=='would_pull' for r in rows),
        gap_mae_mm=float(np.mean([abs(r['gap_error_mm']) for r in ok])) if ok else None)


def out_summary(rows,controls):
    refs=[r for r in rows if r['role']=='loaded_ref'];assert len(refs)==60
    cur=[r for r in rows if r['role'] not in ('loaded_ref','review_closed_ref')]
    nominal=work_stats([r for r in cur if r['scenario']=='nominal']);stats=work_stats(cur)
    holds=defaultdict(list)
    for r in rows:
        if r['role']=='relax_hold': holds[r['seed']].append(r['reading'])
    assert len(holds)==12 and all(len(x)==4 for x in holds.values())
    first=sum(x[0]['action']=='would_pull' for x in holds.values());last=sum(x[-1]['action']=='in_band' for x in holds.values())
    mono=sum(all(v['usable'] for v in seq) and all(a['e_out_mm']>b['e_out_mm'] for a,b in zip(seq,seq[1:])) for seq in holds.values())
    established=sum(r['reading']['usable'] for r in refs)
    by={}
    for band in (.0001,.0005,.0015,None):
        rr=[r for r in refs if r['band']==band];bs=[r for r in cur if r['band']==band]
        by[str(band)]=dict(loaded_reference=[sum(r['reading']['usable'] for r in rr),len(rr)],all=work_stats(bs),
            scenarios={case:work_stats([r for r in bs if r['scenario']==case]) for case in sorted({r['scenario'] for r in cur})})
    return dict(loaded_reference=[established,60],all=stats,nominal=nominal,by_guide=by,
        by_scenario={case:work_stats([r for r in cur if r['scenario']==case]) for case in sorted({r['scenario'] for r in cur})},
        relax=dict(first=first,final=last,strict_decline=mono,n=12),
        gates=dict(reference=established>=57,first_relax=first>=11,strict_monotone=mono==12,final_in_band=last>=11,
                   nominal_no_false_pull=nominal['would_pull']==0,nominal_availability=nominal['available']>=.90,
                   gap_accuracy=stats['gap_mae_mm'] is not None and stats['gap_mae_mm']<=.10,negative_rejection=controls['passed']))


def det_stats(rows,stream):
    clear=[r for r in rows if r['status']=='coarse_clear' and not r['explicit']]
    acc=[r for r in clear if r['accepted']]
    err=quant(r['tcp_error_mm'] for r in acc);dz=quant(r['dz_mm'] for r in acc)
    coverage=len(acc)/len(clear) if clear else None
    tail=sum(r['tcp_error_mm']>2 for r in acc)/len(acc) if acc else None
    occ={}
    for case in ('occlusion_fixed','occlusion_moving'):
        b=[r for r in rows if r['scenario']==case and r['explicit']]
        occ[case]=dict(frames=len(b),seeds=sorted({r['seed'] for r in b}),false_accepts=sum(r['accepted'] for r in b))
    rgbd=stream=='stream_rgbd'
    gates=dict(occlusion=all(len(b['seeds'])>=10 and b['false_accepts']==0 for b in occ.values()),
               coverage=coverage is not None and coverage>=.85,median=err['p50'] is not None and err['p50']<(.50 if rgbd else 1.20),
               outliers=tail is not None and tail<.05)
    if rgbd: gates['signed_z']=dz['p50'] is not None and abs(dz['p50'])<.20
    return dict(n=len(rows),clear=len(clear),accepted_clear=len(acc),clear_coverage=coverage,clear_tcp_mm=err,
                clear_signed_z_mm=dz,clear_accepted_outlier_rate=tail,occlusion=occ,
                raw_tcp_status=Counter(r['status'] for r in rows),all_nonsphere_frames=sum(not r['explicit'] for r in rows),
                all_nonsphere_accepted=sum(not r['explicit'] and r['accepted'] for r in rows),
                solver_reasons=Counter(r['reason'] for r in rows),gates=gates)


def historical(nets):
    parent=io.D.parent/'s2a_offline_v1/relax_and_views.json';old=io.read(parent)['cases'];res={}
    for case in ('nominal','relax_large'):
        folder=io.ROOT/'validation/task/m6_hinge_support_v3'/case
        paths=io.read(io.D.parent/'s2a4_offline_v1/evaluation_registration.json')['inputs']
        run=io.read(io.checked(folder/'run.json',paths[io.key(folder/'run.json')]))
        edges={}
        for n,s in run['review_sidecars'].items():
            with np.load(io.checked(folder/s['file'],s['sha256']),allow_pickle=False) as a:
                assert str(a['frame_sha256'])==run['captures'][n]['sha256']
                edges[int(a['closures'])]=a['edges'].reshape(-1,3)
        rec=[];ref=None
        for f in old[case]['records']:
            im,z,intr,_=fixture(folder,run,f,edges[f['closures']]);assert int(intr[0])==1280
            ref,r=observe(nets['outboard_hd'],im,z,intr,ref);rec.append(dict(tick=f['tick'],reading=r))
        res[case]=dict(reference=rec[0]['reading']['usable'],frames=rec,view='native HD only')
        if case=='relax_large':
            seq=[next(r['reading'] for r in rec if r['tick']==j) for j in (11,12,13,14)]
            res[case].update(detected=sum(r['action']=='would_pull' for r in seq[:3]),curve=[r['e_out_mm'] for r in seq],
                monotone=all(r['usable'] for r in seq) and all(a['e_out_mm']>b['e_out_mm'] for a,b in zip(seq,seq[1:])))
    return res


def negatives(g,nets,refs):
    # The historical list authorizes only these specific no-sheet shutters as external
    # negative controls; never mix them into D2 performance cohorts or gradient fitting.
    old=io.read(io.D.parent/'s2a4_offline_v1/registration.json')
    tests=io.read(io.D.parent/'s2a4_offline_v1/evaluation_registration.json')['no_sheet']
    auth=io.read(io.OUT/'external_negative_authorization.json')
    assert auth['purpose']=='postfreeze_external_controls_only' and auth['no_sheet']==tests and len(tests)==31
    out={v:[] for v in io.VIEWS}
    for n,row in enumerate(tests):
        i=row['ep'];meta=io.S1/'development_v2_continued/D_train'/f'ep{i:05d}.json';g.allowed.add(meta)
        m=io.read(io.checked(meta,old['manifests'][str(i)]));f=next(f for f in m['frames'] if f['name']==row['frame'])
        assert not f['has_sheet'];folder=io.CAD.parent/'D_train'/f'ep{i:05d}'/'markerless_v2_continued'
        assert Path(m['out'])==folder and Path(f['name']).name==f['name'];p=folder/f['name'];g.allowed.add(p)
        with np.load(io.checked(p,f['sha256']),allow_pickle=False) as a:
            for v,pfx in zip(io.VIEWS,('','hd_')):
                im,raw,_=sanitize(a[pfx+'rgb'],a[pfx+'depth']);intr=a[pfx+'intrinsics']
                im,z,_=make_stream_rgbd(im,raw,intr,f['sigma_m'],f['rgbd_seed'])
                cases=[('real_no_sheet',im,z)]
                if n==0:
                    rng=np.random.default_rng(35001)
                    cases.extend([('black',np.zeros_like(im),np.zeros_like(z)),('random_noise',rng.integers(0,256,im.shape,'u1'),rng.uniform(.02,.19,z.shape).astype('f4'))])
                for label,image,depth in cases:
                    _,s=observe(nets['outboard_'+v],image,depth,intr)
                    paired=observe(nets['outboard_'+v],image,depth,intr,refs[v][0])[1] if v in refs else None
                    out[v].append(dict(kind=label,ep=i,sha256=f['sha256'],self=s,paired=paired))
    return {v:dict(records=r,valid_ref_seed=refs[v][1] if v in refs else None,
             passed=len(r)==33 and all(not x['self']['usable'] and x['paired'] is not None and not x['paired']['usable'] for x in r))
            for v,r in out.items()}


def timed_call(tracker,detector,reader,dp,ref):
    te=[];de=[]
    torch.cuda.synchronize();t0=perf_counter_ns()
    _,r=observe(tracker,*dp,ref,te)
    torch.cuda.synchronize();t1=perf_counter_ns()
    s=estimate_rgbd(detector,reader,dp,de)
    torch.cuda.synchronize();t2=perf_counter_ns()
    gpu=[e[0].elapsed_time(e[1]) for e in (te[0],de[0])]
    return r,s,dict(wall_ms=[(t1-t0)/1e6,(t2-t1)/1e6,(t2-t0)/1e6],cuda_forward_ms=[*gpu,sum(gpu)])


def timing(view,events,retained,nets,reader):
    distinct={r['frame'] for r in events if all(r['valid'])}
    for i in range(220):
        if sum(all(r['valid']) for r in events)>=220 or not retained: break
        frame,dp,ref=retained[i%len(retained)]
        ro,de,t=timed_call(nets['outboard_'+view],nets['detector_'+view],reader,dp,ref)
        events.append(dict(**t,frame=frame,valid=[ro['usable'],de['accepted']],repeat=True))
    out={}
    for i,key in enumerate(('outboard','detector_rgbd','serial_rgbd')):
        valid=[r for r in events if (r['valid'][i] if i<2 else all(r['valid']))]
        rows=valid[20:];q=quant(r['wall_ms'][i] for r in rows)
        out[key]=dict(valid_calls=len(valid),warmup=min(20,len(valid)),measured=len(rows),unique_measured=len({r['frame'] for r in rows}),
                      unique_measured_seeds=len({r['frame'].split('/')[0] for r in rows}),
                      wall_ms=q,cuda_forward_ms=quant(r['cuda_forward_ms'][i] for r in rows),enough=len(rows)>=200)
    j=out['serial_rgbd'];out['distinct_joint_successes']=len(distinct)
    out['remaining_ms']=200-j['wall_ms']['p95'] if j['enough'] else None
    out['serial_budget_pass']=bool(j['enough'] and j['unique_measured']>=200 and out['remaining_ms']>=0)
    return dict(summary=out,calls=events)


def validate():
    g,nets,geo,readers=phase('val')
    freeze=io.read(SIG);assert freeze['sources']==source_pins() and freeze['weights']==io.sha(io.OUT/'frozen_weights.json')
    stamp=dict(protocol=io.sha(io.PROTO),weights=freeze['weights'],sigma=io.sha(SIG),sources=source_pins())
    io.put(io.OUT/'val_started.json',stamp)
    ob=defaultdict(list);det=defaultdict(list);ev=defaultdict(list);saved=defaultdict(list);negrefs={};n=0
    for m,_ in io.episodes(g,'D2_val'):
        e=m['episode'];ref={};ref_nodes={}
        for f in m['frames']:
            role=f['role'];at=f['at_entrance'] and f['closed'];start=role in ('loaded_ref','review_closed_ref')
            family='review' if role in ('review_closed','review_closed_ref') else 'work'
            with io.packet(g,m,f) as a:
                for v in io.VIEWS:
                    dp,fp=sensors(a,v,e,f);tracker=nets['outboard_'+v];model=nets['detector_'+v]
                    rv=ref.get((v,family));name=f"{e['seed']}/{f['name']}";r=None
                    if at and not start:
                        assert rv is not None
                        r,st,t=timed_call(tracker,model,readers[v],dp,rv)
                        ev[v].append(dict(**t,valid=[r['usable'],st['accepted']],frame=name,repeat=False))
                        if r['usable'] and st['accepted'] and len(saved[v])<12: saved[v].append((name,dp,rv))
                    else:
                        if start:
                            assert at and rv is None
                            ref[v,family],r=observe(tracker,*dp)
                            if role=='loaded_ref' and r['usable']: negrefs.setdefault(v,(ref[v,family],e['seed']))
                        st=estimate_rgbd(model,readers[v],dp)
                    mono=estimate_fk(model,readers[v],fp,freeze['domains'][v+'_stream_rgb_fk']['sigma_coord_px'])
                    # No truth field is accessed by the two inference paths; join only after prediction.
                    d=jaw_labels(a,m,f,v,geo,readers[v].mesh);meta=dict(seed=e['seed'],role=role,name=f['name'],
                        scenario=e['scenario'],band=e['guide_band_m'])
                    for stream,res in zip(io.STREAMS,(st,mono)):
                        delta=(np.array(res['tcp_m'])-d['tcp'])*1000 if res['accepted'] else None
                        det[v+'_'+stream].append(dict(**meta,**res,explicit=d['explicit'],jaw_sphere_pixels=d['jaw_sphere_pixels'],
                            tip_hits=d['tip_hits'],status=d['status'],tcp_error_mm=float(np.linalg.norm(delta)) if delta is not None else None,
                            dz_mm=float(delta[2]) if delta is not None else None))
                    if r is not None:
                        nodes=a['label_nodes']
                        if start: ref_nodes[v,family]=nodes.copy()
                        score=spans(ref_nodes[v,family],nodes,r)['selected']
                        ob[v].append(dict(**meta,reading=r,gap_error_mm=score['error_mm'] if score else None))
            n+=1
        if (e['index']+1)%10==0: print('sealed evaluation pass episodes',e['index']+1,flush=True)
    assert n==1057 and all(len(det[k])==n for k in DOMAINS)
    ds={k:det_stats(rows,'stream_rgbd' if k.endswith('rgbd') else 'stream_rgb_fk') for k,rows in det.items()}
    io.put(io.OUT/'eval_detector_world_b.json',dict(binding=stamp,summary=ds,records=det))
    neg=negatives(g,nets,negrefs);archive=historical(nets);out={v:out_summary(ob[v],neg[v]) for v in io.VIEWS}
    io.put(io.OUT/'eval_outboard_v2.json',dict(binding=stamp,summary=out,controls=neg,historical=archive,records=ob))
    lat={v:timing(v,ev[v],saved[v],nets,readers[v]) for v in io.VIEWS}
    io.put(io.OUT/'latency_u3a.json',dict(gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
        binding=stamp,scope='Sensor-ready RGB-D serial path. Wall includes host transfers, decoding heads, CAD, TRF, gate, synchronizations. CUDA events measure neural forwards only. Excludes offline noise and file IO.',views=lat))
    verdict={**{'outboard_'+v:x['gates'] for v,x in out.items()},**{k:x['gates'] for k,x in ds.items()},
             **{'latency_'+v:dict(measurement_and_budget=x['summary']['serial_budget_pass']) for v,x in lat.items()}}
    io.put(io.OUT/'decision.json',dict(binding=stamp,once=True,episodes=60,paired_frames=n,passed=all(all(x.values()) for x in verdict.values()),
            gates={k:{a:'PASS' if b else 'FAIL' for a,b in x.items()} for k,x in verdict.items()},
            historical_informational=True,online_authorized=False,u3b_started=False))
    print('decision',verdict,flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        {'cal':calibrate,'val':validate}[sys.argv[1]]()
