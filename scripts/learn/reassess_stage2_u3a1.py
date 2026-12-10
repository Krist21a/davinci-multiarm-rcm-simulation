"""Once-only revised development evaluation on the previously used validation split."""
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

import s2u3a1_protocol as cfg
import s2u3a1_pose_final as pose
import eval_stage2_u3a_v1 as old
from s2u3a1_waist import chosen,reader
from s2u3a_outboard_net_v2 import OutboardTrackerV2
from s2u3a_detector_world_b import bind


def paired(observe,tracker,model,rd,dp,reference):
    te=[];de=[]
    torch.cuda.synchronize();t0=perf_counter_ns()
    _,r=observe(tracker,*dp,reference,te)
    torch.cuda.synchronize();t1=perf_counter_ns()
    ft=pose.features(model,dp,'stream_rgbd',de)
    s=pose.solve(rd,ft,dp,'stream_rgbd',None,True)
    torch.cuda.synchronize();t2=perf_counter_ns()
    dev=[a.elapsed_time(b) for a,b in (te[0],de[0])]
    return r,s,dict(wall_ms=[(t1-t0)/1e6,(t2-t1)/1e6,(t2-t0)/1e6],cuda_forward_ms=[*dev,sum(dev)])


def main():
    g=pose.enable(cfg.start('val'));eq=pose.check_equivalence();geo,nets,_,quick,sig=pose.models()
    weights=cfg.read(cfg.OUT/'waist_weights.json');assert weights['protocol']==cfg.sha(cfg.PROTO)
    rr=chosen();observe=reader(rr);newsrc={cfg.key(p):cfg.sha(p) for p in (Path(__file__),cfg.HERE/'s2u3a1_waist.py')}
    assert cfg.read(cfg.OUT/'waist_train_binding.json')['source']==newsrc[cfg.key(cfg.HERE/'s2u3a1_waist.py')]
    for v,x in weights['weights'].items():
        state=torch.load(cfg.checked(Path(x['path']),x['sha256']),weights_only=True,map_location='cpu')
        assert state['view']==v and tuple(state['rows'])==rr and state['train_binding']==cfg.sha(cfg.OUT/'waist_train_binding.json')
        net=OutboardTrackerV2(v);net.load_state_dict(state['model'],strict=True)
        nets['outboard_'+v]=net.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    stamp=dict(disclosure='Revised evaluation on previously used D2_val, not independent confirmation.',sources=newsrc,protocol=cfg.sha(cfg.PROTO),
        weights=cfg.sha(cfg.OUT/'waist_weights.json'),equivalence=eq,sigma=cfg.sha(cfg.old.OUT/'sigma_uv_world_b.json'))
    cfg.put(cfg.OUT/'val_started.json',stamp)
    out=defaultdict(list);det=defaultdict(list);ev=defaultdict(list);saved=defaultdict(list);negrefs={};n=0
    for m,_ in cfg.old.episodes(g,'D2_val'):
        e=m['episode'];ref={};ref_nodes={}
        for f in m['frames']:
            role=f['role'];at=f['at_entrance'] and f['closed'];start=role in ('loaded_ref','review_closed_ref')
            family='review' if role in ('review_closed_ref','review_closed') else 'work'
            with cfg.old.packet(g,m,f) as a:
                for v in cfg.VIEWS:
                    dp,fp=pose.packets(a,v,e,f);rv=ref.get((v,family));r=None
                    tracker=nets['outboard_'+v];model=nets[v];name=f"{e['seed']}/{f['name']}"
                    if at and not start:
                        assert rv is not None
                        r,st,t=paired(observe,tracker,model,quick[v],dp,rv)
                        ev[v].append(dict(**t,valid=[r['usable'],st['accepted']],frame=name,repeat=False))
                        if r['usable'] and st['accepted'] and len(saved[v])<12:saved[v].append((name,dp,rv))
                    else:
                        if start:
                            assert at and rv is None
                            ref[v,family],r=observe(tracker,*dp)
                            if role=='loaded_ref' and r['usable']:negrefs.setdefault(v,(ref[v,family],e['seed']))
                        st=pose.solve(quick[v],pose.features(model,dp,'stream_rgbd'),dp,'stream_rgbd',None,True)
                    k=v+'_stream_rgb_fk'
                    mono=pose.solve(quick[v],pose.features(model,fp,'stream_rgb_fk'),fp,'stream_rgb_fk',sig[k]['sigma_coord_px'],True)
                    d=pose.jaw_labels(a,m,f,v,geo,quick[v].mesh);meta=dict(seed=e['seed'],role=role,name=f['name'],scenario=e['scenario'],band=e['guide_band_m'])
                    for s,res in zip(cfg.STREAMS,(st,mono)):
                        err,dz=pose.err(res,d['tcp'])
                        det[v+'_'+s].append(dict(**meta,**res,explicit=d['explicit'],tip_hits=d['tip_hits'],status=d['status'],
                            jaw_sphere_pixels=d['jaw_sphere_pixels'],tcp_error_mm=err,dz_mm=dz))
                    if r is not None:
                        nodes=a['label_nodes']
                        if start:ref_nodes[v,family]=nodes.copy()
                        gap=None
                        if r['pair'] is not None:
                            sel=r['rows'];l,h=r['pair'];assert set(sel)<=set(rr)
                            a0,a1=[1000*np.linalg.norm(x[sel,l]-x[sel,h],axis=1) for x in (ref_nodes[v,family],nodes)]
                            gap=float(r['e_out_mm']-np.median(a0-a1))
                        out[v].append(dict(**meta,reading=r,gap_error_mm=gap))
            n+=1
        if (e['index']+1)%10==0:print('reassessment',e['index']+1,flush=True)
    assert n==1057 and all(len(rs)==1057 for rs in det.values())
    # Timing-only repeats, if needed, use the identical fast implementation.
    tfn=bind(old.timing,timed_call=lambda *args:paired(observe,*args))
    lat={}
    for v in cfg.VIEWS:
        lat[v]=tfn(v,ev[v],saved[v],{**nets,'detector_'+v:nets[v]},quick[v])
        su=lat[v]['summary'];su['target_120ms']=su['serial_budget_pass'] and su['remaining_ms']>=80
    cfg.put(cfg.OUT/'latency_u3a1.json',dict(binding=stamp,environment=torch.cuda.get_device_name(),views=lat))
    ds={};separate={}
    for k,rs in det.items():
        ds[k]=old.det_stats(rs,'stream_rgbd' if k.endswith('rgbd') else 'stream_rgb_fk')
        cohorts=defaultdict(list)
        for r in rs:
            if not r['explicit']:continue
            cohort=('true_tcp_blocked' if r['tip_hits'][0] and r['status']=='depth_blocked' else
                    'nontip_overlap_clear_tcp' if r['status']=='coarse_clear' and not any(r['tip_hits']) else 'other_explicit')
            cohorts[cohort].append(r)
        separate[k]={c:dict(n=len(x),seeds=len({f['seed'] for f in x}),accepted=sum(f['accepted'] for f in x),
            accepted_tcp_error_mm=old.quant(f['tcp_error_mm'] for f in x if f['accepted'])) for c,x in cohorts.items()}
    cfg.put(cfg.OUT/'eval_detector_fast.json',dict(binding=stamp,original_broad_gate=ds,explicit_cohorts=separate,records=det))
    controls=bind(old.negatives,observe=observe)(g,nets,negrefs)
    hist=bind(old.historical,observe=observe)(nets)
    summ={v:old.out_summary(out[v],controls[v]) for v in cfg.VIEWS}
    for s in summ.values():
        s['gates']['monotone_at_least_11']=s['relax']['strict_decline']>=11
    cfg.put(cfg.OUT/'eval_outboard_v2_1.json',dict(binding=stamp,summary=summ,controls=controls,historical=hist,records=out))


if __name__=='__main__':
    with torch.inference_mode():main()
