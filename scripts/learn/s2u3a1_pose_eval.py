"""Paired same-observation calibration equivalence and independent probe scoring."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

import s2u3a1_protocol as cfg
import s2u3a1_fast_pose_reader as fast
import s2u3a_inference_v1 as inf
from eval_stage2_u3a_v1 import quant
from s2u3a_sensors_v1 import read_stream
from s2u3a_supervision_v1 import geometry,jaw_labels
from s2u3a_detector_world_b import DetectorWorldB,Reader,native_crop,observations

EQ=cfg.OUT/'solver_equivalence_d2cal.json'


def models():
    seal=cfg.read(cfg.PARENT);sig=cfg.old.OUT/'sigma_uv_world_b.json'
    sigmas=cfg.read(cfg.checked(sig,seal['sha256'][cfg.key(sig)]))['domains']
    geo=geometry();nets={};slow={};quick={}
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    for v,size in zip(cfg.VIEWS,(384,512)):
        path=Path(seal['weights']['detector_'+v]['path']);w=torch.load(cfg.checked(path,cfg.PINS[path]),map_location='cpu',weights_only=True)
        net=DetectorWorldB(v);net.load_state_dict(w['model'],strict=True)
        nets[v]=net.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
        slow[v]=Reader(geo[0],geo[1],size);quick[v]=fast.Reader(geo[0],geo[1],size)
    return geo,nets,slow,quick,sigmas


def features(net,pkt,stream,events=None):
    if stream=='stream_rgbd':rgb,z,intr=pkt
    elif stream=='stream_rgb_fk':rgb,intr,_=pkt;z=None
    else: raise ValueError(stream)
    sl,k=native_crop(intr);out=inf.timed_forward(net,(inf.chw(rgb[sl],None if z is None else z[sl]),),events)
    return observations(out),k,intr[3],out[-1][0].tolist(),net.size


def solve(reader,ft,pkt,stream,sigma,quick):
    obs,k,far,origin,tile=ft
    if stream=='stream_rgbd': kw=dict(rgbd=pkt)
    elif stream=='stream_rgb_fk':kw=dict(prior=pkt[2],sigma=sigma)
    else:raise ValueError(stream)
    if quick:return reader.estimate_roi(obs,k,far,origin,tile,**kw)
    return reader.estimate(obs,k,far,**kw)


def packets(a,v,e,f):
    return (read_stream(a,v,'stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed']),read_stream(a,v,'stream_rgb_fk'))


def err(r,tcp):
    if not r['accepted']:return None,None
    d=(r['tcp_m']-tcp)*1000
    return float(np.linalg.norm(d)),float(d[2])


def calibration():
    g=cfg.start('cal');geo,nets,slow,quick,sig=models();out=defaultdict(list);fr=0
    src={cfg.key(p):cfg.sha(p) for p in (Path(__file__),cfg.HERE/'s2u3a1_fast_pose_reader.py')}
    cfg.put(cfg.OUT/'equivalence_started.json',dict(sources=src,protocol=cfg.sha(cfg.PROTO),paired_detector_forwards=True))
    for m,_ in cfg.old.episodes(g,'D2_cal'):
        e=m['episode']
        for f in m['frames']:
            with cfg.old.packet(g,m,f) as a:
                for v,pfx in zip(cfg.VIEWS,('','hd_')):
                    for s,pkt in zip(cfg.STREAMS,packets(a,v,e,f)):
                        k=v+'_'+s;ft=features(nets[v],pkt,s);sigma=sig[k]['sigma_coord_px']
                        o=solve(slow[v],ft,pkt,s,sigma,False);n=solve(quick[v],ft,pkt,s,sigma,True)
                        tcp=(a['label_tcp_M'][:3,3]-a[pfx+'cam_t'])@a[pfx+'cam_R']
                        common=o['accepted'] and n['accepted'];delta=float(np.linalg.norm(np.subtract(o['tcp_m'],n['tcp_m']))*1000) if common else None
                        out[k].append(dict(seed=e['seed'],frame=f['name'],old=o['reason'],new=n['reason'],
                            old_accepted=o['accepted'],new_accepted=n['accepted'],displacement_mm=delta,roi_fallback=n['roi_fallback'],
                            old_error=err(o,tcp),new_error=err(n,tcp)))
            fr+=1
        if (e['index']+1)%10==0:print('D2_cal equivalence',e['index']+1,flush=True)
    summary={};assert len(out)==4 and fr==1405
    for k,rs in out.items():
        common=[r for r in rs if r['displacement_mm'] is not None];d=quant(r['displacement_mm'] for r in common)
        disagree=sum(r['old_accepted']!=r['new_accepted'] for r in rs);reason=sum(r['old']!=r['new'] for r in rs)
        def metrics(side):
            es,ds=np.asarray([r[side+'_error'] for r in common]).T
            return dict(p50=float(np.median(es)),p95=float(np.percentile(es,95)),signed_z=float(np.median(ds)),outliers=int(sum(es>2)))
        om,nm=(metrics(s) for s in ('old','new')) if common else ({},{})
        exact=bool(common) and all(abs(om[x]-nm[x])<=1e-6 for x in ('p50','p95','signed_z')) and om['outliers']==nm['outliers']
        summary[k]=dict(n=len(rs),accepted=len(common),accepted_disagreements=disagree,reason_disagreements=reason,
            agreement=1-disagree/len(rs),tcp_delta_mm=d,old_error_mm=om,new_error_mm=nm,accuracy_equivalent=exact,
            full_field_fallback=sum(r['roi_fallback'] for r in rs),passed=len(rs)==1405 and not reason and not disagree and exact and d['p95']<.02 and d['p50']<.02)
    cfg.put(EQ,dict(passed=all(r['passed'] for r in summary.values()),summary=summary,records=out,sources=src,protocol=cfg.sha(cfg.PROTO)))
    print('paired equivalence',summary,flush=True)


def check_equivalence():
    e=cfg.read(EQ)
    assert e['protocol']==cfg.sha(cfg.PROTO) and e['passed'] and len(e['summary'])==4 and all(x['passed'] for x in e['summary'].values())
    for n,h in e['sources'].items():cfg.checked(cfg.ROOT/n,h)
    return cfg.sha(EQ)


def probe_score():
    g=cfg.start('probe_score');eq=check_equivalence();geo,nets,_,quick,sig=models()
    cap=cfg.read(cfg.OUT/'probe_capture.json');records=defaultdict(list)
    for j in cfg.read(cfg.PROTO)['probe_jobs']:
        rec=next(r for r in cap['runs'] if r['index']==j['index']);p=cfg.PROBE/f"ep{j['index']:05d}";m=cfg.read(cfg.checked(p/'manifest.json',rec['sha256']))
        for f in m['frames']:
            with np.load(cfg.checked(p/f['name'],f['sha256']),allow_pickle=False) as a:
                for v in cfg.VIEWS:
                    pk=packets(a,v,j,f)
                    preds=[solve(quick[v],features(nets[v],pkt,s),pkt,s,sig[v+'_'+s]['sigma_coord_px'],True) for s,pkt in zip(cfg.STREAMS,pk)]
                    d=jaw_labels(a,m,f,v,geo,quick[v].mesh)
                    for s,r in zip(cfg.STREAMS,preds):
                        records[v+'_'+s].append(dict(seed=j['seed'],name=f['name'],role=f['role'],closed=f['closed'],offset_m=m['obstacle_positions'][f['obstacle_step']]['offset_m'],
                            tip_hits=d['tip_hits'],native_status=d['status'],jaw_sphere_pixels=d['jaw_sphere_pixels'],
                            true_blocked=bool(d['tip_hits'][0] and d['status']=='depth_blocked'),accepted=r['accepted'],reason=r['reason'],tcp_error_mm=err(r,d['tcp'])[0]))
    summary={}
    for k,rows in records.items():
        b=[r for r in rows if r['true_blocked']];seeds=sorted({r['seed'] for r in b});fa=sum(r['accepted'] for r in b)
        summary[k]=dict(n=len(rows),true_blocked=len(b),seeds=seeds,false_accepts=fa,reasons=Counter(r['reason'] for r in b),
            passed=cap['passed'] and len(rows)==36 and len(b)>=30 and len(seeds)==12 and fa==0)
    cfg.put(cfg.OUT/'eval_tcp_occlusion_probe.json',dict(equivalence_sha256=eq,capture_sha256=cfg.sha(cfg.OUT/'probe_capture.json'),
        passed=len(summary)==4 and all(r['passed'] for r in summary.values()),summary=summary,records=records))
    print('probe',summary,flush=True)


if __name__=='__main__':
    with torch.inference_mode():{'cal':calibration,'probe':probe_score}[sys.argv[1]]()
