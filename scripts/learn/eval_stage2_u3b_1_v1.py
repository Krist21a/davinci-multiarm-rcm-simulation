"""One corrected offline development pass; scoring data never enter the optical calls."""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import torch

import eval_stage2_u3b_v1 as old
import s2u3b1_protocol as c
from s2u3a_detector_world_b import bind,native_crop
from s2u3a_sensors_v1 import read_stream
from s2u3b1_scale import observation,issue
from s2u3b1_slit_reader_v5_1 import paired,strict_slit_math
from s2u3b1_stages import dist,frozen
from stage1_dval_metrics_v1 import ambiguity


def args(pkt,ref):
    rgb,z,intr=pkt;sl,k=native_crop(intr)
    return ref,rgb[sl],z[sl],k


def slit(net,pkt,ref,events=None):
    return paired(net,[args(pkt,ref)],events)[0]


def readcert(net,head,su,review,work,events):
    inputs=[args(*review)]
    if work is not None:inputs.append(args(*work))
    vals=paired(net,inputs,events)
    ref,r=vals[0];x=observation(r,vals[1][1] if work is not None else None)
    q=su['single_view_pooled' if work is None else 'pooled']['normalized']['q']
    return ref,x,issue(x,head,q)


def workstats(rs):
    clean=[r for r in rs if r['clean']];valid=[r['error'] for r in clean if r['error'] is not None]
    su={k:old.pct(a[k] for a in valid) for k in ('front_mm','direction_deg','opening_deg','aim_mm','limit_mm','limit_signed_mm')}
    su['limit_abs_longitudinal_mm']=old.pct(abs(a['limit_signed_mm']) for a in valid)
    frac=len(valid)/len(clean) if clean else 0.
    return dict(clean=len(clean),valid=len(valid),availability=frac,errors=su,chart_routes=dict(Counter(
        r['chart_route'] or 'no_chart' for r in clean)),gates=dict(availability=frac>=.85,
        direction=bool(valid) and su['direction_deg']['p95']<5,opening=bool(valid) and su['opening_deg']['p95']<5,
        front=bool(valid) and su['front_mm']['p50']<.30,limit=bool(valid) and abs(su['limit_signed_mm']['p50'])<.25 and su['limit_signed_mm']['p95']<.60))


def main():
    g=c.start('val');strict_slit_math()
    freeze=c.read(c.OUT/'quantile_freeze.json')
    c.checked(c.OUT/'conformal_cal_d2cal.json',freeze['calibration'])
    c.checked(c.OUT/'weights_freeze.json',freeze['weights_freeze']);assert freeze['protocol']==c.sha(c.PROTO)
    nets,heads,aux,det,quick,cal=bind(old.gated,c=c,frozen=frozen)(g)
    # Loading the frozen tool reader sets matmul precision globally. Restore the
    # slit arithmetic used for both OOF and calibration before measuring any frame.
    strict_slit_math()
    observe=old.waist_reader((4,5,6,7));p=Path(__file__)
    stamp=dict(protocol=c.sha(c.PROTO),source=c.sha(p),quantile_freeze=c.sha(c.OUT/'quantile_freeze.json'),
        models=freeze['weights_freeze'],calibration=freeze['calibration'],scope='Corrected single reassessment of previously evaluated D2_val; no independent confirmation')
    c.put(c.OUT/'val_started.json',stamp)
    rs={v:[] for v in c.VIEWS};wrs={v:[] for v in c.VIEWS};lat={v:defaultdict(list) for v in c.VIEWS}
    nominal={v:[] for v in c.VIEWS};total=0
    for m,_ in c.io.episodes(g,'D2_val'):
        e=m['episode'];refs={};holds={};last={};refq={};prior={}
        for j,f in enumerate(m['frames']):
            role=f['role'];review=role.startswith('review_closed');fam='review' if review else 'work'
            start=role in ('loaded_ref','review_closed_ref');name=f"{e['seed']}/{f['name']}"
            with c.io.packet(g,m,f) as a:
                truth=int(a['label_prefix_mm']);assert truth==f['prefix_mm']
                for v,pfx in zip(c.VIEWS,('','hd_')):
                    pkt=read_stream(a,v,'stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed'])
                    su=cal['summary'][v];meta=dict(seed=e['seed'],frame=f['name'],truth=truth,band=e['guide_band_m'],sigma=e['sigma_m'],role=role)
                    ref=refs.get((v,fam));tim=lat[v]
                    if f['at_entrance'] and f['closed']:
                        wr,s=old.state_call(tim,'HOLD',name,lambda ev:observe(aux[v],*pkt,holds.get((v,fam)),ev),lambda z:z[1]['usable'])
                        if start:holds[v,fam]=wr;refq[v,fam]=f['ecm_q']
                        if not start and e['scenario']=='nominal' and role!='parallax_closed' and np.allclose(refq[v,fam],f['ecm_q'],rtol=0,atol=1e-7):
                            nominal[v].append(dict(**meta,usable=s['usable'],action=s['action']))
                    if role=='loaded_ref':
                        refs[v,fam]=slit(nets[v],pkt,None)[0];last[v]=(j,(pkt,None))
                    if role in ('work_closed_entrance','work_open'):
                        hint=prior.pop(v,None) if role=='work_open' else None
                        if role=='work_closed_entrance':prior.pop(v,None)
                        def compute(ev):
                            ft=old.pose.features(det[v],pkt,'stream_rgbd',ev)
                            tool=old.pose.solve(quick[v],ft,pkt,'stream_rgbd',None,True)
                            return tool,paired(nets[v],[args(pkt,ref)],ev,work=True,prior=hint)[0][1]
                        tool,s=old.state_call(tim,'WORK',name,compute,lambda z:z[0]['accepted'] and z[1]['chart'] is not None)
                        wrs[v].append(dict(**meta,clean=f['obstacle_step'] is None,detector=tool['accepted'],reason=s['reason'],chart_route=s['chart_route'],
                                       error=old.chart_error(s['chart'],a,pfx,truth)))
                        if role=='work_closed_entrance':last[v]=(j,(pkt,ref))
                    if review:
                        assert last[v][0]==j-1;one=(pkt,ref)
                        refout,s,single=old.state_call(tim,'READ_single',name,lambda ev:readcert(nets[v],heads[v],su,one,None,ev),lambda z:z[1]['mm'] is not None)
                        _,d,dual=old.state_call(tim,'READ_dual',name,lambda ev:readcert(nets[v],heads[v],su,one,last[v][1],ev),
                            lambda z:z[1]['mm'] is not None and z[1]['phi'][-2]==1)
                        if start:refs[v,fam]=refout
                        prior[v]=0. if d['status']=='UNCUT' else d['mm']
                        const=issue(d,heads[v],su['pooled']['constant']['q'],True)
                        rs[v].append(dict(**meta,dual=dual,dual_mm=d['mm'],single=single,single_mm=s['mm'],constant=const,
                            constant_mm=d['mm'],dual_reason=d['reason'],single_reason=s['reason']))
            total+=1
        if (e['index']+1)%10==0:print('corrected validation',e['index']+1,flush=True)
    assert total==1057
    sums={}
    for v in c.VIEWS:
        sums[v]={}
        for mode in ('dual','single','constant'):
            sums[v][mode]=old.metrics(rs[v],mode,v)
            sums[v][mode]['signed_bias_mm']={str(k):dist([r[mode+'_mm']-k for r in rs[v] if r['truth']==k and r[mode+'_mm'] is not None]) for k in range(14)}
    c.put(c.OUT/'eval_slit_v5_1_d2val.json',dict(binding=stamp,summary=sums,records=rs))
    charts={v:{n:workstats([r for r in data if n=='all' or r['role']==n]) for n in ('all','work_closed_entrance','work_open')} for v,data in wrs.items()}
    c.put(c.OUT/'eval_work_chart_d2val.json',dict(binding=stamp,summary=charts,records=wrs))
    arc=c.read(c.PARENT);lp=c.old.OUT/'latency_fsm_states_u3b.json';priorlat=c.read(c.checked(lp,arc['sha256'][c.key(lp)]))
    summary={}
    for v,states in lat.items():
        summary[v]={}
        for n,data in states.items():
            valid=[r for r in data if r['valid']];assert len({r['frame'] for r in valid})==len(valid)
            samples=valid[20:];wall=old.pct(r['wall_ms'] for r in samples)
            prev={r['frame']:r['wall_ms'] for r in [x for x in priorlat['records'][v][n] if x['valid']][20:]}
            matched=[r for r in samples if r['frame'] in prev]
            a,b=[old.pct(vals)['p95'] for vals in ([prev[r['frame']] for r in matched],[r['wall_ms'] for r in matched])]
            summary[v][n]=dict(total=len(data),warmups=min(len(valid),20),after_warmup=len(samples),wall_ms=wall,cuda_forward_ms=old.pct(r['cuda_forward_ms'] for r in samples),
                historical_common_valid_frames=len(matched),common_old_wall_p95=a,common_new_wall_p95=b,common_p95_speedup=a/b if b else None,
                passed=len(samples)>=200 and wall['p95']<=200)
    c.put(c.OUT/'latency_fsm_states_u3b1.json',dict(binding=stamp,scope='Distinct valid complete paths only. GPU events are forward only. Historical common-frame ratios are not isolated CPU microbenchmarks.',
        device=torch.cuda.get_device_name(),summary=summary,records=lat,nominal_same_pose={
            v:dict(n=len(a),usable=sum(r['usable'] for r in a),false_pull=sum(r['action']=='would_pull' for r in a),records=a) for v,a in nominal.items()}))
    gr=bind(old.g6,c=c,slit=slit,observation=observation,issue=issue)(nets['main'],heads['main'],cal['summary']['main'])
    for r in gr['cases']:
        inter=r['cert']['interval'];r['legacy_output']=ambiguity(None if inter is None else np.array(inter)/1000)
        r['legacy_passed']=r['legacy_output'] in ('ABSTAIN','interval_spanning_7mm_and_10mm')
    c.put(c.OUT/'eval_g6_counterfactual.json',dict(binding=stamp,**gr,legacy_passed=all(r['legacy_passed'] for r in gr['cases'])))


if __name__=='__main__':
    with torch.inference_mode():main()
