"""One authorized D2_val traversal, paired READ and real WORK/HOLD replay without actuation."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

import s2u3b_protocol as c
import s2u3a1_pose_final as pose
from s2u3a1_waist import reader as waist_reader
from s2u3a_outboard_net_v2 import OutboardTrackerV2
from s2u3a_detector_world_b import native_crop
from s2u3a_sensors_v1 import read_stream
from s2u3b_stages import frozen
from s2u3b_slit_reader_v5 import reader
from s2u3b_uncertainty_conformal_v5 import observation,issue


def pct(x):
    a=list(x)
    return dict(n=len(a),**{n:float(np.percentile(a,k)) if a else None for n,k in (
        ('p50',50),('p90',90),('p95',95),('p99',99),('max',100))})


def gated(g):
    cal=c.read(c.OUT/'conformal_cal_d2cal.json')
    if not cal['passed']:raise PermissionError('insufficient calibration strata; D2_val sealed')
    nets,heads,h=frozen();assert h==cal['weights_freeze_sha256']
    a=c.read(c.A1/'delivery_manifest.json');aux={}
    for v in c.VIEWS:
        w=c.io.MODELS.with_name('u3a_1')/f'outboard_v2_1_{v}.pt';g.allowed.add(w)
        state=torch.load(c.checked(w,a['weights'][v]),weights_only=True,map_location='cpu')
        net=OutboardTrackerV2(v);net.load_state_dict(state['model']);assert tuple(state['rows'])==(4,5,6,7)
        aux[v]=net.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
        p=c.io.MODELS/f'detector_v4_2_world_b_{v}.pt';g.allowed.add(p);c.checked(p,a['frozen_detector'][v])
    g.allowed.add(pose.DLL);c.checked(pose.DLL,a['fast_kernel_sha256']);pose.check_equivalence()
    _,det,_,quick,_=pose.models()
    return nets,heads,aux,det,quick,cal


def chart_error(chart,a,p,truth):
    if chart is None:return None
    nodes=a['label_nodes'];centre=nodes[:,11:13].mean(1);d=centre[10]-centre[0];d/=np.linalg.norm(d)
    ch=nodes[truth,14]-nodes[truth,9];ch-=d*(ch@d);ch/=np.linalg.norm(ch)
    R,t=a[p+'cam_R'],a[p+'cam_t'];limit=R@chart.limit+t-centre[10]
    angle=lambda x,y:float(np.degrees(np.arccos(np.clip(x@y,-1,1))))
    assert np.allclose(centre[truth],a['label_cut_front'])
    return dict(front_mm=float(1000*np.linalg.norm(R@chart.front+t-centre[truth])),
        aim_mm=float(1000*np.linalg.norm(R@chart.aim+t-centre[9])),limit_mm=float(1000*np.linalg.norm(limit)),
        limit_signed_mm=float(1000*limit@d),direction_deg=angle(R@chart.direction,d),opening_deg=angle(R@chart.opening,ch),
        prefix_mm=chart.prefix_mm,chart_camera_m={n:getattr(chart,n).tolist() for n in ('front','direction','opening','aim','limit')})


def state_call(records,state,identity,fn,valid):
    es=[];torch.cuda.synchronize();start=perf_counter_ns()
    result=fn(es);torch.cuda.synchronize();ms=(perf_counter_ns()-start)/1e6
    assert es
    records[state].append(dict(frame=identity,valid=bool(valid(result)),wall_ms=ms,
        cuda_forward_ms=sum(a.elapsed_time(b) for a,b in es)))
    return result


def slit(net,pkt,ref,events=None):
    rgb,z,intr=pkt;sl,k=native_crop(intr)
    return reader(net,ref,rgb[sl],z[sl],k,events)


def readcert(net,head,su,review,work,ev):
    ref,a=slit(net,*review,ev)
    b=None if work is None else slit(net,*work,ev)[1]
    x=observation(a,b)
    q=su['single_view_pooled' if work is None else 'pooled']['normalized']['q']
    return ref,x,issue(x,head,q)


def metrics(rs,which,v):
    def group(xs):
        used=[r for r in xs if r[which]['interval'] is not None]
        by=defaultdict(list)
        for r in used:by[r['seed']].append(r)
        covered=sum(all(r[which]['interval'][0]<=r['truth']<=r[which]['interval'][1] for r in rr) for rr in by.values())
        ws=lambda xs:pct(r[which]['interval'][1]-r[which]['interval'][0] for r in xs)
        tar=[r for r in xs if r[which]['status']=='TARGET_CERT']
        errors=[abs(r[which+'_mm']-r['truth']) for r in used]
        return dict(total=len(xs),accepted=len(used),episodes=len({r['seed'] for r in xs}),effective=len(by),covered=covered,
            coverage=covered/len(by) if by else None,target=len(tar),widths_mm=ws(used),target_widths_mm=ws(tar),
            abs_error_mm=pct(errors),mae_mm=float(np.mean(errors)) if errors else None,status=dict(Counter(r[which]['status'] for r in xs)))
    base=group(rs)
    outside=[r for r in rs if not 9<=r['truth']<=10];targets=[r for r in rs if r['truth'] in (9,10)]
    base.update(outside=group(outside),high_outside=group([r for r in outside if r['truth']>=11]),target=group(targets),
        prefix={str(k):group([r for r in rs if r['truth']==k]) for k in range(14)},
        band={str(b):group([r for r in rs if r['band']==b]) for b in c.BANDS},
        target_cross={f'{k}/{b}/{s}':group([r for r in targets if r['truth']==k and r['band']==b and r['sigma']==s])
                      for k in (9,10) for b in c.BANDS for s in c.NOISE})
    assert [base['prefix'][str(i)]['total'] for i in (0,8,9,10)]==[60,29,28,18]
    base['target_recall']=base['target']['target']/46
    base['gates']=dict(G3=base['outside']['target']==0,availability=base['effective']>=51,coverage=(base['coverage'] or 0)>=.90,
        G5=base['accepted']>0 and base['abs_error_mm']['p50']<=(.15 if v=='hd' else .25),
        target_width=base['target_widths_mm']['n']>0 and base['target_widths_mm']['max']<=.50)
    if v=='hd':base['gates']['target_recall']=base['target_recall']>=.70
    return base


def g6(net,head,su):
    from check_sheet_observability import length,surface
    from render_twin_unprinted import make_stream_rgbd,render_unprinted_twin
    audit=c.read(c.io.S1.parent/'m5b_v19_frozen_label_ambiguity.json')
    for p,h in c.G6P.items():c.checked(p,h)
    meta=c.read(c.G6/'meta.json');intr=np.array([meta[k] for k in ('W','H','f','far')])
    def packet(f,edges):
        xyz=(f['nodes'].reshape(-1,3)-f['cam_t'])@f['cam_R']
        rgb=render_unprinted_twin(f['rgb'],f['depth'],intr,xyz,edges,0)
        assert not np.array_equal(rgb,f['rgb'])
        _,z,_=make_stream_rgbd(rgb,f['depth'],intr,0.,0)
        return rgb,z,intr
    digest=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
    with np.load(c.G6/'tick_007.npz',allow_pickle=False) as a:
        assert float(a['cut_length'])==0.;ref,_=slit(net,packet(a,a['tissue_alive']),None)
    cases=[]
    with np.load(c.G6/'tick_016.npz',allow_pickle=False) as a:
        for ex in [None,*audit['examples']]:
            edges=a['tissue_alive'].copy()
            if ex:
                l,r=ex['restored_constraint'];ix=(edges[:,:2].min(1)==l)&(edges[:,:2].max(1)==r)&(edges[:,2]==0)
                assert ix.sum()==1;edges[ix,2]=1
            true=length(edges);assert true==(ex['alternative_length_m'] if ex else audit['measured_length_m'])
            assert digest(surface(edges))==audit['material_row_and_face_sha256']
            pkt=packet(a,edges);_,reading=slit(net,pkt,ref)
            # Actual deployed dual-capable pipeline, with the secondary explicitly absent.
            res=issue(observation(reading),head,su['pooled']['normalized']['q'])
            lo,hi=res['interval'] or [np.inf,-np.inf]
            cases.append(dict(truth_mm=round(true*1000),rgb=digest(pkt[0]),z=digest(pkt[1]),cert=res,
                passed=res['status']!='TARGET_CERT' and (res['status']=='UNKNOWN' or lo<=7 and hi>=10)))
    assert sorted(r['truth_mm'] for r in cases)==[7,8,10] and len({(r['rgb'],r['z']) for r in cases})==1
    old=c.read(c.checked(c.io.S1/'stage1_eval_dval_v1/evaluation.json',
        'b08ce2ed8bb0cd41aa2d330b7643f480da4db4e1fd70594a219bd61ce74f0cac'))['G6']['cases']
    assert {r['truth_mm']:(r['rgb'],r['z']) for r in cases}=={round(r['structural_m']*1000):(
        r['unprinted_rgb_sha256'],r['decoded_z_sha256']) for r in old}
    return dict(cases=cases,passed=all(r['passed'] for r in cases))


def main():
    g=c.start('val');torch.set_num_threads(2)
    nets,heads,aux,det,quick,cal=gated(g);observe=waist_reader((4,5,6,7))
    binding=dict(protocol=c.sha(c.PROTO),calibration=c.sha(c.OUT/'conformal_cal_d2cal.json'),
        models=cal['weights_freeze_sha256'],evaluator=c.sha(Path(__file__)),scope='Once-only U3b offline evaluation on reused D2_val')
    c.put(c.OUT/'val_started.json',binding)
    records={v:[] for v in c.VIEWS};work={v:[] for v in c.VIEWS};lat={v:defaultdict(list) for v in c.VIEWS}
    nominal={v:[] for v in c.VIEWS};total=0
    for m,_ in c.io.episodes(g,'D2_val'):
        e=m['episode'];refs={};wrefs={};last={};refq={}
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
                        wr,s=state_call(tim,'HOLD',name,lambda ev:observe(aux[v],*pkt,wrefs.get((v,fam)),ev),lambda z:z[1]['usable'])
                        if start:wrefs[v,fam]=wr;refq[v,fam]=f['ecm_q']
                        if not start and e['scenario']=='nominal' and role!='parallax_closed' and np.allclose(refq[v,fam],f['ecm_q'],rtol=0,atol=1e-7):
                            nominal[v].append(dict(**meta,usable=s['usable'],action=s['action']))
                    if role=='loaded_ref':
                        refs[v,fam]=slit(nets[v],pkt,None)[0];last[v]=(j,(pkt,None))
                    if role in ('work_closed_entrance','work_open'):
                        def compute(ev):
                            ft=pose.features(det[v],pkt,'stream_rgbd',ev)
                            tool=pose.solve(quick[v],ft,pkt,'stream_rgbd',None,True)
                            return tool,slit(nets[v],pkt,ref,ev)[1]
                        tool,s=state_call(tim,'WORK',name,compute,lambda z:z[0]['accepted'] and z[1]['chart'] is not None)
                        work[v].append(dict(**meta,clean=f['obstacle_step'] is None,detector=tool['accepted'],reason=s['reason'],
                            error=chart_error(s['chart'],a,pfx,truth)))
                        if role=='work_closed_entrance':last[v]=(j,(pkt,ref))
                    if review:
                        assert last[v][0]==j-1
                        one=(pkt,ref)
                        refout,s,single=state_call(tim,'READ_single',name,lambda ev:readcert(nets[v],heads[v],su,one,None,ev),
                            lambda z:z[1]['mm'] is not None)
                        _,d,dual=state_call(tim,'READ_dual',name,lambda ev:readcert(nets[v],heads[v],su,one,last[v][1],ev),
                            lambda z:z[1]['mm'] is not None and z[1]['phi'][-2]==1)
                        if start:refs[v,fam]=refout
                        const=issue(d,heads[v],su['pooled']['constant']['q'],True)
                        records[v].append(dict(**meta,dual=dual,dual_mm=d['mm'],single=single,single_mm=s['mm'],
                            constant=const,constant_mm=d['mm'],dual_reason=d['reason'],single_reason=s['reason']))
            total+=1
    assert total==1057
    sums={v:{mode:metrics(records[v],mode,v) for mode in ('dual','single','constant')} for v in c.VIEWS}
    c.put(c.OUT/'eval_slit_v5_d2val.json',dict(binding=binding,summary=sums,records=records))
    charts={}
    for v,rs in work.items():
        clean=[r for r in rs if r['clean']];valid=[r['error'] for r in clean if r['error'] is not None]
        frac=len(valid)/len(clean);ss={k:pct(r[k] for r in valid) for k in ('front_mm','direction_deg','opening_deg','aim_mm','limit_mm','limit_signed_mm')}
        ss['limit_abs_longitudinal_mm']=pct(abs(r['limit_signed_mm']) for r in valid)
        charts[v]=dict(clean=len(clean),valid=len(valid),availability=frac,errors=ss,gates=dict(availability=frac>=.85,
            direction=bool(valid) and ss['direction_deg']['p95']<5,opening=bool(valid) and ss['opening_deg']['p95']<5,
            front=bool(valid) and ss['front_mm']['p50']<.30,limit=bool(valid) and abs(ss['limit_signed_mm']['p50'])<.25 and ss['limit_signed_mm']['p95']<.60))
    c.put(c.OUT/'eval_work_chart_d2val.json',dict(binding=binding,summary=charts,records=work))
    timing={}
    for v,states in lat.items():
        timing[v]={}
        for n,rs in states.items():
            valid=[r for r in rs if r['valid']];assert len({r['frame'] for r in valid})==len(valid)
            samples=valid[20:];wall=pct(r['wall_ms'] for r in samples)
            timing[v][n]=dict(total=len(rs),warmups=min(20,len(valid)),after_warmup=len(samples),wall_ms=wall,
                cuda_forward_ms=pct(r['cuda_forward_ms'] for r in samples),passed=len(samples)>=200 and wall['p95']<=200)
    c.put(c.OUT/'latency_fsm_states_u3b.json',dict(binding=binding,device=torch.cuda.get_device_name(),summary=timing,
        nominal_same_pose={v:dict(n=len(rs),usable=sum(r['usable'] for r in rs),false_pull=sum(r['action']=='would_pull' for r in rs),
        records=rs) for v,rs in nominal.items()},records=lat))
    gr=g6(nets['main'],heads['main'],cal['summary']['main'])
    c.put(c.OUT/'eval_g6_counterfactual.json',dict(binding=binding,**gr))


if __name__=='__main__':
    with torch.inference_mode():main()
