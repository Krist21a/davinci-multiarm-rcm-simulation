"""Measure three real optical modules on the very same held-out exposure or report not measurable."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import platform
from time import perf_counter_ns

import numpy as np
import torch

import s2a2_latency as prior
import s2a4_io as io
import s2a4_outboard_reader as reader
import s2a4_study as study


@torch.inference_mode()
def decision(model,outnet,v,q,pool):
    a,r=q['a'],q['r'];rgb,z,sensor_call,sim=prior.sensor(a,r,'rgbd')
    start=perf_counter_ns();x,k,far,kw=prior.prepare(a,r,'rgbd',rgb,z)
    x=prior.base.tensor(x);K=torch.from_numpy(k)[None].cuda();zc=prior.base.zcrop(kw)
    torch.cuda.current_stream().synchronize()
    times=dict(algo_prepare_ms=prior.ms(start),sensor_sim_ms=sim,make_stream_rgbd_ms=sensor_call)
    t=perf_counter_ns()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        det=model.tools[v](x)
    obs=prior.observations(det);times['tool_detector_wall_ms']=prior.ms(t)
    def solve():
        tic=perf_counter_ns();p=model.reader.estimate(obs,k,far,**kw)
        return p,prior.ms(tic)
    fut=pool.submit(solve) if pool else None
    if fut is None:
        pose,times['cad_trf_ms']=solve()
    t=perf_counter_ns()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=model.sheets[v].predict_full(q['b'][0],x,K)
    tissue=prior.measure(*q['b'][1],pred,zc,k);times['tissue_tracker_planes_ms']=prior.ms(t)
    t=perf_counter_ns();e0,e1=(torch.cuda.Event(enable_timing=True) for _ in range(2));e0.record()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p=outnet(q['out'][0],x,K)
    e1.record()
    out=reader.measure(q['out'][1],p,zc,k)
    times['outboard_tracker_reader_ms']=prior.ms(t)
    if fut is not None:
        pose,times['cad_trf_ms']=fut.result()
    stamp=q['id'];base=prior.optics.disposition(stamp,stamp,pose,tissue)
    joint=base=='observable' and out['usable'] and out['pair'] is not None and len(out['rows'])>=3
    times['algo_total_ms']=prior.ms(start);times['outboard_forward_cuda_ms']=e0.elapsed_time(e1)
    return dict(id=stamp,ms=times,joint_success=joint,base=base,pose=pose['reason'],s_m=tissue['s_m'],outer=out)


def makecase(g,reg,model,net,v,f,refs):
    i=f['ep'];ep=io.manifest(g,reg,i);rows={r['name']:r for r in ep['frames']}
    name=f['frame'];refname=ep['reference_frame'];assert name!=refname and i in io.HOLD
    if i not in refs:
        a,_=study.sensor(g,ep,rows[refname],v);im=study.decoded(a,rows[refname])
        x,K,z,k=study.tensors(*im)
        refs[i]=prior.base.sheet(model.sheets[v],x,k,z)[0],study.predict(net,im)[0]
    a,_=study.sensor(g,ep,rows[name],v)
    return dict(id=(i,0,int(name[6:10]),v),a=a,r=rows[name],b=refs[i][0],out=refs[i][1],expected=f['reading'])


def ordered(frames,v):
    return sorted(frames,key=lambda x:hashlib.sha256(f"A4/{v}/{x['ep']}/{x['frame']}".encode()).digest())


@torch.inference_mode()
def gpu_only(net,cases):
    fixtures=[]
    for q in cases:
        x,K,_,_=study.tensors(*study.decoded(q['a'],q['r']))
        fixtures.append((q['out'][0],x,K))
    results=[]
    for j in range(-20,200):
        a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2));a.record()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            net(*fixtures[j%len(fixtures)])
        b.record();b.synchronize()
        if j>=0:
            results.append(a.elapsed_time(b))
    stats=prior.base.stats(results)
    return dict(fields=stats,p95_within_20ms=stats['p95']<=20,warmups=20,raw_ms=results,ids=[q['id'] for q in cases])


def main():
    g,reg,_,nets=study.setup('timing');model=prior.base.setup()
    env=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
             python=platform.python_version(),cpu=platform.processor(),numpy=np.__version__)
    old=io.read(io.A2/'arithmetic_v1/latency.json')['environment']
    assert all(env[k]==old[k] for k in env) and torch.get_num_threads()==old['threads']
    hold=io.read(io.OUT/'hold_optical.json')
    cameras={}
    for v,net in nets.items():
        rows=ordered([f for f in hold if f['view']==v and not f['is_ref']],v)
        refs={};ok=[];checked=[];reasons=Counter()
        for f in rows:
            if not f['reading']['usable']:
                continue
            q=makecase(g,reg,model,net,v,f,refs);d=decision(model,net,v,q,None)
            assert q['expected']==d['outer']
            checked.append(dict(id=d['id'],base=d['base'],joint=d['joint_success'],closed=f['closed']))
            reasons[d['base']]+=1
            if d['joint_success']:
                ok.append(f)
        unique=[];seen=set()
        for f in ok:
            if f['ep'] not in seen:
                unique.append(f);seen.add(f['ep'])
        selected=(unique+[f for f in ok if f not in unique])[:8]
        cases=[makecase(g,reg,model,net,v,f,refs) for f in selected]
        forward=gpu_only(net,cases or [makecase(g,reg,model,net,v,f,refs) for f in rows[:8]])
        rec=dict(nonreference=len(rows),outer_eligible=len(checked),joint_eligible=len(ok),joint_closed=sum(f['closed'] for f in ok),
            confirmed=checked,base_dispositions=reasons,forward_gpu_only=forward,fixtures=[q['id'] for q in cases],modes={})
        for mode in ('serial','pipeline'):
            if not cases:
                rec['modes'][mode]=dict(status='NOT_MEASURABLE_NO_REAL_JOINT_SUCCESS',n=0,p50=None,p95=None,p99=None,budgets_ms=None)
                continue
            measured=[]
            with ThreadPoolExecutor(max_workers=1) as pool:
                for j in range(-20,200):
                    q=cases[j%len(cases)]
                    result=decision(model,net,v,q,pool if mode=='pipeline' else None)
                    assert result['joint_success'] and result['outer']==q['expected']
                    if j>=0:
                        measured.append(result)
            fields={k:prior.base.stats([x['ms'][k] for x in measured]) for k in measured[0]['ms']}
            rec['modes'][mode]=dict(status='MEASURED',n=200,warmups=20,fields=fields,budgets_ms={str(t):dict(
                p95_ok=fields['algo_total_ms']['p95']<=t,missed=sum(d['ms']['algo_total_ms']>t for d in measured)) for t in (200,250,400)})
            io.put(io.OUT/f'latency_{v}_{mode}.json',dict(summary=rec['modes'][mode],rows=measured))
        cameras[v]=rec
        print(v,'eligible',len(ok),{k:r.get('fields',{}).get('algo_total_ms') for k,r in rec['modes'].items()},flush=True)
    io.put(io.OUT/'latency.json',dict(cameras=cameras,environment=env,
        scope='Held-out optics only, same-frame stereo S1-C pose, supported finite S1-B slit and finite post-MAD outboard. Overstretch is reportable optical evidence, never a pull permission. Sensor simulation timed separately.'))


if __name__=='__main__':
    main()
