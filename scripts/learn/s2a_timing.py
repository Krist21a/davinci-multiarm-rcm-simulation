"""Real-wall, single-decision microbenchmark; no simulator and no actuator client."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np
import torch

import s2a_inventory as inv
import s2a_optics as optics
import markerless_stage1_data as data
from detector_v4_1 import DetectorV4, observations
from markerless_tool_pose_v4_2 import Reader
from s1b_reader_v4_1 import measure, seed_chart
from slit_lip_track_net_v4 import TrackerV4


def stats(seq,percentiles=(50,95,99)):
    x=np.array(seq,dtype=float)
    assert np.isfinite(x).all()
    return dict(n=len(x),**{f'p{p}':float(np.percentile(x,p)) if len(x) else None for p in percentiles})


def elapsed(start):
    return (perf_counter_ns()-start)*1.e-6


class Models:
    def __init__(self):
        self.tools={}; self.sheets={}
        for v in ('main','hd'):
            for typ,folder,name,out in ((DetectorV4,inv.CNET,'detector_v4',self.tools),
                                        (TrackerV4,inv.BNET,'s1b_tracker_v4',self.sheets)):
                w=torch.load(folder/f'{name}_{v}.pt',map_location='cpu',weights_only=True)
                assert w['view']==v
                net=typ(v).eval().cuda().requires_grad_(False).to(memory_format=torch.channels_last)
                net.load_state_dict(w['model']);out[v]=net
        with np.load(inv.CAD,allow_pickle=False) as a:
            cad={k[7:]:a[k] for k in a.files if k.startswith('420179_')}
        self.reader=Reader(cad,inv.read(inv.CNET/'cache_registration.json')['features'])
        self.sigmas=inv.read(inv.CNET/'sigma_uv.json')['domains']


def tensor(x):
    return torch.from_numpy(x)[None].cuda().contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def sheet(net,x,k,z,ref=None):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=net.predict_full(x if ref is None else ref[0],x,torch.from_numpy(k)[None].cuda())
    if ref is None:
        ref=x,seed_chart(pred,pred['mask'][0].argmax(0).cpu().numpy(),z,k)
    return ref,measure(*ref[1],pred,z,k)


def zcrop(kw):
    if 'rgbd' not in kw:
        return None
    _,z,intr=kw['rgbd']
    return z[data.native_crop(intr)[0]]


def packet(r,ep,frame):
    folder=inv.STORE/'D_train'/f'ep{ep:05d}'/'markerless_v2_continued'
    p=folder/frame
    return np.load(inv.checked(p,r['input_sha256'][inv.key(p)]),allow_pickle=False)


def cases(reg,models,v,s):
    domain=f'{v}_stream_{s}'
    pose=inv.read(inv.CNET/'preflight_271_v4_2.json')['frames'][domain]
    by={(e['index'],f['frame']):f for e in inv.read(inv.BNET/'preflight_16ep_v4_1.json')['records'][domain] for f in e['frames']}
    pools={'observable':[],'abstain':[]}
    for f in pose:
        i,name=f['index'],f['frame'];b=by[i,name]
        if b['loaded']:
            yes=f['accepted'] and b['aperture_supported'] and b['s_m'] is not None
            pools['observable' if yes else 'abstain'].append((i,name,f['accepted'],b['s_m']))
    refs={};result={}
    for group,members in pools.items():
        ordered=sorted(members,key=lambda q:hashlib.sha256(f's2a/{q[0]}/{q[1]}'.encode()).digest())
        result[group]=[]
        for i,name,accepted,length in ordered[:8]:
            ep=inv.read(inv.DEV/f'D_train/ep{i:05d}.json');rows={f['name']:f for f in ep['frames']}
            if i not in refs:
                ref=ep['reference_frame']
                with packet(reg,i,ref) as raw:
                    x,k,_,kw=optics.prepare(optics.select(raw,v,s),rows[ref],s)
                refs[i],_=sheet(models.sheets[v],tensor(x),k,zcrop(kw))
            with packet(reg,i,name) as raw:
                sensor=optics.select(raw,v,s)
            result[group].append((sensor,rows[name],refs[i],(i,0,int(name[6:10]),v),accepted,length))
        assert result[group]
    return result


@torch.inference_mode()
def decision(models,v,s,case,pool):
    sensor,row,ref,stamp,expected_tool,expected_length=case
    before=perf_counter_ns()
    x,k,far,kw=optics.prepare(sensor,row,s)
    if s=='rgb_fk':
        kw['sigma']=models.sigmas[f'{v}_stream_{s}']['sigma_coord_px']
    z=zcrop(kw); x=tensor(x); K=torch.from_numpy(k)[None].cuda()
    torch.cuda.current_stream().synchronize()
    times={'prepare_ms':elapsed(before)}
    clock=perf_counter_ns()
    a,b,c,d=(torch.cuda.Event(enable_timing=True) for _ in range(4))
    a.record()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=models.tools[v](x)
    b.record()
    obs=observations(pred)
    times['s1c_detector_wall_ms']=elapsed(clock)

    def solve():
        t=perf_counter_ns()
        res=models.reader.estimate(obs,k,far,**kw)
        return res,elapsed(t)

    fut=pool.submit(solve) if pool else None
    if fut is None:
        pose,times['s1c_cad_trf_ms']=solve()
    clock=perf_counter_ns()
    c.record()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=models.sheets[v].predict_full(ref[0],x,K)
    d.record();d.synchronize()
    times['s1b_tracker_wall_ms']=elapsed(clock)
    clock=perf_counter_ns()
    tissue=measure(*ref[1],pred,z,k)
    times['s1b_reader_planes_ms']=elapsed(clock)
    if fut is not None:
        pose,times['s1c_cad_trf_ms']=fut.result()
    disposition=optics.disposition(stamp,stamp,pose,tissue)
    times['total_wall_ms']=elapsed(before)
    times.update(s1c_forward_cuda_ms=a.elapsed_time(b),s1b_forward_cuda_ms=c.elapsed_time(d))
    # Checks and serialization are not part of the controller budget.
    if (pose['accepted']!=expected_tool or (tissue['s_m'] is None)!=(expected_length is None)
            or expected_length is not None and abs(tissue['s_m']-expected_length)>1e-9):
        raise ValueError(f'not a frozen decision: {stamp} {v}/{s}')
    return times,disposition,pose['reason'],tissue['reason']


def setup():
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('registered CUDA BF16 deployment unavailable')
    return Models()


def main():
    reg=inv.bind();models=setup()
    meta=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
              python=platform.python_version(),cpu=platform.processor(),numpy=np.__version__,
              cuda_dtype='bf16 autocast',num_threads=torch.get_num_threads(),units='ms',
              clock='perf_counter_ns; CUDA event pairs on current stream')
    summary={}
    for v in ('main','hd'):
        for s in ('rgbd','rgb_fk'):
            samples=cases(reg,models,v,s)
            for group,fixtures in samples.items():
                for mode in ('serial','pipeline'):
                    key=f'{v}_{s}_{group}_{mode}'
                    rows=[]
                    with ThreadPoolExecutor(max_workers=1) as worker:
                        for i in range(220):
                            q=fixtures[i%len(fixtures)]
                            t,outcome,pr,br=decision(models,v,s,q,worker if mode=='pipeline' else None)
                            if (group=='observable')!=(outcome=='observable'):
                                raise ValueError('timing stratum mismatch')
                            if i>=20:
                                rows.append(dict(id=q[3],disposition=outcome,pose_reason=pr,tissue_reason=br,ms=t))
                    fields={f:stats([r['ms'][f] for r in rows]) for f in rows[0]['ms']}
                    deadlines={str(limit):dict(p95_within=fields['total_wall_ms']['p95']<=limit,
                        missed=sum(r['ms']['total_wall_ms']>limit for r in rows)) for limit in (200,400)}
                    summary[key]=dict(n=200,warmup=20,distinct=len(fixtures),fields=fields,deadlines_ms=deadlines)
                    inv.put(inv.OUT/(key+'.json'),dict(summary=summary[key],rows=rows))
                    print(key,fields['total_wall_ms'],flush=True)
    inv.put(inv.OUT/'latency.json',dict(environment=meta,cells=summary,
        scope='In-memory raw sensor to offline dual-reader disposition, one frame per decision. FK is shadow only. No real RPC/actuator/camera overhead; repeated stimuli, not scene prevalence.'))


if __name__=='__main__':
    main()
