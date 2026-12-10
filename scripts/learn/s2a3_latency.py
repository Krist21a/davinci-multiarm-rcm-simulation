"""Only genuine finite, post-MAD non-reference D_train measurements enter these cells."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import platform
from types import FunctionType

import numpy as np
import torch

import s2a2_latency as prior
from s2a2_outer import sanitize
import s2a3_inventory as io
import s2a3_outer_3d as outer


def selection(pool,v):
    records=sorted((x for x in pool if x['view']==v and x['reading']['usable']),
        key=lambda x:hashlib.sha256(f"S2-A3/{v}/{x['ep']}/{x['frame']}".encode()).digest())
    unique=[];seen=set()
    for r in records:
        if r['ep'] not in seen:
            seen.add(r['ep']);unique.append(r)
    return (unique+[r for r in records if r not in unique])[:8],len(records)


def native(reg,i,name,v):
    a=io.train_packet(reg,i,name,v)
    a['rgb'],a['depth'],audit=sanitize(a['rgb'],a['depth'])
    assert not any(audit['after'].values())
    return a


def cases(reg,model,chosen,v):
    refs={};out=[]
    for f in chosen:
        i=f['ep'];ep=io.read(io.DEV/f'D_train/ep{i:05d}.json')
        rows={x['name']:x for x in ep['frames']};refname=ep['reference_frame']
        assert f['frame']!=refname
        if i not in refs:
            a=native(reg,i,refname,v);rgb,z,_,_=prior.sensor(a,rows[refname],'rgbd')
            x,k,_,kw=prior.prepare(a,rows[refname],'rgbd',rgb,z)
            b,_=prior.base.sheet(model.sheets[v],prior.base.tensor(x),k,prior.base.zcrop(kw))
            o=outer.observe(rgb,z,a['intrinsics'])
            assert o==f['ref'] and o['reason'] is None
            refs[i]=b,o
        a=native(reg,i,f['frame'],v);b,o=refs[i]
        out.append(dict(a=a,r=rows[f['frame']],ref=b,outer=o,stamp=(i,0,int(f['frame'][6:10]),v),expected=f['reading']))
    return out


def main():
    reg=io.start('latency')
    r=io.read(io.OUT/'train_screen.json')
    results={}
    orig=prior.decision.__wrapped__
    run=torch.inference_mode()(FunctionType(orig.__code__,dict(orig.__globals__,outer=outer)))
    run.__wrapped__.__kwdefaults__=dict(orig.__kwdefaults__)
    model=None
    env=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
             python=platform.python_version(),cpu=platform.processor(),numpy=np.__version__)
    old=io.read(io.OLD/'arithmetic_v1/latency.json')['environment']
    assert all(env[k]==old[k] for k in env)
    for v in ('main','hd'):
        primary,n=selection(r['records'],v);label='nominal_83'
        if not primary:
            primary,n=selection(r['supplemental_timing_only'],v);label='supplemental_D_train'
        if not primary:
            results[v]=dict(status='NOT_MEASURABLE_NO_VALID_NONREFERENCE_EXPOSURE',eligible=0,unique=0,n=0,
                modes={mode:dict(p50=None,p95=None,p99=None,passes_250ms=None,passes_400ms=None) for mode in ('serial','pipeline')})
            continue
        if model is None:
            model=prior.base.setup()
        samples=cases(reg,model,primary,v);records={}
        for mode in ('serial','pipeline'):
            measured=[]
            with ThreadPoolExecutor(max_workers=1) as pool:
                for j in range(-20,200):
                    case=samples[j%len(samples)]
                    res,_=run(model,v,'rgbd',case,pool if mode=='pipeline' else None)
                    assert res['outer']==case['expected'] and res['outer']['usable'] and res['outer']['mad_out_mm']<=.15
                    assert sum(z is not None for z in res['outer']['paired_width_deltas_mm'])>=3
                    if j>=0:
                        measured.append(res)
            fields={k:prior.base.stats([s['ms'][k] for s in measured]) for k in measured[0]['ms']}
            budgets={str(limit):dict(p95_pass=fields['algo_total_ms']['p95']<=limit,
                missed=sum(t['ms']['algo_total_ms']>limit for t in measured)) for limit in (250,400)}
            records[mode]=dict(fields=fields,budgets_ms=budgets,success=200,
                outer_actions=Counter(s['outer']['action'] for s in measured),prior_joint=Counter(s['prior_disposition'] for s in measured))
            io.put(io.OUT/f'latency_{v}_{mode}.json',dict(registered_warmups=20,rows=measured,summary=records[mode]))
            print(v,mode,fields['algo_total_ms'],flush=True)
        results[v]=dict(status='MEASURED_REAL_OUTER_PATH',eligible=n,unique=len(samples),source=label,
            n_per_schedule=200,fixtures=[s['stamp'] for s in samples],modes=records)
    io.put(io.OUT/'latency.json',dict(environment=env,threads_if_measured=2,cameras=results,
        scope='Decoded RGB-D to fresh joint decision including 3D outer observer. Sensor simulation excluded; lack of a valid real stimulus never receives a synthetic or abstain time.'))


if __name__=='__main__':
    main()
