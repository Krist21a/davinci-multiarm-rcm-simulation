"""True joint-success closed-frame timings, retaining S2-A4's clock boundaries and schedules."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import platform

import numpy as np
import torch

import s2a4_1_io as io
import s2a4_1_study as study
import s2a4_latency as frozen
from s2a4_outboard_reader_v1_1 import measure


def main(g,reg):
    nets=io.models(reg);models=frozen.prior.base.setup()
    env=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
        python=platform.python_version(),cpu=platform.processor(),numpy=np.__version__,threads=torch.get_num_threads())
    previous=io.read(io.old.A2/'arithmetic_v1/latency.json')['environment']
    assert all(v==previous[k] for k,v in env.items())
    cohort=io.read(io.OUT/'hold_optical.json')
    assert study.reader.measure is measure
    decision=torch.inference_mode()(study.bind(frozen.decision.__wrapped__,reader=study.reader))
    # Do not replace module globals. Only the outboard reference constructor changes.
    proxy=study.SimpleNamespace(sensor=study.base.sensor,decoded=study.base.decoded,tensors=study.base.tensors,predict=study.predict)
    makecase=study.bind(frozen.makecase,study=proxy)
    parent=io.read(io.old.OUT/'registration.json');results={}
    for v in ('main','hd'):
        refs={};checks=[];ok=[]
        rows=frozen.ordered([f for f in cohort if f['view']==v and f['closed'] and not f['is_ref']],v)
        assert len(rows)==80 and len(set((f['ep'],f['frame']) for f in rows))==80
        for f in rows:
            if not f['reading']['usable']:
                continue
            q=makecase(g,parent,models,nets[v],v,f,refs)
            d=decision(models,nets[v],v,q,None)
            assert d['outer']==f['reading']
            checks.append(dict(id=d['id'],joint=d['joint_success'],base=d['base'],pose=d['pose'],s_m=d['s_m'],outer=d['outer']['action']))
            if d['joint_success']:
                ok.append(f)
        unique=[];seen=set()
        for f in ok:
            if f['ep'] not in seen:
                unique.append(f);seen.add(f['ep'])
        selected=(unique+[f for f in ok if f not in unique])[:8]
        cases=[makecase(g,parent,models,nets[v],v,f,refs) for f in selected]
        rec=dict(closed_nonreference=len(rows),outer_eligible=len(checks),joint_eligible=len(ok),joint_distinct_episodes=len(seen),
            fixtures=[q['id'] for q in cases],multi_stimulus=len(cases)>=2,checked=checks,modes={})
        print(v,'joint',len(ok),'fixtures',rec['fixtures'],flush=True)
        for mode in ('serial','pipeline'):
            if not cases:
                rec['modes'][mode]=dict(status='NOT_MEASURABLE_NO_CLOSED_JOINT_SUCCESS',n=0,fields=None,budgets_ms=None)
                continue
            rows_ms=[]
            with ThreadPoolExecutor(max_workers=1) as pool:
                for j in range(-20,200):
                    q=cases[j%len(cases)];d=decision(models,nets[v],v,q,pool if mode=='pipeline' else None)
                    assert d['joint_success'] and d['outer']==q['expected'] and d['base']=='observable'
                    if j>=0:
                        rows_ms.append(d)
            t=[f['ms']['algo_total_ms'] for f in rows_ms]
            fields={k:frozen.prior.base.stats([f['ms'][k] for f in rows_ms]) for k in rows_ms[0]['ms']}
            rec['modes'][mode]=dict(n=len(t),warmups=20,fields=fields,
                status='MULTI_STIMULUS' if len(cases)>=2 else 'SINGLE_STIMULUS_ONLY',
                repetitions_by_stimulus=Counter(str(f['id']) for f in rows_ms),
                budgets_ms={str(b):dict(p95_pass=fields['algo_total_ms']['p95']<=b,missed=sum(ms>b for ms in t)) for b in (200,250,400)})
            io.put(io.OUT/f'latency_{v}_{mode}.json',dict(summary=rec['modes'][mode],rows=rows_ms))
            print(v,mode,fields['algo_total_ms'],flush=True)
        results[v]=rec
    io.put(io.OUT/'latency.json',dict(cameras=results,environment=env,scope='Preselected real joint-success closed HOLD exposures only. Sensor synthesis measured separately and excluded from the algorithm clock; not an acquisition or online rate.'))
