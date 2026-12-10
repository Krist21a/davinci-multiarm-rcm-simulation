"""Paired native exposures, isolated sensor simulation, frozen inference and CAD profile."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import cProfile
import json
import platform
import pstats
from time import perf_counter_ns
from types import FunctionType, MethodType

import numpy as np
import torch

import markerless_stage1_data as data
import markerless_tool_pose_v4_2 as pose42
import s2a2_io as io
import s2a2_outer as outer
import s2a_optics as optics
import s2a_timing as base
from detector_v4_1 import observations
from s1b_reader_v4_1 import measure


def ms(t):
    return (perf_counter_ns()-t)/1e6


def clean_sensor(reg,i,name,v,s):
    with io.capture(reg,i,name) as raw:
        a=optics.select(raw,v,s)
    # Archive sanitation is never charged as part of operational sensing/algorithm.
    # The FK stream uses a dummy zero plane only for sanitation; no depth read.
    z=a['depth'] if s=='rgbd' else np.zeros(a['rgb'].shape[:2],np.float32)
    a['rgb'],z,audit=outer.sanitize(a['rgb'],z)
    if s=='rgbd':
        a['depth']=z
    return a,audit


def sensor(a,r,s):
    if s!='rgbd':
        return a['rgb'],None,0.,0.
    t=perf_counter_ns()
    intr=optics._prepare_intrinsics(a['intrinsics'])
    rgb=optics._image('rgb',a['rgb'],intr)
    raw=optics._numeric('depth',a['depth'])
    if raw.shape!=rgb.shape[:2]:
        raise ValueError('wrong native depth')
    before=perf_counter_ns()
    rgb,z,_=data.make_stream_rgbd(rgb,raw,intr,r['sigma_m'],r['rgbd_seed'])
    call=ms(before)
    return rgb,z,call,ms(t)


def prepare(a,r,s,rgb,z):
    intr=a['intrinsics']
    if s=='rgbd':
        crop,k=data.native_crop(intr)
        return data.image_channels(rgb[crop],z[crop]),k,intr[3],{'rgbd':(rgb,z,intr)}
    return optics.prepare(a,r,s)


def fixtures(reg,models,v,s,group):
    stem=f'{v}_{s}_{group}'
    past=io.read(io.old.OUT/(stem+'_serial.json'))['rows']
    stamps=[tuple(r['id']) for r in past[:8]]
    assert len(set(stamps))==8 and all(tuple(r['id'])==stamps[i%8] for i,r in enumerate(past))
    refs={};result=[]
    for i,epoch,tick,view in stamps:
        assert view==v
        ep=io.read(io.old.DEV/f'D_train/ep{i:05d}.json')
        rows={f['name']:f for f in ep['frames']}
        if i not in refs:
            n=ep['reference_frame'];a,chk=clean_sensor(reg,i,n,v,s)
            rgb,z,_,_=sensor(a,rows[n],s)
            x,k,_,kw=prepare(a,rows[n],s,rgb,z)
            b,_=base.sheet(models.sheets[v],base.tensor(x),k,base.zcrop(kw))
            refs[i]=b,outer.observe(rgb,z,a['intrinsics']) if s=='rgbd' else None,chk
        n=f'frame_{tick:04d}.npz';a,chk=clean_sensor(reg,i,n,v,s)
        result.append(dict(stamp=(i,epoch,tick,v),a=a,r=rows[n],ref=refs[i][0],outer=refs[i][1],
                           sanitation=dict(current=chk,reference=refs[i][2])))
    return result


@torch.inference_mode()
def decision(models,v,s,case,pool,*,capture=False):
    a,r=case['a'],case['r']
    start=perf_counter_ns()
    rgb,z,call,sim=sensor(a,r,s)
    t=perf_counter_ns()
    x,k,far,kw=prepare(a,r,s,rgb,z)
    if s=='rgb_fk':
        kw['sigma']=models.sigmas[f'{v}_stream_{s}']['sigma_coord_px']
    zc=base.zcrop(kw);x=base.tensor(x);K=torch.from_numpy(k)[None].cuda()
    torch.cuda.current_stream().synchronize()
    prep=ms(t)
    ab=perf_counter_ns();ea,eb,ec,ed=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
    ea.record()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        det=models.tools[v](x)
    eb.record();obs=observations(det)
    detect=ms(ab)
    def solve():
        begin=perf_counter_ns();p=models.reader.estimate(obs,k,far,**kw)
        return p,ms(begin)
    fut=pool.submit(solve) if pool is not None else None
    if fut is None:
        pose,cad=solve()
    bc=perf_counter_ns();ec.record()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=models.sheets[v].predict_full(case['ref'][0],x,K)
    ed.record();ed.synchronize();tr=ms(bc)
    clock=perf_counter_ns();tissue=measure(*case['ref'][1],pred,zc,k);planes=ms(clock)
    clock=perf_counter_ns()
    if s=='rgbd':
        current=outer.observe(rgb,z,a['intrinsics'],case['outer'])
        proximal=outer.compare(case['outer'],current)
    else:
        proximal=dict(action='no_stereo_shadow',e_out_mm=None,mad_out_mm=None,usable=False)
    prox=ms(clock)
    if fut is not None:
        pose,cad=fut.result()
    st=case['stamp'];result=optics.disposition(st,st,pose,tissue)
    verdict=('shadow_only' if s=='rgb_fk' else 'observation_only' if result=='observable' and proximal['usable']
             and proximal['action']!='overstretch_veto' else 'abstain')
    algo=ms(t);both=ms(start)
    times=dict(sensor_sim_ms=sim,make_stream_rgbd_ms=call,algo_prepare_ms=prep,
        reconstructed_prepare_ms=sim+prep,algo_total_ms=algo,combined_ms=both,
        s1c_detector_wall_ms=detect,s1c_forward_cuda_ms=ea.elapsed_time(eb),s1c_cad_trf_ms=cad,
        s1b_tracker_wall_ms=tr,s1b_forward_cuda_ms=ec.elapsed_time(ed),s1b_planes_ms=planes,outer_ms=prox)
    return dict(id=st,ms=times,pose=pose['reason'],s_m=tissue['s_m'],tissue_reason=tissue['reason'],
                prior_disposition=result,outer=proximal,disposition=verdict),((obs,k,far,kw) if capture else None)


def cached_estimate(reader):
    env=dict(pose42.Reader.estimate.__globals__);counts=Counter()
    def wrap(paired):
        last=None;value=None
        def memo(x):
            nonlocal last,value
            key=(x.dtype.str,x.shape,x.tobytes())
            if key!=last:
                value=paired(x);last=key;counts['computed']+=1
            else:
                counts['reused']+=1
            # scipy robust loss can scale residual/Jacobian in place.
            return value[0].copy(),value[1].copy()
        return memo
    env['objective']=lambda *args,**kw:wrap(pose42.objective(*args,**kw))
    env['map_objective']=lambda *args,**kw:wrap(pose42.map_objective(*args,**kw))
    fn=MethodType(FunctionType(pose42.Reader.estimate.__code__,env),reader)
    return fn,counts


def signature(value):
    # Python JSON round-trips float64 values exactly including signed zero.
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':'))


def profile(reader,samples):
    fast,counts=cached_estimate(reader);rows=[]
    for label,args in samples:
        obs,k,far,kw=args
        p=cProfile.Profile();p.enable()
        orig=reader.estimate(obs,k,far,**kw);p.disable()
        fn={}
        for (file,_,name),(cc,n,self_s,cum_s,_) in pstats.Stats(p).stats.items():
            if name in ('refine_seed','planar_seeds','render','hits','least_squares','pair','gate','estimate'):
                f=file.replace('\\','/').rsplit('/',1)[-1]+':'+name
                rec=fn.setdefault(f,dict(calls=0,self_ms=0.,cumulative_ms=0.))
                rec['calls']+=n;rec['self_ms']+=1000*self_s;rec['cumulative_ms']+=1000*cum_s
        baseline=signature(orig);equal=signature(fast(obs,k,far,**kw))==baseline
        candidate=[];standard=[];before=counts.copy()
        for j in range(4):
            for typ in (('orig','fast') if j%2==0 else ('fast','orig')):
                run=fast if typ=='fast' else reader.estimate
                t=perf_counter_ns();res=run(obs,k,far,**kw);duration=ms(t)
                (candidate if typ=='fast' else standard).append(duration)
                equal&=signature(res)==baseline
        rows.append(dict(fixture=label,profile=fn,original_ms=standard,memoized_ms=candidate,
                         outputs_bit_identical=equal,cache_calls=dict(counts-before)))
    return rows


def group_profile(rows):
    orig=np.array([r['original_ms'] for r in rows]);new=np.array([r['memoized_ms'] for r in rows])
    totals=Counter()
    for r in rows:
        totals.update({k:v['cumulative_ms'] for k,v in r['profile'].items()})
    return dict(paired_solves=orig.size,identical=all(r['outputs_bit_identical'] for r in rows),
        original_ms=base.stats(orig.ravel()),memoized_ms=base.stats(new.ravel()),paired_saving_ms=base.stats((orig-new).ravel()),
        total_wall_reduction_percent=float(100*(orig.sum()-new.sum())/orig.sum()),
        cumulative_ms_per_profiled_solve={k:val/len(rows) for k,val in totals.items()})


def main():
    reg=io.start('latency');models=base.setup()
    env=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
             python=platform.python_version(),cpu=platform.processor(),numpy=np.__version__,threads=torch.get_num_threads())
    oldenv=io.read(io.old.OUT/'latency.json')['environment']
    assert all(env[k]==oldenv[k] for k in ('device','torch','cuda','python','cpu','numpy')) and env['threads']==oldenv['num_threads']
    totals={};had=[];samples=[]
    for v in ('main','hd'):
        for s in ('rgbd','rgb_fk'):
            for g in ('observable','abstain'):
                cohort=fixtures(reg,models,v,s,g)
                for mode in ('serial','pipeline'):
                    cell=f'{v}_{s}_{g}_{mode}';past=io.read(io.old.OUT/(cell+'.json'))['rows']
                    rows=[]
                    with ThreadPoolExecutor(max_workers=1) as worker:
                        for j in range(-20,200):
                            c=cohort[j%8];save=mode=='serial' and 192<=j<200
                            d,args=decision(models,v,s,c,worker if mode=='pipeline' else None,capture=save)
                            if j>=0:
                                assert list(d['id'])==past[j]['id']
                                d['paired_historical_prepare_ms']=past[j]['ms']['prepare_ms']
                                d['same_historical_disposition']=past[j]['disposition']==d['prior_disposition']
                                rows.append(d)
                            if save:
                                samples.append((dict(cell=cell,id=c['stamp']),args))
                    fields={n:base.stats([r['ms'][n] for r in rows]) for n in rows[0]['ms']}
                    budget={str(L):dict(p95_ok=fields['algo_total_ms']['p95']<=L,
                            missed=sum(r['ms']['algo_total_ms']>L for r in rows)) for L in (200,250,400)}
                    totals[cell]=dict(fields=fields,budgets=budget,old_joint_matches=sum(r['same_historical_disposition'] for r in rows),
                        historical_prepare=base.stats([r['paired_historical_prepare_ms'] for r in rows]),
                        simulator_share_of_reconstructed_prepare=base.stats([r['ms']['make_stream_rgbd_ms']/r['ms']['reconstructed_prepare_ms'] for r in rows]),
                        actual_joint=Counter(r['prior_disposition'] for r in rows),outer_actions=Counter(r['outer']['action'] for r in rows))
                    io.put(io.OUT/(cell+'.json'),dict(warmups=20,repetitions=200,fixtures=[dict(stamp=x['stamp'],palette=x['sanitation']) for x in cohort],
                           summary=totals[cell],rows=rows))
                    print(cell,fields['algo_total_ms'],flush=True)
    io.put(io.OUT/'latency.json',dict(environment=env,cells=totals,
        scope='In-memory sensor synthesis outside algorithm; M6 archive preprocessing not a timed stage. FK is non-authoritative and never borrows depth.'))
    had=profile(models.reader,samples)
    io.put(io.OUT/'cad_profile.json',dict(note='Separate from primary timing. cProfile cumulative times overlap. No solver edit or tolerance change. Timing coverage: four AB/BA pairs per unique view/stream/exposure; no across-frame reuse.',
        per_stream={s:group_profile([r for r in had if f'_{s}_' in r['fixture']['cell']]) for s in ('rgbd','rgb_fk')},rows=had))


if __name__=='__main__':
    main()
