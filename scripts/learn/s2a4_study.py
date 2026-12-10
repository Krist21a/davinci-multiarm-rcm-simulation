"""Held-out and M6 optical predictions, then strictly downstream material-span scoring."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

import markerless_stage1_data as data
import s2a2_screen as legacy
from s2a2_outer import sanitize
from s2a_timing import tensor
import s2a4_io as io
from s2a4_outboard_net import OutboardTrackerV1
import s2a4_outboard_reader as reader


def bind():
    g,r=io.roots('bind')
    # Bind all non-training study code, fixture metadata and frozen evaluator inputs once.
    old=io.read(io.HIST/'registration.json')['input_sha256'];a3=io.read(io.A3/'registration.json')
    pins={n:h for n,h in old.items() if (io.ROOT/n).is_relative_to(io.M6) or n.endswith('preflight_271_v4_2.json') or n.endswith('preflight_16ep_v4_1.json')}
    src={io.key(p):io.sha(p) for p in sorted(io.HERE.glob('*s2a4*.py'))}
    assert all(io.key(io.HERE/n) in src for n in ('test_s2a4_outboard.py','s2a4_latency.py','run_s2a4_closeout.py'))
    io.put(io.OUT/'evaluation_registration.json',dict(source_sha256=src,inputs=pins,no_sheet=a3['no_sheet'],
        registration_sha256=io.sha(io.OUT/'registration.json'),fixture_truth_usage='Only archived optical synthesis or downstream scores; neither is a reader input.'))


def setup(stage):
    g,r=io.roots(stage);ev=io.read(io.OUT/'evaluation_registration.json')
    assert ev['registration_sha256']==io.sha(io.OUT/'registration.json')
    for n,h in ev['source_sha256'].items():
        io.checked(io.ROOT/n,h)
    weights=io.read(io.OUT/'fit.json')
    assert weights['registration_sha256']==ev['registration_sha256']
    for n,h in (r['frozen_sha256']|ev['inputs']).items():
        p=io.ROOT/n;g.allow.add(p);io.checked(p,h)
    models={};torch.set_num_threads(2)
    for v,e in weights['weights'].items():
        p=Path(e['file']);g.allow.add(p)
        state=torch.load(io.checked(p,e['sha256']),map_location='cpu',weights_only=True)
        assert state['epoch']==16 and state['view']==v and state['registration_sha256']==weights['registration_sha256']
        model=OutboardTrackerV1(v).eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
        model.load_state_dict(state['model']);models[v]=model
    return g,r,ev,models


def sensor(g,ep,f,v):
    prefix='' if v=='main' else 'hd_'
    with io.packet(g,ep,f) as a:
        rgb,z,intr=[a[prefix+k] for k in ('rgb','depth','intrinsics')]
    rgb,z,audit=sanitize(rgb,z)
    return dict(rgb=rgb,depth=z,intrinsics=intr),audit


def decoded(a,f):
    rgb,z,_=data.make_stream_rgbd(a['rgb'],a['depth'],a['intrinsics'],f['sigma_m'],f['rgbd_seed'])
    return rgb,z,a['intrinsics']


def tensors(rgb,z,intr):
    sl,k=data.native_crop(intr);zc=z[sl]
    x=tensor(data.image_channels(rgb[sl],zc))
    return x,torch.from_numpy(k)[None].cuda(),zc,k


@torch.inference_mode()
def predict(net,im,ref=None):
    x,K,z,k=tensors(*im)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p=net(x if ref is None else ref[0],x,K)
    if ref is None:
        ref=x,reader.reference(p,z,k)
        reading=reader.decide(ref[1][2],ref[1][2])
    else:
        reading=reader.measure(ref[1],p,z,k)
    return ref,reading


def spans(nodes0,nodes1,reading):
    def length(nodes,rows,pair):
        return 1000*np.linalg.norm(nodes[rows,pair[0]]-nodes[rows,pair[1]],axis=1)
    results={}
    for pair in reader.PAIRS:
        rows=list(reader.ROWS);a,b=[length(z,rows,pair) for z in (nodes0,nodes1)]
        results[str(pair)]=dict(rows=rows,reference_mm=a.tolist(),current_mm=b.tolist(),median_deficit_mm=float(np.median(a-b)))
    score=None
    if reading['pair'] is not None:
        rows,pair=reading['rows'],reading['pair']
        a,b=[length(z,rows,pair) for z in (nodes0,nodes1)]
        truth=float(np.median(a-b));score=dict(truth_deficit_mm=truth,truth_MAD_mm=float(np.median(abs(a-b-truth))),
            error_mm=reading['e_out_mm']-truth,ref_width_errors_mm=(reading['ref_mm']-a).tolist(),
            cur_width_errors_mm=(reading['cur_mm']-b).tolist(),rows=rows,pair=pair)
    return dict(selected=score,diagnostic_all_rows=results)


def m6(g,reg,models):
    old=io.read(io.HIST/'relax_and_views.json')['cases'];all_rows={}
    for c,fs in old.items():
        folder=io.M6/c;run=io.read(folder/'run.json');edges={}
        for n,s in run['review_sidecars'].items():
            with np.load(io.checked(folder/s['file'],s['sha256']),allow_pickle=False) as a:
                assert str(a['frame_sha256'])==run['captures'][n]['sha256'] and bool(a['closed'])
                edges[int(a['closures'])]=a['edges'].reshape(-1,3)
        cases={}
        for appearance in ('twin','erased'):
            rows=[];ref=None
            for f in fs['records']:
                if appearance=='twin':
                    rgb,z,k,audit=legacy.fixture(folder,run,f,edges[f['closures']])
                else:
                    with np.load(io.checked(folder/f['file'],f['sha256']),allow_pickle=False) as a:
                        rgb,raw,audit=sanitize(a['rgb'],a['depth'])
                        k=np.array([raw.shape[1],raw.shape[0],float(a['focal']),float(a['far'])])
                    _,z,_=data.make_stream_rgbd(rgb,raw,k,0.,0)
                assert not any(audit['after'].values())
                ref,reading=predict(models['hd'],(rgb,z,k),ref)
                rows.append(dict(tick=f['tick'],file=f['file'],frame_sha256=f['sha256'],palette=audit,reading=reading))
            cases[appearance]=rows
        all_rows[c]=cases
    p=io.OUT/'m6_optical.json';io.put(p,all_rows)
    all_rows=io.read(p);gates={}
    for c,appearances in all_rows.items():
        folder=io.M6/c;run=io.read(folder/'run.json')
        for appearance,rows in appearances.items():
            nodes0=None
            for f in rows:
                s=run['scoring_sidecars'][f['file'][:-4]]
                with np.load(io.checked(folder/s['file'],s['sha256']),allow_pickle=False) as a:
                    assert str(a['frame_sha256'])==f['frame_sha256'] and int(a['tick'])==f['tick'] and bool(a['closed'])
                    nodes=a['nodes_world'].reshape(14,24,3)
                if nodes0 is None:
                    assert f['tick']==1
                    nodes0=nodes
                f['score']=spans(nodes0,nodes,f['reading'])
            ref_ok=rows[0]['reading']['usable'];counts=Counter(x['reading']['action'] for x in rows[1:])
            rec=dict(reference_ok=ref_ok,n=len(rows)-1,actions=counts)
            if c=='relax_large':
                by={x['tick']:x['reading'] for x in rows};seq=[by[t] for t in (11,12,13,14)]
                rec.update(detected=sum(x['action']=='would_pull' for x in seq[:3]),opportunities=3,
                    monotone_to_band=all(x['usable'] for x in seq) and seq[-1]['action']=='in_band' and
                    all(a['e_out_mm']>b['e_out_mm'] for a,b in zip(seq,seq[1:])))
                rec['pass']=ref_ok and rec['detected']==3 and rec['monotone_to_band']
            else:
                rec['pass']=ref_ok and counts['in_band']+counts['overstretch_veto']==4
            gates.setdefault(appearance,{})[c]=rec
    io.put(io.OUT/'m6_screen.json',dict(cases=all_rows,gates=gates,optical_sha256=io.sha(p),primary='twin',
        scope='Independent material score after sealed sensor-only predictions. No material label, arm command or force estimate in reader.'))


def stats(x):
    return dict(n=len(x),**{f'p{i}':float(np.percentile(x,i)) if x else None for i in (10,50,90,95)})


def group(frames,refs):
    yes=[f for f in frames if f['reading']['usable']]
    abs_w=[abs(e) for f in yes for e in f['score']['selected']['cur_width_errors_mm']]
    abs_d=[abs(f['score']['selected']['error_mm']) for f in yes]
    nom=[f for f in frames if f['scenario']=='nominal']
    return dict(n=len(frames),ref_n=len(refs),established=sum(f['reading']['usable'] for f in refs),
        usable=len(yes),actions=Counter(f['reading']['action'] for f in frames),nominal_n=len(nom),
        nominal_usable=sum(f['reading']['usable'] for f in nom),nominal_false_pull=sum(f['reading']['action']=='would_pull' for f in nom),
        current_span_MAE_mm=float(np.mean(abs_w)) if abs_w else None,current_span_matched_rows=len(abs_w),
        deficit_MAE_mm=float(np.mean(abs_d)) if abs_d else None,
        e_out_mm=stats([f['reading']['e_out_mm'] for f in yes]),MAD_out_mm=stats([f['reading']['MAD_out_mm'] for f in yes]))


def hold(g,reg,models):
    rows=[];usable_ref={};fallback={}
    closed={(f['ep'],f['frame']):f['closed'] for f in io.read(io.HIST/'train_frames.json')['records'] if f['heldout']}
    for i in sorted(io.HOLD):
        ep=io.manifest(g,reg,i);fs=ep['frames'];ref_id=next(n for n,f in enumerate(fs) if f['name']==ep['reference_frame'])
        for v in ('main','hd'):
            ref=None
            for j,f in enumerate(fs[ref_id:]):
                a,audit=sensor(g,ep,f,v);ref,reading=predict(models[v],decoded(a,f),ref)
                if not j:
                    fallback.setdefault(v,(ref,i))
                    if reading['usable']:
                        usable_ref.setdefault(v,(ref,i))
                rows.append(dict(ep=i,view=v,frame=f['name'],is_ref=not j,closed=closed[i,f['name']],scenario=ep['episode']['scenario'],
                                 band=ep['episode']['guide_band_m'],reading=reading,palette=audit))
    p=io.OUT/'hold_optical.json';io.put(p,rows);rows=io.read(p)
    for i in sorted(io.HOLD):
        ep=io.manifest(g,reg,i);fs={f['name']:f for f in ep['frames']}
        nodes={}
        for f in [x for x in rows if x['ep']==i]:
            name=f['frame']
            if name not in nodes:
                with io.packet(g,ep,fs[name]) as a:
                    nodes[name]=a['label_nodes'].reshape(14,24,3)
            f['score']=spans(nodes[ep['reference_frame']],nodes[name],f['reading'])
    result={}
    for v in ('main','hd'):
        r=[f for f in rows if f['view']==v]
        def grouped(rr):
            return group([f for f in rr if not f['is_ref'] and f['closed']],[f for f in rr if f['is_ref']])
        result[v]=dict(all=grouped(r),bands={str(b):grouped([f for f in r if f['band']==b]) for b in (.0001,.0005,.0015,None)})
    io.put(io.OUT/'hold_screen.json',dict(summary=result,records=rows,optical_sha256=io.sha(p),
        scope='16 held-out trajectories; reference frames counted separately from loaded closed nonreference decisions. MAE on usable same-pair/same-row observations only.'))
    return {v:(*(usable_ref.get(v,fallback[v])),v in usable_ref) for v in fallback}


def controls(g,reg,ev,models,refs):
    neg=[];synth=[]
    for m in ev['no_sheet']:
        i=m['ep'];ep=io.manifest(g,reg,i);f=next(x for x in ep['frames'] if x['name']==m['frame'])
        assert not f['has_sheet']
        for v in ('main','hd'):
            a,_=sensor(g,ep,f,v);im=decoded(a,f);reference,source,valid=refs[v]
            _,selfread=predict(models[v],im);_,paired=predict(models[v],im,reference)
            neg.append(dict(**m,view=v,raw_seen_in_fit=(i in io.FIT and f['name']==ep['frames'][0]['name']),role='HOLD' if i in io.HOLD else 'FIT',
                            ref_ep=source,valid_ref=valid,standalone=selfread,paired=paired))
            if i==ev['no_sheet'][0]['ep']:
                for n,col,z0 in (('blank',[0,0,0],0.),('opaque',[78,78,78],.05),('pink',[172,94,110],.055)):
                    sim=np.full_like(im[0],col),np.full_like(im[1],z0),im[2]
                    _,ss=predict(models[v],sim);_,pp=predict(models[v],sim,reference)
                    synth.append(dict(view=v,case=n,standalone=ss,paired=pp,valid_ref=valid))
    assert len(neg)==62 and len(synth)==6
    refused=all(f[k]['e_out_mm'] is None for f in [*neg,*synth] for k in ('standalone','paired'))
    io.put(io.OUT/'controls.json',dict(real=neg,synthetic=synth,refused=refused,established_reference_available={v:z[2] for v,z in refs.items()},
        passed=refused and all(z[2] for z in refs.values())))


def main():
    g,reg,ev,models=setup('evaluate')
    m6(g,reg,models)
    refs=hold(g,reg,models);controls(g,reg,ev,models,refs)


if __name__=='__main__':
    if sys.argv[1:] == ['bind']:
        bind()
    else:
        main()
