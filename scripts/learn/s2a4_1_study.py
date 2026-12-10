"""Fixed-reader paired optical replay. Camera/world geometry is used only after predictions are sealed."""
from collections import Counter
from types import FunctionType, SimpleNamespace

import numpy as np
import torch

import s2a4_1_io as io
import s2a4_outboard_reader as strict
import s2a4_outboard_reader_v1_1 as reader
import s2a4_study as base


def bind(fn,**overrides):
    """Reuse a frozen replay kernel without modifying its module globals."""
    return FunctionType(fn.__code__,dict(fn.__globals__,**overrides),fn.__name__,fn.__defaults__,fn.__closure__)


predict=torch.inference_mode()(bind(base.predict.__wrapped__,reader=reader))


def endpoints(q,z,new,old):
    good=np.isfinite(new).all(2);past=np.isfinite(old).all(2)
    assert not np.any(past&~good) and new[past].tobytes()==old[past].tobytes()
    pts=[]
    for i,j in np.argwhere(good):
        x,y=np.rint(q[i,j]).astype(int);center=z[y,x]
        reason='retained' if past[i,j] else 'hole' if not np.isfinite(center) or center<=0 else 'centre_delta'
        pts.append(dict(row=reader.ROWS[i],col=reader.COLS[j],kind=reason,xyz_m=new[i,j].tolist()))
    return pts


@torch.inference_mode()
def observe(net,im,previous,expected):
    x,K,z,k=base.tensors(*im)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p=net(x if previous is None else previous[0],x,K)
    xy,visible,mask=reader.unpack(p)
    if previous is None:
        a=reader.reference(p,z,k);b=strict.reference(p,z,k)
        new,old=a[2],b[2];ref=(x,a,b)
    else:
        ref=previous
        xy,visible=reader.track(ref[1][0],xy,p['forward'][0].float().cpu().numpy(),p['backward'][0].float().cpu().numpy(),ref[1][1],visible)
        new=reader.lift(mask,z,xy,k,visible);old=strict.lift(mask,z,xy,k,visible)
    read=reader.decide(ref[1][2],new);prior=strict.decide(ref[2][2],old)
    assert prior==expected
    paired={}
    for pair in reader.PAIRS:
        i,j=map(reader.COLS.index,pair);lo,hi=(14,28) if pair==reader.PAIRS[0] else (8,18)
        a,b=[1000*np.linalg.norm(points[:,i]-points[:,j],axis=1) for points in (ref[1][2],new)]
        paired[str(pair)]=[reader.ROWS[n] for n in np.flatnonzero((a>=lo)&(a<=hi)&(b>=lo)&(b<=hi))]
    return ref,dict(reading=read,strict=prior,finite_anchors=endpoints(xy,z,new,old),legal_pair_rows=paired)


def m6(nets):
    old_cases=io.read(io.old.HIST/'relax_and_views.json')['cases'];old=io.read(io.old.OUT/'m6_optical.json')
    cases={}
    for c in ('relax_large','nominal'):
        folder=io.M6/c;run=io.read(folder/'run.json');edges={}
        for n,s in run['review_sidecars'].items():
            with np.load(io.checked(folder/s['file'],s['sha256']),allow_pickle=False) as a:
                assert str(a['frame_sha256'])==run['captures'][n]['sha256'] and bool(a['closed'])
                edges[int(a['closures'])]=a['edges'].reshape(-1,3)
        cases[c]={}
        for look in ('twin','erased'):
            ref=None;records=[]
            for f,past in zip(old_cases[c]['records'],old[c][look],strict=True):
                if look=='twin':
                    rgb,z,k,audit=base.legacy.fixture(folder,run,f,edges[f['closures']])
                else:
                    with np.load(io.checked(folder/f['file'],f['sha256']),allow_pickle=False) as a:
                        rgb,dep,audit=base.sanitize(a['rgb'],a['depth'])
                        k=np.array([dep.shape[1],dep.shape[0],float(a['focal']),float(a['far'])])
                    _,z,_=base.data.make_stream_rgbd(rgb,dep,k,0.,0)
                assert f['tick']==past['tick'] and audit==past['palette'] and not any(audit['after'].values())
                ref,res=observe(nets['hd'],(rgb,z,k),ref,past['reading'])
                records.append(dict(tick=f['tick'],frame=f['file'],sha256=f['sha256'],palette=audit,**res))
            cases[c][look]=records
    op=io.OUT/'m6_optical.json';io.put(op,cases);cases=io.read(op)
    gates={}
    for c,looks in cases.items():
        folder=io.M6/c;run=io.read(folder/'run.json')
        for look,fs in looks.items():
            ns=None
            for f in fs:
                sc=run['scoring_sidecars'][f['frame'][:-4]]
                with np.load(io.checked(folder/sc['file'],sc['sha256']),allow_pickle=False) as a:
                    assert str(a['frame_sha256'])==f['sha256'] and int(a['tick'])==f['tick'] and bool(a['closed'])
                    nodes=a['nodes_world'].reshape(14,24,3)
                if ns is None:
                    assert f['tick']==1
                    ns=nodes
                f['score']=base.spans(ns,nodes,f['reading'])
            counts=Counter(f['reading']['action'] for f in fs[1:])
            res=dict(ref=fs[0]['reading']['usable'],n=len(fs)-1,actions=counts)
            if c=='relax_large':
                seq=[next(f['reading'] for f in fs if f['tick']==t) for t in (11,12,13,14)]
                res.update(positive=sum(f['action']=='would_pull' for f in seq[:3]),
                    decline_to_band=all(f['usable'] for f in seq) and seq[-1]['action']=='in_band' and
                    all(a['e_out_mm']>b['e_out_mm'] for a,b in zip(seq,seq[1:])),
                    same_measurand=all(f['usable'] and f['pair']==seq[0]['pair'] and f['rows']==seq[0]['rows'] for f in seq))
                res['passed']=res['ref'] and res['positive']==3 and res['decline_to_band']
            else:
                res['passed']=res['ref'] and counts['in_band']+counts['overstretch_veto']==4
            gates.setdefault(look,{})[c]=res
    diag=io.read(io.old.OUT/'diag_ref_attrition.json')['summary']['M6']
    info={l:ds['combined']['localization_error_px_seen'] for l,ds in diag.items()}
    io.put(io.OUT/'m6_screen.json',dict(gates=gates,cases=cases,primary='twin',optical_sha256=io.sha(op),
        same_immutable_heads_reference_2d_px=info,diagnostic_sha256=io.sha(io.old.OUT/'diag_ref_attrition.json'),
        note='A fitted plane supplies axial depth; it cannot correct lateral material-station identity. Evidence of a localisation shift is not a causal test of image_grid.'))
    print('M6',gates,flush=True)


def anchor_map(f):
    return {(p['row'],p['col']):p for p in f['finite_anchors']}


def mae(values):
    vals=list(values)
    return dict(n=len(vals),MAE_mm=float(np.mean(np.abs(vals))) if vals else None)


def summarize(fs):
    ref=[f for f in fs if f['is_ref']];current=[f for f in fs if not f['is_ref']]
    yes=[f for f in current if f['reading']['usable']]
    overall=base.group(current,ref)
    overall['accuracy_by_frame_cohort']={}
    for label,group in [('previously_usable',[f for f in yes if f['strict']['usable']]),
                        ('newly_usable',[f for f in yes if not f['strict']['usable']])]:
        overall['accuracy_by_frame_cohort'][label]=dict(frames=len(group),
            current_span=mae(e for f in group for e in f['score']['selected']['cur_width_errors_mm']),
            frame_deficit=mae(f['score']['selected']['error_mm'] for f in group))
    cohorts={}
    for kind in ('hole','centre_delta','retained'):
        rows=[];perframe=[]
        for f in yes:
            select=[r for r in f['selected_rows'] if r['kind']==kind]
            rows+=select
            if select:
                perframe.append(float(np.median([r['pred_deficit_mm'] for r in select])-np.median([r['true_deficit_mm'] for r in select])))
        pts=[p for f in fs for p in f['finite_anchors'] if p['kind']==kind]
        cohorts[kind]=dict(current_span=mae(r['current_span_error_mm'] for r in rows),
            row_deficit=mae(r['pred_deficit_mm']-r['true_deficit_mm'] for r in rows),matched_subset_frame_deficit=mae(perframe),
            optical_endpoint_error_all_unique=mae(p['xyz_error_mm'] for p in pts),
            optical_endpoint_error_truth_visible=mae(p['xyz_error_mm'] for p in pts if p['truth_visible']))
    assert sum(group['current_span']['n'] for group in cohorts.values())==overall['current_span_matched_rows']
    overall['by_endpoint_restoration']=cohorts
    overall['ref_rate']=overall['established']/len(ref)
    overall['usable_rate']=len(yes)/len(current)
    return overall


def hold(g,r0,nets):
    orig=io.read(io.old.OUT/'hold_optical.json')
    fs=[];eligible={};fallback={}
    for i in sorted(io.old.HOLD):
        ep=io.old.manifest(g,r0,i);rows={r['name']:r for r in ep['frames']}
        for v,net in nets.items():
            ref=None
            for old in (f for f in orig if f['ep']==i and f['view']==v and (f['closed'] or f['is_ref'])):
                assert (ref is None)==old['is_ref'] and old['closed']
                name=old['frame'];f=rows[name];packet,audit=base.sensor(g,ep,f,v)
                assert audit==old['palette']
                ref,res=observe(net,base.decoded(packet,f),ref,old['reading'])
                if old['is_ref']:
                    assert name==ep['reference_frame']
                    entry=(ref[:2],i)
                    fallback.setdefault(v,entry)
                    if res['reading']['usable']:
                        eligible.setdefault(v,entry)
                fs.append(dict(ep=i,view=v,frame=name,is_ref=old['is_ref'],closed=old['closed'],sha256=f['sha256'],
                               band=old['band'],scenario=old['scenario'],palette=audit,**res))
    op=io.OUT/'hold_optical.json';io.put(op,fs);fs=io.read(op)
    for i in sorted(io.old.HOLD):
        ep=io.old.manifest(g,r0,i);rr={r['name']:r for r in ep['frames']}
        for v,prefix in (('main',''),('hd','hd_')):
            ref=None;ns=None
            for f in (f for f in fs if f['ep']==i and f['view']==v):
                with io.old.packet(g,ep,rr[f['frame']]) as a:
                    nodes=a['label_nodes'].reshape(14,24,3);cam=(nodes-a[prefix+'cam_t'])@a[prefix+'cam_R']
                    sl,k=base.data.native_crop(a[prefix+'intrinsics']);z=a[prefix+'depth'][sl]
                for (row,col),p in anchor_map(f).items():
                    xyz=cam[row,col];uv=k[2:]-k[:2]*xyz[:2]/xyz[2]
                    within=bool(xyz[2]>1e-5 and np.isfinite(uv).all() and (uv>=0).all() and (uv<=383).all())
                    x,y=np.rint(uv).astype(int) if within else (0,0)
                    p['truth_visible']=bool(within and np.isfinite(z[y,x]) and z[y,x]>0 and abs(z[y,x]-xyz[2])<.003)
                    p['xyz_error_mm']=float(1000*np.linalg.norm(p['xyz_m']-xyz))
                if f['is_ref']:
                    assert ref is None
                    ref=f;ns=nodes
                f['score']=base.spans(ns,nodes,f['reading']);f['selected_rows']=[]
                sc=f['score']['selected'];read=f['reading']
                if not f['is_ref'] and read['usable']:
                    rmap,cmap=anchor_map(ref),anchor_map(f)
                    for j,row in enumerate(read['rows']):
                        left,right=read['pair']
                        flags={m[row,c]['kind'] for m in (rmap,cmap) for c in (left,right)}
                        pred=read['ref_mm'][j]-read['cur_mm'][j]
                        tru=1000*(np.linalg.norm(ns[row,left]-ns[row,right])-np.linalg.norm(nodes[row,left]-nodes[row,right]))
                        f['selected_rows'].append(dict(row=row,kind='hole' if 'hole' in flags else 'centre_delta' if 'centre_delta' in flags else 'retained',
                            current_span_error_mm=sc['cur_width_errors_mm'][j],pred_deficit_mm=pred,true_deficit_mm=float(tru)))
    result={}
    for v in nets:
        rr=[f for f in fs if f['view']==v];s=summarize(rr);assert (s['ref_n'],s['n'],s['nominal_n'])==(16,80,46)
        result[v]=dict(all=s,bands={str(b):summarize([f for f in rr if f['band']==b]) for b in (.0001,.0005,.0015,None)},
            passed=s['established']>=14 and 10*s['usable']>=9*s['n'] and s['nominal_false_pull']==0)
        print('HOLD',v,'refs',s['established'],'usable',s['usable'],'false pulls',s['nominal_false_pull'],flush=True)
    io.put(io.OUT/'hold_screen.json',dict(summary=result,records=fs,optical_sha256=io.sha(op),
        counts='Per camera. Current means closed non-reference only. Rows in a usable frame use exactly the reader-selected pair and reference/current common row set. Each optical endpoint per exposure appears once in point metrics.'))
    return {v:(*(eligible.get(v,fallback[v])),v in eligible) for v in nets}


def main(g,reg):
    nets=io.models(reg)
    r0=io.read(io.old.OUT/'registration.json');ev=io.read(io.old.OUT/'evaluation_registration.json')
    m6(nets);refs=hold(g,r0,nets)
    facade=SimpleNamespace(OUT=io.OUT,manifest=io.old.manifest,HOLD=io.old.HOLD,FIT=io.old.FIT,put=io.put)
    controls=bind(base.controls,io=facade,predict=predict)
    controls(g,r0,ev,nets,refs)
