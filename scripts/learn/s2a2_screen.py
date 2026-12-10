"""Paired positive/negative screens. Geometry is never an observer argument."""
from collections import Counter

import numpy as np

import markerless_stage1_data as data
import s2a2_io as io
import s2a2_outer as proxy
from render_twin_unprinted import render_unprinted_twin
from s2a_replay import digest


def fixture(folder,run,expected,edges):
    """Archive sensor generation only; no truth, masks or reference locations cross this boundary."""
    name=expected['file'][:-4]
    side=run['scoring_sidecars'][name];frame=run['captures'][name]
    with np.load(io.checked(folder/side['file'],side['sha256']),allow_pickle=False) as sc:
        assert str(sc['frame_sha256'])==frame['sha256'] and int(sc['tick'])==frame['tick'] and bool(sc['closed'])
        nodes=sc['nodes_world']
    with np.load(io.checked(folder/frame['file'],frame['sha256']),allow_pickle=False) as a:
        rgb=a['rgb'];depth=a['depth'];h,w=depth.shape
        intr=np.array([w,h,float(a['focal']),float(a['far'])])
        twin=render_unprinted_twin(rgb,depth,intr,(nodes.reshape(-1,3)-a['cam_t'])@a['cam_R'],edges,0)
    im,raw,audit=proxy.sanitize(twin,depth)
    _,z,_=data.make_stream_rgbd(im,raw,intr,0.,0)
    assert digest(im)==expected['twin_sha256'] and digest(z)==expected['decoded_z_sha256']
    return im,z,intr,audit


def discrepancy(observation,geom):
    result={}
    for part in ('outer','inner'):
        arr=geom[part+'_deficit_mm'];e=observation['e_out_mm']
        trio=float(np.median(arr[3:]));six=float(np.median(arr))
        result[part]=dict(physical_rows_0_2_4_6_8_10_mm=arr,median_last3_mm=trio,median_six_mm=six,
                          e_minus_last3_mm=e-trio if e is not None else None,e_minus_six_mm=e-six if e is not None else None)
    return result


def m6():
    old=io.read(io.old.OUT/'relax_and_views.json')['cases'];out={}
    for c in ('nominal','relax_large'):
        folder=io.old.M6/c;run=io.read(folder/'run.json')
        edges={}
        for n,s in run['review_sidecars'].items():
            with np.load(io.checked(folder/s['file'],s['sha256']),allow_pickle=False) as f:
                assert str(f['frame_sha256'])==run['captures'][n]['sha256'] and bool(f['closed'])
                edges[int(f['closures'])]=f['edges'].reshape(-1,3)
        ref=None;rows=[]
        for old_frame in old[c]['records']:
            im,z,intr,audit=fixture(folder,run,old_frame,edges[old_frame['closures']])
            cur=proxy.observe(im,z,intr,ref)
            if ref is None:
                assert old_frame['tick']==1
                ref=cur
            reading=proxy.compare(ref,cur)
            rows.append(dict(tick=old_frame['tick'],raw_sha256=old_frame['sha256'],sensor_rgb_sha256=digest(im),
                             sensor_z_sha256=digest(z),palette=audit,contour=cur,reading=reading,
                             score=discrepancy(reading,old_frame['geometry'])))
        out[c]=rows
    perturb={f['tick']:f['reading'] for f in out['relax_large']}
    steps=[perturb[t] for t in (11,12,13,14)]
    complete=all(x['usable'] for x in steps)
    gates=dict(nominal_all_in_band=all(f['reading']['action']=='in_band' for f in out['nominal'][1:]),
               stress_requests=sum(x['action']=='would_pull' for x in steps[:3]),stress_opportunities=3,
               recovery_strict_fall_to_band=complete and all(a['e_out_mm']>b['e_out_mm'] for a,b in zip(steps,steps[1:])) and steps[-1]['action']=='in_band')
    return dict(cases=out,gates=gates,passed=gates['nominal_all_in_band'] and gates['stress_requests']==3 and gates['recovery_strict_fall_to_band'])


def optical_packet(reg,i,name,view,rec):
    p='' if view=='main' else 'hd_'
    with io.capture(reg,i,name) as a:
        # NPZ fields are opened individually. No nodes, jaw, joint state, cut length or pose.
        rgb=a[p+'rgb'];raw=a[p+'depth'];intr=a[p+'intrinsics']
    rgb,raw,audit=proxy.sanitize(rgb,raw)
    _,z,_=data.make_stream_rgbd(rgb,raw,intr,rec['sigma_m'],rec['rgbd_seed'])
    return rgb,z,intr,audit


def synthetic(v):
    w,h=(640,480) if v=='main' else (1280,960)
    s=w//640;intr=np.array([w,h,500.*s,1.])
    im=np.full((h,w,3),[50,60,68],np.uint8);z=np.full((h,w),.15,'f4')
    im[210*s:270*s,260*s:380*s]=[172,77,96];z[210*s:270*s,260*s:380*s]=.1
    ref=proxy.observe(im,z,intr)
    if ref['reason']:
        raise ValueError('negative control lacks a valid optical reference')
    negatives={}
    for label,colour,depth in (('blank',(0,0,0),0.),('opaque',(75,78,80),.06),('pink_full_occluder',(172,77,96),.06)):
        im[:]=colour;z[:]=depth
        cur=proxy.observe(im,z,intr,ref)
        negatives[label]=dict(reason=cur['reason'],**proxy.compare(ref,cur))
    return ref,negatives


def quant(rows):
    a=np.asarray(rows,float)
    return dict(n=len(a),**{f'p{n}':float(np.percentile(a,n)) if len(a) else None for n in (10,50,90,95)})


def aggregate(rows):
    counts=Counter(f['reading']['action'] for f in rows)
    return dict(n=len(rows),complete=sum(f['reading']['e_out_mm'] is not None for f in rows),
        usable=sum(f['reading']['usable'] for f in rows),would_pull=counts['would_pull'],actions=counts,
        e_out_mm=quant([f['reading']['e_out_mm'] for f in rows if f['reading']['e_out_mm'] is not None]),
        MAD_out_mm=quant([f['reading']['mad_out_mm'] for f in rows if f['reading']['mad_out_mm'] is not None]))


def train(reg):
    geom={(f['ep'],f['frame']):f['geometry'] for f in io.read(io.old.OUT/'train_frames.json')['records']}
    obs=[];background=[];negatives={};syn={}
    for v in ('main','hd'):
        syn[v],negatives[v]=synthetic(v)
    for m in reg['cohort']:
        i=m['id'];ep=io.read(io.old.ROOT/m['manifest']);lookup={a['name']:a for a in ep['frames']}
        for v in ('main','hd'):
            rows=[x for x in reg['screen_pairs'] if x['ep']==i]
            if rows:
                name=m['reference'];rgb,z,intr,audit=optical_packet(reg,i,name,v,lookup[name])
                ref=proxy.observe(rgb,z,intr)
                for x in rows:
                    name=x['frame'];rgb,z,intr,chk=optical_packet(reg,i,name,v,lookup[name])
                    cur=proxy.observe(rgb,z,intr,ref);reading=proxy.compare(ref,cur)
                    obs.append(dict(**x,view=v,palette=chk,reference_palette=audit,reference=ref,current=cur,
                                    reading=reading,score=discrepancy(reading,geom[i,name])))
            for x in reg['no_sheet']:
                if x['ep']!=i:
                    continue
                name=x['frame'];rgb,z,intr,chk=optical_packet(reg,i,name,v,lookup[name])
                # Synthetic geometry is reprojected with the *actual* intrinsics, never a known-bad reference.
                w,h=map(int,intr[:2]);s=w//640
                refim=np.full((h,w,3),[50,60,68],np.uint8);refz=np.full((h,w),.15,'f4')
                refim[210*s:270*s,260*s:380*s]=[172,77,96];refz[210*s:270*s,260*s:380*s]=.1
                ref=proxy.observe(refim,refz,intr)
                assert ref['reason'] is None
                uncued=proxy.observe(rgb,z,intr)
                current=proxy.observe(rgb,z,intr,ref)
                background.append(dict(**x,view=v,palette=chk,standalone_reason=uncued['reason'],current_reason=current['reason'],
                                       reading=proxy.compare(ref,current)))
    summary={v:dict(all=aggregate([x for x in obs if x['view']==v]),
        bands={str(b):aggregate([x for x in obs if x['view']==v and x['band']==b]) for b in (.0001,.0005,.0015,None)}) for v in ('main','hd')}
    assert len(obs)==166 and all(x['all']['n']==83 for x in summary.values())
    controls=all(x['reading']['e_out_mm'] is None and x['standalone_reason'] is not None for x in background)
    controls&=all(z['e_out_mm'] is None for d in negatives.values() for z in d.values())
    return dict(records=obs,summary=summary,passed=all(x['all']['usable']>=.9*83 and x['all']['would_pull']==0 for x in summary.values()),
                negatives=dict(synthetic=negatives,no_sheet=background,passed=controls))


if __name__=='__main__':
    reg=io.start('screen')
    io.put(io.OUT/'m6_screen.json',m6())
    io.put(io.OUT/'train_screen.json',train(reg))
