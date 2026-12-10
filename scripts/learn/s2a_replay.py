"""Read-only archived optics, followed by a separate offline geometry/residual join."""
from collections import Counter, defaultdict
import hashlib
import sys

import numpy as np
from scipy.ndimage import binary_dilation
import torch

import s2a_inventory as inv
import s2a_optics as optics
from s2a_timing import packet, setup, sheet, stats, tensor
import markerless_stage1_data as data
from detector_v4_1 import observations
from render_twin_unprinted import render_unprinted_twin
from stage1_dval_metrics_v1 import ambiguity, target

sys.path[:0]=[str(inv.ROOT/'scripts'/d) for d in ('analysis','vision')]
from check_sheet_observability import length, surface
from ruler_readout import inks


ROWS=(0,2,4,6,8,10)
VIEWS=('main','hd')
STREAMS=('rgbd','rgb_fk')


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def bands(x):
    return 'null' if x is None else str(x)


def domain(v,s):
    return f'{v}_stream_{s}'


def slim(z,radius):
    y=z['s_m']
    y=None if y is None else float(y)*1000
    interval=None if y is None else [y-radius*1000,y+radius*1000]
    return dict(s_mm=y,aperture=bool(z['aperture_supported']),reason=z['reason'],interval_mm=interval,
                target=target(None if interval is None else [x*.001 for x in interval],z['aperture_supported']))


def deficit(r):
    values={str(j):None if str(j) not in r['chord_deficit_m'] else r['chord_deficit_m'][str(j)]*1000 for j in ROWS}
    trip=[values[str(j)] for j in (6,8,10)]
    if None in trip:
        return dict(rows_mm=values,e_mm=None,mad_mm=None,action='missing')
    e=float(np.median(trip));mad=float(np.median(np.abs(np.array(trip)-e)))
    return dict(rows_mm=values,e_mm=e,mad_mm=mad,action='dispersion' if mad>.15 else
                'overstretch_veto' if e<-.12 else 'would_pull' if e>.12 else 'in_band')


def spans(nodes):
    assert nodes.shape==(14,24,3) and np.isfinite(nodes).all()
    return np.stack([np.linalg.norm(nodes[list(ROWS),a]-nodes[list(ROWS),b],axis=1)*1000
                     for a,b in ((9,14),(0,23))])


def score_spans(ref,nodes):
    cur=spans(nodes)
    return dict(inner_span_mm=cur[0].tolist(),outer_span_mm=cur[1].tolist(),
                inner_deficit_mm=(ref-cur)[0].tolist(),outer_deficit_mm=(ref-cur)[1].tolist())


def optical_read(models,v,s,rgb,z,k,ref):
    if s=='rgb_fk' and z is not None:
        raise ValueError('depth forbidden on monocular branch')
    return sheet(models.sheets[v],tensor(data.image_channels(rgb,z)),k,z,ref)


def window_summary(rows):
    def dist(y):
        return stats(y,(10,50,90,95,100))
    agg={}
    for key in sorted({r['metric'] for r in rows}):
        seq=[r for r in rows if r['metric']==key]
        by=defaultdict(list)
        for r in seq:
            by[r['ep']].append(abs(r['fused_error_mm']))
        agg[key]=dict(windows=len(seq),episodes=len(by),fused_abs_mm=dist([abs(r['fused_error_mm']) for r in seq]),
                      paired_single_abs_mm=dist([abs(r['single_error_mm']) for r in seq]),
                      signed_mm=dist([r['fused_error_mm'] for r in seq]),episode_max_abs_mm=dist([max(a) for a in by.values()]),
                      fullwidth_1mm_necessary_error_at_most_0p5=sum(abs(r['fused_error_mm'])<=.5 for r in seq))
    return agg


def train(reg,models,radii):
    all_frames=[]; groups=defaultdict(list);windows=[];opps=Counter()
    archive=inv.read(inv.BNET/'preflight_16ep_v4_1.json')['records']
    old={k:{(e['index'],x['frame']):x for e in es for x in e['frames']} for k,es in archive.items()}
    for meta in reg['cohort']:
        i=meta['id'];ep=inv.read(inv.ROOT/meta['manifest']);refs={};hist=[]
        start=next(j for j,x in enumerate(ep['frames']) if x['name']==meta['reference'])
        for j,row in enumerate(ep['frames'][start:]):
            name=row['name'];reads={};chords={}
            with packet(reg,i,name) as raw:
                for v in VIEWS:
                    # Keep branches isolated: only the stereo decoder sees depth.
                    for s in STREAMS:
                        select=optics.select(raw,v,s);crop,k=data.native_crop(select['intrinsics'])
                        rgb=select['rgb'];z=None
                        if s=='rgbd':
                            _,z,_=data.make_stream_rgbd(rgb,select['depth'],select['intrinsics'],row['sigma_m'],row['rgbd_seed'])
                            z=z[crop]
                        key=domain(v,s)
                        ref,out=optical_read(models,v,s,rgb[crop],z,k,refs.get(key))
                        if j==0:
                            refs[key]=ref
                        reads[key]=slim(out,radii[key])
                        if s=='rgbd':
                            chords[v]=deficit(out)
                        if meta['heldout']:
                            y=old[key][i,name]['s_m'];p=out['s_m']
                            assert (y is None)==(p is None) and (y is None or abs(y-p)<=1e-9)
                # Scoring only, after all sensor decisions: no label returned to either reader.
                truth=float(raw['label_cut_length'])*1000
                nodes=raw['label_nodes'];jaw=float(raw['label_jaw_rad']);pose=raw['label_tcp_M']
                cam=np.r_[raw['cam_R'].ravel(),raw['cam_t']]
                twin=np.r_[raw['hd_cam_R'].ravel(),raw['hd_cam_t']]
                if j==0:
                    assert truth==0
                    ref_truth=spans(nodes)
                frame=dict(ep=i,scenario=meta['scenario'],band=meta['band'],heldout=meta['heldout'],frame=name,
                           is_reference=j==0,closed=abs(jaw)<=1e-7,truth_mm=truth,reads=reads,
                           optical=chords,geometry=score_spans(ref_truth,nodes),same_twin_pose=bool(np.allclose(cam,twin,rtol=0,atol=1e-7)))
                all_frames.append(frame);hist.append((frame,pose,cam))
            for key,y in reads.items():
                if not frame['closed'] or truth<=0:
                    continue
                for n in (1,2,3):
                    tail=hist[-n:]
                    if len(tail)!=n or not all(a['closed'] and abs(a['truth_mm']-truth)<1e-9 for a,_,_ in tail):
                        continue
                    cat=f'{key}/last{n}'
                    opps[cat]+=1
                    vals=[a['reads'][key]['s_mm'] if a['reads'][key]['aperture'] else None for a,_,_ in tail]
                    if None not in vals:
                        windows.append(dict(ep=i,frame=name,metric=cat,band=meta['band'],heldout=meta['heldout'],
                            stationary=all(np.allclose(p,pose,atol=1e-7,rtol=0) for _,p,_ in tail),
                            changed_view=any(not np.allclose(z,cam,atol=1e-7,rtol=0) for _,_,z in tail),
                            single_error_mm=vals[-1]-truth,fused_error_mm=float(np.median(vals))-truth))
            if frame['closed'] and truth>0:
                for s in STREAMS:
                    cat='paired_resolution/'+s
                    opps[cat]+=1
                    vals=[reads[domain(v,s)]['s_mm'] if reads[domain(v,s)]['aperture'] else None for v in VIEWS]
                    if None not in vals:
                        windows.append(dict(ep=i,frame=name,metric=cat,band=meta['band'],heldout=meta['heldout'],
                            changed_view=not frame['same_twin_pose'],stationary=True,single_error_mm=vals[0]-truth,
                            fused_error_mm=float(np.median(vals))-truth))
            if frame['closed'] and j:
                for v,x in chords.items():
                    groups[f"{v}/{meta['scenario']}/{bands(meta['band'])}"].append(x['action'])
        print('unprinted replay',i,flush=True)
    inv.put(inv.OUT/'train_frames.json',dict(row_order=list(ROWS),units='mm',records=all_frames))
    inv.put(inv.OUT/'residuals.json',dict(scope='Finite observations; not a physical error floor, conformal calibration or a stop certificate.',
        eligible_windows=opps,summary=window_summary(windows),stationary=window_summary([w for w in windows if w['stationary']]),
        changed_camera=window_summary([w for w in windows if w['changed_view']]),
        heldout_only=window_summary([w for w in windows if w['heldout']]),windows=windows))
    inv.put(inv.OUT/'train_summary.json',dict(episodes=len(reg['cohort']),loaded_frames=len(all_frames),
        all_twin_extrinsics_equal=all(x['same_twin_pose'] for x in all_frames),closed_nonreference_actions={k:Counter(v) for k,v in groups.items()},
        g3={k:dict(issued=sum(f['reads'][k]['target'] for f in all_frames),
                   false=sum(f['reads'][k]['target'] and not 9<=f['truth_mm']<=10 for f in all_frames)) for k in radii}))


def redact(rgb,depth):
    ink=inks(rgb)>=0
    x=rgb.astype(float);r,g,b=np.moveaxis(rgb,2,0)
    markers=(r==0)&(b==0)&(g>=40)
    for col in ((0,255,255),(255,255,0),(255,0,255)):
        markers|=np.linalg.norm(x-col,axis=2)<60
    mask=binary_dilation(markers|ink,iterations=2)
    clean=rgb.copy();z=depth.copy();clean[mask]=0;z[mask]=0
    return clean,z,dict(ink_px=int(ink.sum()),marker_colour_px=int(markers.sum()),erased_px=int(mask.sum()))


def m6(reg,models,radii):
    cases={}
    for scenario in ('nominal','relax_large'):
        folder=inv.M6/scenario;run=inv.read(folder/'run.json')
        if scenario=='relax_large':
            assert all(x==dict(accepted=True,step_m=-.0015) for x in run['event']['arms'].values()) and len(run['event']['arms'])==2
        refs={}; loads={x['tick']:x for x in run['load']};edge_by_cl={};rows=[];pairs=[]
        for name,f in run['captures'].items():
            if not name.endswith('_review'):
                continue
            side=run['review_sidecars'][name]
            with np.load(inv.checked(folder/side['file'],side['sha256']),allow_pickle=False) as sf:
                assert str(sf['frame_sha256'])==f['sha256'] and int(sf['tick'])==f['tick'] and int(sf['closures'])==f['closures']
                edge_by_cl[f['closures']]=sf['edges'].reshape(-1,3)
        for name,f in run['captures'].items():
            tick=f['tick'];work=name.endswith('_work')
            if work and tick not in loads and tick!=1:
                continue
            assert f['closed'] and f['closures'] in edge_by_cl
            edges=edge_by_cl[f['closures']]
            with np.load(inv.checked(folder/f['file'],f['sha256']),allow_pickle=False) as raw:
                rgb=raw['rgb'];depth=raw['depth'];h,w=depth.shape
                intr=np.array([w,h,float(raw['focal']),float(raw['far'])])
                if work:
                    entry=run['scoring_sidecars'][name]
                    with np.load(inv.checked(folder/entry['file'],entry['sha256']),allow_pickle=False) as sf:
                        assert str(sf['frame_sha256'])==f['sha256'] and int(sf['tick'])==tick and bool(sf['closed'])
                        nodes=sf['nodes_world']
                    xyz=(nodes.reshape(-1,3)-raw['cam_t'])@raw['cam_R']
                    rgb=render_unprinted_twin(rgb,depth,intr,xyz,edges,0)
                clean,z,erase=redact(rgb,depth)
            _,decoded,_=data.make_stream_rgbd(clean,z,intr,0.,0)
            crop,k=data.native_crop(intr)
            tag='work' if work else 'review'
            ref,out=optical_read(models,'hd','rgbd',clean[crop],decoded[crop],k,refs.get(tag))
            if tag not in refs:
                assert f['closures']==0
                refs[tag]=ref
            # Truth span is a scorer operand only, not the historical optical proxy.
            if tick==1:
                truth_ref=spans(nodes)
            d=dict(tick=tick,name=name,tag=tag,closures=f['closures'],redaction=erase,source_sha256=f['sha256'],
                   reference_reason=ref[1][1],optical=deficit(out),slit=slim(out,radii['hd_stream_rgbd']),
                   structure_mm=length(edges)*1000,geometry=score_spans(truth_ref,nodes) if work else None,
                   old_printed_observer_mm=1000*loads[tick]['deficit_m'] if tick in loads else None)
            rows.append(d)
            if not work and f['closures']>0:
                a=next(t for t in reversed(rows[:-1]) if t['tag']=='work' and t['closures']==f['closures'])
                vals=[z['slit']['s_mm'] if z['slit']['aperture'] else None for z in (a,d)]
                pairs.append(dict(work_tick=a['tick'],review_tick=tick,truth_mm=d['structure_mm'],readings_mm=vals,
                    single_error_mm=None if vals[0] is None else vals[0]-d['structure_mm'],
                    fused_error_mm=None if None in vals else float(np.median(vals))-d['structure_mm']))
        s=[r for r in rows if r['tick'] in loads]
        cases[scenario]=dict(records=rows,actual_changed_view_pairs=pairs,sampled_work_actions=Counter(r['optical']['action'] for r in s),
            pre_recovery_event=next(r for r in s if r['tick']==11),historical_event=run['event'])
    inv.put(inv.OUT/'relax_and_views.json',dict(row_order=ROWS,cases=cases,
        scope='Work: offline procedural sheet twin plus marker/ink holes. Review: ink/marker-redacted only, not a native unprinted narrow reference. Scoring edges paired by closure count, not a sensor feature. No genuine unmarked large-relax deployment or multiview certificate.'))


def blank(models):
    out={}
    for v in VIEWS:
        w,h=(640,480) if v=='main' else (1280,960)
        intr=np.array([w,h,w*.715,.3]);rgb=np.zeros((h,w,3),'u1')
        prior=np.eye(4);prior[2,3]=.12
        for s in STREAMS:
            sensor=dict(rgb=rgb,intrinsics=intr)
            if s=='rgbd':
                sensor['depth']=np.zeros((h,w),'f4')
            else:
                sensor.update(sensor_fk_tcp_M=prior,sensor_fk_jaw_rad=0.,cam_R=np.eye(3),cam_t=np.zeros(3))
            x,k,far,kw=optics.prepare(sensor,dict(sigma_m=0.,rgbd_seed=0),s)
            if s=='rgb_fk':
                kw['sigma']=models.sigmas[domain(v,s)]['sigma_coord_px']
            t=tensor(x)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                obs=observations(models.tools[v](t))
            pose=models.reader.estimate(obs,k,far,**kw)
            z=kw['rgbd'][1][data.native_crop(intr)[0]] if s=='rgbd' else None
            _,tissue=sheet(models.sheets[v],t,k,z)
            state=optics.disposition((0,0,1,v),(0,0,1,v),pose,tissue)
            out[domain(v,s)]=dict(accepted_pose=pose['accepted'],pose_reason=pose['reason'],s_m=tissue['s_m'],
                tissue_reason=tissue['reason'],disposition=state,passed=not pose['accepted'] and tissue['s_m'] is None and state!='observable')
    return out


def g6(models,radii):
    fixture=inv.read(inv.ROOT/'validation/task/m5b_v19_frozen_label_ambiguity.json')
    meta=inv.read(inv.ARCH/'meta.json')
    intr=np.array([meta[p] for p in ('W','H','f','far')]);crop,k=data.native_crop(intr)
    refs={};cases=[]
    for tick in (7,16):
        with np.load(inv.ARCH/f'tick_{tick:03d}.npz',allow_pickle=False) as a:
            raw=a['rgb'];depth=a['depth'];xyz=(a['nodes'].reshape(-1,3)-a['cam_t'])@a['cam_R'];edges=a['tissue_alive']
        for ex in ([None] if tick==7 else [None,*fixture['examples']]):
            e=edges.copy()
            if ex:
                aa,bb=ex['restored_constraint']
                mask=(e[:,:2].min(1)==aa)&(e[:,:2].max(1)==bb)&(e[:,2]==0)
                assert mask.sum()==1
                e[mask,2]=1
            mm=1000*length(e)
            rgb=render_unprinted_twin(raw,depth,intr,xyz,e,0)
            _,z,_=data.make_stream_rgbd(rgb,depth,intr,0.,0)
            if tick==16:
                assert digest(surface(e))==fixture['material_row_and_face_sha256']
                assert abs(mm-1000*(ex['alternative_length_m'] if ex else fixture['measured_length_m']))<1e-9
                assert digest(rgb)=='cff82a4c4463884029fe56ea4648e677b2083119c9f63928a25da26894e4ab19'
                assert digest(z)=='0e758093501bdfe76f5507be3aabaf9e51b38a3deed1a25dbe7201dd057683dc'
            d={}
            for s in STREAMS:
                ref,res=optical_read(models,'main',s,rgb[crop],z[crop] if s=='rgbd' else None,k,refs.get(s))
                if tick==7:
                    refs[s]=ref
                else:
                    o=slim(res,radii[domain('main',s)]);it=o['interval_mm']
                    d[s]=dict(o,verdict=ambiguity(None if it is None else [x/1000 for x in it]))
            cases.append(dict(tick=tick,truth_mm=mm,rgb_sha256=digest(rgb),depth_sha256=digest(z),domains=d))
    return cases


def main():
    reg=inv.bind();models=setup()
    radii={k:v['slit']['calibration']['radius_m'] for k,v in inv.read(inv.BASE/'stage1_closeout_v1.json')['domains'].items()}
    controls=blank(models)
    inv.put(inv.OUT/'controls_g6.json',dict(blank=controls,all_blank_pass=all(z['passed'] for z in controls.values()),g6=g6(models,radii)))
    m6(reg,models,radii)
    train(reg,models,radii)


if __name__=='__main__':
    main()
