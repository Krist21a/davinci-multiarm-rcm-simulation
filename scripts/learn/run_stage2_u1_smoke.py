"""Four smoke trajectories only. Full-image visibility is measured BEFORE any crop."""
from collections import Counter
from pathlib import Path
import shutil

import numpy as np

import stage2_world_b_protocol_v1 as cfg

CAD=Path('F:/davinci_m5_learn/markerless_stage1_v1/s1_stage1_cad_v1.npz')
CAD_SHA='6b6a86a3f55d1d2761ed19c25b5b7f90d7887bb441c6a7788a2aa5dd21c8f031'


def crop_stats(xyz,depth,intr,tol,views,strict=False):
    w,h,f,far=intr;z=xyz[:,2]
    uv=np.array([w,h])/2-.5-f*xyz[:,:2]/np.where(z>0,z,1)[:,None]
    native=(z>0)&(z<far)&np.isfinite(uv).all(1)&(uv>=0).all(1)&(uv<=[w-1,h-1]).all(1)
    ix,iy=np.rint(np.where(native[:,None],uv,0)).astype(int).T;d=depth[iy,ix]
    error=abs(d-z);visible=native&(d>0)&np.isfinite(d)&(error<tol if strict else error<=tol)
    result={}
    for name,size,down in views:
        q=(uv[visible]+.5)/down-.5-(np.array([w,h])/down-size)/2
        margin=np.min(np.column_stack([q,size-1-q]),axis=1)
        result[name]=dict(total=len(z),on_sensor=int(native.sum()),visible=len(margin),inside=int((margin>=0).sum()),
                          min_margin_px=float(margin.min()) if len(margin) else None)
    return result


def audit(r,folder,cad,features):
    from s2a2_outer import colour_counts
    pin=cad['420179_hinge_Y'];side=np.array([f['side'] for f in features])
    points=np.stack([cad['420179_'+f['name'].split('_v')[0]+'_V'][int(f['name'].split('_v')[1])] for f in features])
    assert len(side)==32 and np.allclose(1000*(points+pin),[f['xyz_closed_yaw_mm'] for f in features],atol=1e-10,rtol=0)
    assert cad['420179_hinge_slope_m_per_rad']==0
    ref=None;rows=[];response=[];neg=Counter()
    for m in r.get('frames',[]):
        fp=folder/m['name'];assert cfg.sha(fp)==m['sha256'] and fp.stat().st_size==m['bytes']
        with np.load(fp,allow_pickle=False) as a:
            assert all(k in a for k in ('label_tcp_M','label_jaw_rad','label_nodes','label_tissue_alive','label_grip','label_yaw_M','sensor_fk_jaw_rad','sensor_fk_tcp_M'))
            n=a['label_nodes'];Y=a['label_yaw_M'];theta=side*float(a['label_jaw_rad'])/2
            c,s=np.cos(theta),np.sin(theta)
            jaw=(np.column_stack((c*points[:,0]-s*points[:,1],s*points[:,0]+c*points[:,1],points[:,2]))+pin)@Y[:3,:3].T+Y[:3,3]
            material=n[np.ix_([0,2,4,6,8,10],[1,9,14,22])].reshape(-1,3)
            if m['role']=='loaded_ref':
                assert ref is None;ref=n.copy()
            if r['case']=='relax_large' and m['role'] in ('loaded_ref','relax_hold'):
                gaps={}
                for l,k in ((1,22),(1,14),(9,22),(9,14)):
                    ds=[1000*np.linalg.norm(z[[4,6,8,10],l]-z[[4,6,8,10],k],axis=1) for z in (ref,n)]
                    delta=ds[0]-ds[1];med=float(np.median(delta))
                    gaps[f'{l},{k}']=dict(per_row_mm=delta.tolist(),median_mm=med,MAD_mm=float(np.median(abs(delta-med))))
                response.append(dict(name=m['name'],arms_m=m['travel_m'],gaps=gaps))
            ms={}
            for v,key,views in (('main','',[('384',384,1)]),('hd','hd_',[('384',384,1),('512',512,1),('half384',384,2)])):
                R,t,z,intr=[a[key+k] for k in ('cam_R','cam_t','depth','intrinsics')]
                counts=colour_counts(a[key+'rgb'])
                assert counts==m['palette'][key or 'main'] and set(m['green_layers'].values())=={0} and len(m['green_layers'])==3
                for k,val in counts.items():
                    neg[v+'_'+k]+=val
                ms[v]={k:crop_stats((pts-t)@R,z,intr,tol,views,strict) for k,pts,tol,strict in
                       [('material',material,.003,True),('jaw',jaw,.0005,False)]}
            rows.append(dict(frame=m['name'],view_class=m['view_class'],role=m['role'],cams=ms))
    return rows,response,dict(neg)


def aggregate(rows):
    result={}
    for f in rows:
        group=result.setdefault(f['view_class'],{})
        for cam,families in f['cams'].items():
            for family,variants in families.items():
                for crop,x in variants.items():
                    agg=group.setdefault(cam+'/'+family+'/'+crop,dict(frames=0,total=0,on_sensor=0,visible=0,inside=0,min_margin_px=None))
                    agg['frames']+=1
                    for k in ('total','on_sensor','visible','inside'):
                        agg[k]+=x[k]
                    if x['min_margin_px'] is not None:
                        prev=agg['min_margin_px'];agg['min_margin_px']=x['min_margin_px'] if prev is None else min(prev,x['min_margin_px'])
    for group in result.values():
        for x in group.values():
            x['fraction_visible_in_crop']=x['inside']/x['visible'] if x['visible'] else None
    return result


def main():
    cfg.locks()
    from stage2_world_b_capture import check,run
    p=cfg.read(cfg.PROTO);g=cfg.read(cfg.OUT/'g0_world_b.json');pre=cfg.read(cfg.OUT/'preflight.json')
    check(pre['protocol_sha256']==g['protocol_sha256']==cfg.sha(cfg.PROTO) and g['passed'] and g['port_free'],'G0 gate')
    check(all(cfg.sha(cfg.ROOT/n)==h for n,h in pre['study_sources'].items()),'G0 source drift')
    check(cfg.sha(CAD)==CAD_SHA,'jaw CAD drift');check(not cfg.STORE.exists(),'smoke root exists')
    cfg.put(cfg.OUT/'smoke_binding.json',dict(protocol_sha256=cfg.sha(cfg.PROTO),g0_sha256=cfg.sha(cfg.OUT/'g0_world_b.json'),
        source_sha256=cfg.sha(Path(__file__)),cad_sha256=CAD_SHA,features_sha256=cfg.sha(cfg.ROOT/cfg.FEAT),cases=p['smoke']))
    cfg.STORE.mkdir(exist_ok=False);episodes=[];frames=[];response=[];stats=[];all_colours=Counter()
    for j,(case,b,seed) in enumerate(zip(p['smoke']['cases'],p['smoke']['bands'],p['smoke']['seeds'],strict=True)):
        folder=cfg.STORE/f'ep{j}';folder.mkdir()
        r=run(case,b,False,False,24840+j,folder,seed);cfg.put(folder/'episode.json',r)
        with np.load(CAD,allow_pickle=False) as cad:
            rr,resp,colors=audit(r,folder,cad,cfg.read(cfg.ROOT/cfg.FEAT)['features'])
        frames.extend([dict(ep=j,**f) for f in rr]);response+=resp;all_colours.update(colors)
        f=r.get('frames',[]);roles=Counter(i['role'] for i in f);gates={}
        gates['closed_reviews']=r['completed'] and all(any(m['role']=='review_closed' and m['closed'] and m['at_entrance'] and m['closures']==i for m in f)
                and any(m['role'] in ('work_closed_entrance','relax_hold') and m['closed'] and m['at_entrance'] and m['closures']==i for m in f) for i in range(1,r['closures']+1))
        gates['palette']=bool(f) and not any(colors.values())
        gates['native_sensors']=bool(rr) and len(rr)==len(f)
        gates['three_green_hidden']=len(r.get('green',{}))==3 and all(x['layer_after']==0 and not x['after'][0]&x['render_bit'] and x['after'][2:]==x['before'][2:] for x in r['green'].values())
        if case=='relax_large':
            gates['relax_slew']=len(resp)==5 and all(np.allclose([m['arms_m'][arm][0]-.0002 for m in resp[1:]],[-.0015,-.0009,-.0003,0],atol=1e-12,rtol=0) for arm in ('psm1','psm3'))
        if case=='view_bias':
            gates['bias_corrections']=len({tuple(m['ecm_q']) for m in f if m['view_class']=='view_bias'})>=3
        if case=='occlusion_moving':
            ds=[pt['offset_m'] for pt in r.get('obstacle_positions',[])];gates['physical_motion']=len(set(ds))>=4 and max(map(abs,ds))<=.00120000000001 and np.all(np.abs(np.diff(ds))<=.00040000000001)
            gates['physical_motion']=bool(gates['physical_motion'])
        entry=dict(ep=j,case=case,guide_band_m=b,manifest_sha256=cfg.sha(folder/'episode.json'),archive=folder.as_posix(),gates=gates,
            completed=r['completed'],error=r['error'],closures=r.get('closures'),frames=len(f),steps=r.get('steps'),role_counts=roles,
            prefixes=sorted({m['prefix_mm'] for m in f}),wall_s=r['wall_s'],npz_bytes=sum(i['bytes'] for i in f),colours=colors,
            port_free=r['port_free'],simulator_exited=r['simulator_exited'],obstacle_positions=r.get('obstacle_positions'))
        episodes.append(entry);print(j,case,entry['completed'],len(f),entry['wall_s'],entry['error'],flush=True)
        check(entry['port_free'] and entry['simulator_exited'],'cleanup failed')
    complete=all(x['completed'] for x in episodes)
    disk=shutil.disk_usage(cfg.STORE);pred=300*sum(x['npz_bytes'] for x in episodes)/4 if complete else None
    cfg.put(cfg.OUT/'smoke_audit.json',dict(protocol_sha256=cfg.sha(cfg.PROTO),episodes=episodes,frames=frames,crops=aggregate(frames),
        relax_response=response,counts=dict(all_colours),passed=complete and all(all(e['gates'].values()) for e in episodes),
        performance=dict(complete=complete,free_bytes=disk.free,estimated_300_npz_bytes=pred,free_after_projection_bytes=disk.free-pred if complete else None,
            ideal_4_workers_wall_h=300/4*np.mean([x['wall_s'] for x in episodes])/3600 if complete else None,
            assumptions='Uniform episode mix and linear 4-worker speedup; excludes NPZ/CPU/graphics contention, other consumers, backups and future added shutters. Not a four-worker measurement.')))


if __name__=='__main__':
    main()
