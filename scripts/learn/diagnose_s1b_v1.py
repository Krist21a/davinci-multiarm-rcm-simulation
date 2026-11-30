"""Paired optical/geometry diagnosis on a deterministic, bounded D_train sample."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

import calibrate_conformal_stage1 as v1
import markerless_stage1_data as data
from markerless_stage1_supervision import ANCHORS, project, sheet_targets
from train_slit_lip_tracker import write

OUT = data.ROOT.parent/'s1b_diag_v1'


def distribution(xs):
    return dict(n=len(xs),p10_med_p90=np.percentile(xs,[10,50,90]).tolist() if xs else None)


def discontinuities(depth,far):
    d = np.where(np.isfinite(depth)&(depth>0)&(depth.astype(float)<=far),depth,0).astype(float)
    dx,dy = np.abs(np.diff(d,axis=1))>.003,np.abs(np.diff(d,axis=0))>.003
    m = np.zeros(d.shape,bool)
    m[:,:-1] |= dx
    m[:,1:] |= dx
    m[:-1] |= dy
    m[1:] |= dy
    return m


def chart_stats(mask,true):
    seeds = v1.seed_lattice(mask)
    fields = dict(row13_minus_row0_y_px=float((true[-1]-true[0])[:,1].mean()))
    if seeds is None:
        return fields
    # Nearest projection on the actual polyline, in material-row coordinates.
    locations = []
    for bank in range(2):
        verts = true[:,bank]
        edges = np.diff(verts,axis=0)
        u = seeds[:,bank,None,:]-verts[None,:-1]
        t = np.clip((u*edges).sum(-1)/np.maximum((edges**2).sum(-1),1e-12),0,1)
        i = np.linalg.norm(u-t[:,:,None]*edges,axis=-1).argmin(1)
        locations.append(i+t[np.arange(v1.N_ROWS),i])
    coords = np.array(locations).mean(0)
    fields.update(first_true_row=float(coords[0]),last_true_row=float(coords[-1]),
                  row_offset_mm=(np.arange(v1.N_ROWS)-coords).tolist(),
                  seed_direction_reversed=bool(coords[-1]<coords[0]))
    return fields


def pixel_stats(idx,raw,decoded,jump,far):
    a,b,j = raw[idx],decoded[idx],jump[idx]
    valid = np.isfinite(a)&(a>0)&(a.astype(float)<=far)
    return Counter(total=int(a.size),raw=int(valid.sum()),decoded=int((b>0).sum()),
                   lost_on_jump=int((valid&(b==0)&j).sum()))


@torch.inference_mode()
def main():
    all_eps = data.split_manifest('D_train')
    selected = []
    for g in (.0001,.0005,.0015,None):
        selected.extend([e for e in all_eps if e['guide_band_m']==g][:4])
    model,digest = v1.bind_model()
    OUT.mkdir(exist_ok=False)
    write(OUT/'registration.json',dict(split='D_train',indices=[e['index'] for e in selected],
          sampling='First four registered indices per stratum; all loaded-to-end exposures, including FAILED.',
          model_sha256=digest,data_sha256=data.AUDIT_SHA256,source_sha256=data.sha(__file__),
          chart='Compare both weak and v1-predicted reference masks to projected columns 9/14 at all 14 rows.',
          regions='Visible lip points only. Bank pixels at EDT >=2 from any native depth jump. '
                  'Aperture includes every weak positive pixel. Counts pooled per camera. No threshold tuning.'))
    stats,frames,errors,charts = {},{}, {}, []
    for view in data.VIEWS:
        prefix = 'hd_' if view=='hd' else ''
        regions = defaultdict(Counter)
        counts,err = Counter(),defaultdict(list)
        for ep in selected:
            refs = {}
            for row in ep['frames'][ep['reference']:]:
                with np.load(data.checked(ep['folder']/row['name'],row['sha256']),allow_pickle=False) as a:
                    rgb,z,k,_ = data.sensor_crop(a,row,view,'stream_rgbd')
                    intr = a[prefix+'intrinsics']
                    crop,_ = data.native_crop(intr)
                    raw = a[prefix+'depth']
                    jump = discontinuities(raw,intr[3])[crop]
                    clean = raw[crop]
                    targets = sheet_targets(a,prefix)
                    mask = targets['mask']
                    if (mask==1).any():
                        counts['weak_aperture_frames'] += 1
                        dist = ndimage.distance_transform_edt(~jump)
                        for key,id_ in (('bank_l',2),('bank_r',3),('aperture',1)):
                            region = mask==id_
                            if id_!=1:
                                region &= dist>=2
                            regions[key].update(pixel_stats(region,clean,z,jump,intr[3]))
                        gap_depth = z[mask==1]
                        counts['aperture_completely_erased'] += int(not gap_depth.any())
                        for j in range(2):
                            if targets['point_ok'][j]:
                                x,y = targets['points'][j].round().astype(int)
                                regions[f'lip_{j}'].update(pixel_stats((y,x),clean,z,jump,intr[3]))
                        if targets['point_ok'][:2].all():
                            xy = targets['points'][:2].round().astype(int)
                            zz = z[xy[:,1],xy[:,0]]
                            counts['both_lips_labelled'] += 1
                            counts['at_least_one_labelled_lip_erased'] += int(not zz.all())
                            counts['oracle_single_point_depth_pass'] += int(zz.all() and np.any(gap_depth>max(zz)+.002))
                            meds = []
                            yy,xx = np.ogrid[:data.SIZE,:data.SIZE]
                            for (x,y),j in zip(xy,(2,3)):
                                sel = (mask==j)&(dist>=2)&(z>0)&((xx-x)**2+(yy-y)**2<=36)
                                if sel.sum()>=3:
                                    meds.append(np.median(z[sel]))
                            counts['oracle_local_bank_depth_pass'] += int(len(meds)==2 and np.any(gap_depth>max(meds)+.002))
                    for stream in data.STREAMS:
                        depth = z if stream=='stream_rgbd' else None
                        x = torch.from_numpy(data.image_channels(rgb,depth))[None].cuda()
                        K = torch.from_numpy(k)[None].cuda()
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            if stream not in refs:
                                pred = model(x,x,K)
                                ref_mask = pred['mask'][0].argmax(0).cpu().numpy()
                                refs[stream] = (x,ref_mask,depth)
                                nodes = a['label_nodes'].reshape(-1,3)[ANCHORS]
                                uv = project((nodes-a[prefix+'cam_t'])@a[prefix+'cam_R'],k).reshape(14,2,2)
                                charts.append(dict(index=ep['index'],view=view,stream=stream,
                                                   weak=chart_stats(mask,uv),predicted=chart_stats(ref_mask,uv)))
                            else:
                                pred = model(refs[stream][0],x,K)
                        _,m,d = refs[stream]
                        result = v1.measure(m,pred,d,depth,k)
                        if result['s_m'] is not None:
                            err[stream].append(float(1000*(result['s_m']-a['label_cut_length'])))
                        counts[stream+':'+(result['reason'] or 'estimate')] += 1
        stats[view] = {r:dict(c,raw_fraction=c['raw']/c['total'] if c['total'] else None,
                              decoded_fraction=c['decoded']/c['total'] if c['total'] else None)
                       for r,c in regions.items()}
        frames[view] = dict(counts)
        errors[view] = {s:distribution(err[s]) for s in data.STREAMS}
    write(OUT/'diagnostic.json',dict(registration_sha256=data.sha(OUT/'registration.json'),
          pixels=stats,frames=frames,v1_signed_length_error_mm=errors,reference_charts=charts))
    print(json.dumps(dict(pixels=stats,frames=frames,error_mm=errors),indent=2))


if __name__=='__main__':
    main()
