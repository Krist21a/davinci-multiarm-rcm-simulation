"""Descriptive current-frame measurements, with no change to the frozen reader or its decisions."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
import torch

import markerless_stage1_data as data
import s1b_reader_v4_1 as reader
from render_twin_unprinted import render_unprinted_twin
from slit_lip_track_net_v4 import STATIONS_V4, TrackerV4

HERE = Path(__file__).resolve().parent
BASE = data.ROOT.parent
DEV = BASE/'s1b_dev_v4'
DEST = DEV/'diag_current_frame_fold_v4_1.json'
ARCH = data.REPO/'validation/perception/frames/m5b_v1_9_1_marked_truth'
STORE = Path('F:/davinci_m5_learn/markerless_stage1_v1')
HOLD = (0,1,2,3,4,5,6,7,8,10,12,13,14,15,16,18)
ROWS = np.asarray(STATIONS_V4)
GROUPS = ('normal','large_under','large_over','middle','all_large_absolute')
PINS = {
    DEV/'s1b_tracker_v4_main.pt':'763796f499a71ed27612b6932475d8f189cc4abda5886a4782029eda69db687c',
    DEV/'s1b_tracker_v4_hd.pt':'712239ba2f029ffc6b6b45da65399e178f49283487a1161a81a867513666470e',
    DEV/'preflight_16ep_v4_1.json':'11eaa8bf61d13b69d60493da07ad5948083a317fc6375535d10f4720304bfdfb',
    BASE/'s1_diag_v2/registration.json':'3ea06f2b8a65bb4d10b7740bbfbafed2672b646f12f12ec7c9d21cfe35b4afff',
    HERE/'s1b_reader_v4_1.py':'6816c21e3e43801cbf6ed51b8e434f8cbe40a8aa149005aba0755bfc6046dc68',
    HERE/'s1b_planes_v4.py':'a1bee40059331145fe631e06cf052c29f546ef20ae86fc8f40c31bcbb7a05de0',
    HERE/'slit_lip_track_net_v4.py':'8d7802029a627d326ac7c5e86f76dee8bf7360fd7c2fd9a113f10f96a1e13a52',
    HERE/'markerless_stage1_data.py':'04ac62cf2dc72491c6a692f0d80b2e856e60063c8611dd34f6af3e672127e22b',
    HERE/'render_twin_unprinted.py':'c9353d12cde320f1338193ea071230551f90077598eb4eb83f4a1db0f915dc3f',
    ARCH/'meta.json':'f5087158bfb5ad02ae4bbb348ee7fc8a52015122c20ed6c4d0fa04da87c432ec',
    ARCH/'tick_007.npz':'5d799987968b7317566d46b0abfc52fc72bcb5c21b5df5e1851ba6afa91f831b',
    ARCH/'tick_016.npz':'7f4b5c27f92dfac906e1dff7b0362865b6b73a6c54a7d9d056a2edd59bd96e15'}
TRAIN_REG = 'dd40f03b33f2dbded91381fc5ed4b71509be2bbd4bf9c925bc3f4600b9df4276'
MANIFESTS = 'e633d358a9b25d5eda07d5410b225ae7e1893a85757f26e510bcbcc21cf5ee58'
SPEC = dict(scope='Every frame, both views/streams. Compare frozen decisions to pinned D_train preflight. '
    'Only finite predictions on structurally cut frames enter group distributions. No training, '
    'calibration, counterfactual replication, or proposed gate. G6 is one optical pair per Main stream.',
    grouping='Signed error = estimate - truth. normal: abs(error)<=1mm; large_under: error<-1.5mm; '
    'large_over: error>1.5mm; middle: remainder. all_large_absolute combines the two large groups. '
    'Truth is joined only after feature extraction, never passed to the observer or inference.',
    stations='Actual forward-flow dst and robust cur3 from the frozen measure() call. 2D requires reader keep '
    '(both banks, reference visibility, in bounds, cycle<=1.5px); 3D requires both finite bank points. '
    'Main axis = normalized current midpoint row0->row10, unavailable if either unsupported, no fallback. '
    'Each signed projection is the dot product in native pixels; negative = reverse, |projection|<1 native '
    'pixel = subpixel axial collapse (descriptive, not a rejection). Ref uses its own 0->10 axis. '
    '3D pitch = distance between paired bank midpoints / row span, in mm/row. Ratio=current/reference. '
    'Uncorroborated but in-bounds flow projections are retained separately, never substituted in the '
    'primary distributions. Apex segment uses the actual selected station_pair, including bridged/extrapolated cases. First '
    'fully distal segment starts at the first nominal row strictly beyond the estimate, never skips a row.',
    chord='Reference bilateral chord minus current bilateral chord in mm. Distal criterion is strict '
    'row > s_hat_mm+1, no rounding; no eligible/valid distal station is null, not zero.',
    regions='All coordinates are native pixels, no HD scaling. Line: rounded unique 8-connected pixels from '
    'DSNT apex to next nominal station midpoint with row>s_hat_mm; absent if that station lacks 2D support '
    'or beyond row10. Annulus: forward half of 2<=distance<=6 px around apex, dot(delta,0->10 axis)>0. '
    'Class 1 is all aperture pixels; separately count class 1 not in the nearest apex aperture component '
    '(4-connected, using the same >=2 pixel support and 3.5*f/457.2 radius). Class 5=intact,4=instrument.',
    depth='Decoded RGB-D only. Hole = invalid/zero. Jump = |delta z|>3mm on valid neighboring samples '
    '(registered sensor discontinuity magnitude); ordered 8-neighbors on line, 4-neighbors in annulus. '
    'Secondary jump: both endpoints >=2px from apex, forward along axis, not in its aperture component. '
    'No measurable neighbor pair => jump status null, not false. Hole transitions are not jumps. '
    'No physical depth or chord imputed in RGB+FK; raw geometry only renders archived unprinted optics.',
    statistics='Within-domain empirical p10/p50/p90 across frames for each scalar; counts include missing '
    'observations, episode IDs and positive-event denominators. Not independent-trajectory validation. '
    'Comparisons are descriptive, no threshold scan, no guard or control decision.')


class Boundary:
    def __init__(self,manifests):
        self.allow = set(PINS)|set(manifests)

    def __call__(self,event,args):
        if event not in ('open','os.scandir','os.listdir','os.mkdir') or not isinstance(args[0],(str,bytes)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if any('h1_holdout' in x.lower() or x.lower() in ('d_cal','d_val') for x in p.parts):
            raise PermissionError('forbidden split')
        if not (p.is_relative_to(data.REPO/'validation') or p.is_relative_to(STORE)):
            return
        writing = event=='os.mkdir' or event=='open' and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
        if event!='open' or (p!=DEST if writing else p not in self.allow):
            raise PermissionError(f'not in diagnostic allowlist: {p}')


def clean(x):
    if isinstance(x,(np.ndarray,list,tuple)):
        return [clean(v) for v in x]
    if isinstance(x,dict):
        return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(np.bool_,np.integer)):
        return x.item()
    if isinstance(x,(float,np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def distribution(xs):
    x = [float(v) for v in xs if v is not None]
    q = np.percentile(x,[10,50,90]).tolist() if x else [None]*3
    return dict(n=len(x),missing=len(xs)-len(x),p10=q[0],p50=q[1],p90=q[2])


def group(error_m):
    if abs(error_m)<=.001:
        return 'normal'
    return 'large_under' if error_m<-.0015 else 'large_over' if error_m>.0015 else 'middle'


def unit(v):
    norm = np.linalg.norm(v)
    return v/norm if np.isfinite(norm) and norm>0 else None


def axis(points,ok):
    return unit(points[-1]-points[0]) if ok[0] and ok[-1] else None


def segment(i,j,centres,refs,keep,paired,cur3,ref3,direction,refdir):
    span = int(ROWS[j]-ROWS[i])
    seen = keep[i] and keep[j]
    vec = centres[j]-centres[i] if seen else None
    proj = float(vec@direction) if vec is not None and direction is not None else None
    refproj = float((refs[j]-refs[i])@refdir) if paired[i] and paired[j] and refdir is not None else None
    def pitch(x):
        if x is None or not np.isfinite(x[[i,j]]).all():
            return None
        return 1000*np.linalg.norm(x[j].mean(0)-x[i].mean(0))/span
    cur,ref = pitch(cur3),pitch(ref3)
    return dict(axial_px=proj,reverse=proj<0 if proj is not None else None,
        subpixel_collapse=abs(proj)<1 if proj is not None else None,span_px=np.linalg.norm(vec) if seen else None,
        ref_axial_px=refproj,axial_ratio=proj/refproj if proj is not None and refproj and refproj>0 else None,
        pitch_mm_row=cur,ref_pitch_mm_row=ref,compression=cur/ref if cur is not None and ref and ref>0 else None)


def line_pixels(p,q):
    n = int(np.ceil(np.max(np.abs(q-p))*4))+1
    pts = np.rint(np.linspace(p,q,max(n,2))).astype(int)
    return pts[np.r_[True,(np.diff(pts,axis=0)!=0).any(1)]]


def forward_annulus(p,direction,shape):
    if direction is None:
        return None
    y,x = np.mgrid[max(0,int(p[1])-6):min(shape[0],int(p[1])+8),max(0,int(p[0])-6):min(shape[1],int(p[0])+8)]
    pts = np.column_stack((x.ravel(),y.ravel()))
    d = pts-p
    r2 = (d*d).sum(1)
    return pts[(r2>=4)&(r2<=36)&(d@direction>0)]


def local_regions(mask,z,apex,direction,centres,keep,hat,k):
    cc,n = ndimage.label(mask==1)
    sizes = np.bincount(cc.ravel(),minlength=n+1)
    sizes[0] = 0
    near = reader.optical.offsets(sizes[cc]>=2,apex,3.5*float(k[0])/457.2)
    if not len(near):
        raise ValueError('finite readout without apex support')
    px,py = near[np.argmin(((near-apex)**2).sum(1))]
    anchor = cc[py,px]
    ids = np.flatnonzero(ROWS>hat)
    nxt = int(ids[0]) if len(ids) else None
    line = line_pixels(apex,centres[nxt]) if nxt is not None and keep[nxt] else None
    ring = forward_annulus(apex,direction,mask.shape)
    def observe(pts,ordered):
        if pts is None or not len(pts):
            return None
        x,y = pts.T
        labels = mask[y,x]
        counts = np.bincount(labels,minlength=6)
        ret = dict(n_pixels=len(pts),class_counts=counts,class_fractions=counts/len(pts),
                   separate_aperture_fraction=np.mean((labels==1)&(cc[y,x]!=anchor)),depth=None)
        if z is None:
            return ret
        d = z[y,x]
        good = np.isfinite(d)&(d>0)
        far_from_apex = (((pts-apex)**2).sum(1)>=4)&(cc[y,x]!=anchor)
        far_from_apex &= ((pts-apex)@direction>0) if direction is not None else False
        if ordered:
            edges = [(i,i+1) for i in range(len(pts)-1)]
        else:
            idx = {tuple(p):i for i,p in enumerate(pts)}
            edges = [(i,idx[q]) for i,(px,py) in enumerate(pts) for q in ((px+1,py),(px,py+1)) if q in idx]
        def jumps(edges):
            vals = [abs(float(d[i])-float(d[j]))*1000 for i,j in edges if good[i] and good[j]]
            return dict(valid_pairs=len(vals),jumps_gt3mm=sum(v>3 for v in vals),
                        any_jump=any(v>3 for v in vals) if vals else None,max_step_mm=max(vals,default=None))
        distal_holes = ~good[far_from_apex]
        ret['depth'] = dict(valid_pixels=int(good.sum()),holes=int((~good).sum()),hole_fraction=np.mean(~good),
            any_hole=bool((~good).any()),valid_z_median_mm=np.median(d[good])*1000 if good.any() else None,
            distal_off_primary_pixels=int(far_from_apex.sum()),distal_off_primary_hole_fraction=
            np.mean(distal_holes) if len(distal_holes) else None,distal_off_primary_any_hole=
            bool(distal_holes.any()) if len(distal_holes) else None,
            all_edges=jumps(edges),distal_off_primary_edges=jumps([(i,j) for i,j in edges if far_from_apex[i] and far_from_apex[j]]))
        return ret
    return dict(next_nominal_row=None if nxt is None else int(ROWS[nxt]),
                line=observe(line,True),annulus=observe(ring,False))


def measure_optics(model,reference,rgb,z,k,offset):
    x = torch.from_numpy(data.image_channels(rgb,z))[None].cuda().contiguous(memory_format=torch.channels_last)
    ref = x if reference is None else reference[0]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred = model.predict_full(ref,x,torch.from_numpy(k)[None].cuda())
    if reference is None:
        reference = ref,reader.seed_chart(pred,pred['mask'][0].argmax(0).cpu().numpy(),z,k)
    # Observe the actual frozen function's return frame. No recomputation or replacement
    # of its chart, flow, stations, aperture, or plane fits; no prediction is modified.
    values = {}
    def capture(frame,event,arg):
        if event=='return' and frame.f_code is reader.measure.__code__ and arg is not None and arg['s_m'] is not None:
            a = frame.f_locals
            values.update({q:a[q] for q in ('src','dst','paired','inside','cycle','keep','cur3','ref3','mask','apex','valid')})
    prior = sys.getprofile()
    try:
        sys.setprofile(capture)
        result = reader.measure(*reference[1],pred,z,k)
    finally:
        sys.setprofile(prior)
    metrics = describe(values,result,z,k,offset) if result['s_m'] is not None else None
    return reference,result,metrics


def describe(a,res,z,k,offset):
    src,dst,paired,keep,ref3,cur3 = (a[q] for q in ('src','dst','paired','keep','ref3','cur3'))
    hat = res['s_m']*1000
    centres,refs = dst.mean(1),src.mean(1)
    direction,refdir = axis(centres,keep),axis(refs,paired)
    inbound = a['inside'].all(1)
    flow_axis = axis(centres,inbound)
    segs = {}
    for i,j in [(i,i+1) for i in range(5)]+[tuple(STATIONS_V4.index(v) for v in res['station_pair'])]:
        seg = segment(i,j,centres,refs,keep,paired,cur3,ref3,direction,refdir)
        seg['in_bounds_flow_axial_px'] = ((centres[j]-centres[i])@flow_axis
            if flow_axis is not None and inbound[i] and inbound[j] else None)
        segs[f'{ROWS[i]}:{ROWS[j]}'] = seg
    stations = []
    for i,row in enumerate(STATIONS_V4):
        chord = res['chord_deficit_m'].get(str(row))
        xy = np.where(a['inside'][i,:,None],dst[i],np.nan)
        stations.append(dict(row=row,paired_I0=paired[i],keep_It=keep[i],inside=a['inside'][i],
            cycle_px=np.where(a['inside'][i],a['cycle'][i],np.nan),dst_crop_xy=xy,dst_native_xy=xy+offset,
            ref3_xyz_mm=ref3[i]*1000 if ref3 is not None else None,cur3_xyz_mm=cur3[i]*1000 if cur3 is not None else None,
            cur3_z_mm=cur3[i,:,2]*1000 if cur3 is not None else None,distal_by_1mm=row>hat+1,
            chord_deficit_mm=chord*1000 if chord is not None else None))
    mask = a['mask']
    regions = local_regions(mask,z,a['apex'],direction,centres,keep,hat,k)
    return clean(dict(s_hat_mm=hat,station_pair=res['station_pair'],extended=res['extended'],bridged=res['bridged'],
        apex_crop_xy=a['apex'],apex_native_xy=a['apex']+offset,axis_unit=direction,ref_axis_unit=refdir,
        in_bounds_flow_axis_unit=flow_axis,
        valid_ref_segments=a['valid'],stations=stations,segments=segs,regions=regions,crop_origin_xy=offset,
        mask_class_counts=np.bincount(mask.ravel(),minlength=6),mask_class_fractions=np.bincount(mask.ravel(),minlength=6)/mask.size))


def scalars(m):
    out = {}
    names = {k:k for k in ('0:2','2:4','4:6','6:8','8:10')}
    names['apex_segment'] = ':'.join(map(str,m['station_pair']))
    post = [r for r in STATIONS_V4 if r>m['s_hat_mm']]
    names['first_fully_distal_segment'] = ':'.join(map(str,post[:2])) if len(post)>=2 else None
    for name,pair in names.items():
        s = m['segments'].get(pair)
        for k in ('axial_px','reverse','subpixel_collapse','axial_ratio','pitch_mm_row','ref_pitch_mm_row','compression',
                  'in_bounds_flow_axial_px'):
            out[name+'.'+k] = s[k] if s is not None else None
    distal = [s['chord_deficit_mm'] for s in m['stations'] if s['distal_by_1mm'] and s['chord_deficit_mm'] is not None]
    out['distal_min_chord_mm'] = min(distal,default=None)
    out['distal_any_negative'] = any(v<0 for v in distal) if distal else None
    for j,s in enumerate(m['stations']):
        v = s['chord_deficit_mm'] if s['distal_by_1mm'] else None
        out[f'row{ROWS[j]}.distal_chord_mm'] = v
        out[f'row{ROWS[j]}.distal_negative'] = v<0 if v is not None else None
        for bank in range(2):
            for coord in range(2):
                out[f'row{ROWS[j]}.bank{bank}.dst_crop_{"xy"[coord]}'] = s['dst_crop_xy'][bank][coord] if s['keep_It'] else None
            out[f'row{ROWS[j]}.bank{bank}.cur3_z_mm'] = s['cur3_z_mm'][bank] if s['cur3_z_mm'] is not None else None
    for region in ('line','annulus'):
        r = m['regions'][region]
        d = r['depth'] if r else None
        for cl in (1,4,5):
            out[f'{region}.class{cl}_fraction'] = r['class_fractions'][cl] if r else None
        out[region+'.separate_aperture_fraction'] = r['separate_aperture_fraction'] if r else None
        for k in ('hole_fraction','any_hole','valid_z_median_mm','distal_off_primary_hole_fraction','distal_off_primary_any_hole'):
            out[f'{region}.{k}'] = d[k] if d else None
        for which in ('all_edges','distal_off_primary_edges'):
            for k in ('any_jump','max_step_mm'):
                out[f'{region}.{which}.{k}'] = d[which][k] if d else None
    for cl,frac in enumerate(m['mask_class_fractions']):
        out[f'crop.class{cl}_fraction'] = frac
    return out


def summarize(fs,keys):
    xs = [scalars(f['optics']) for f in fs]
    out = {}
    for k in keys:
        vals = [x[k] for x in xs]
        d = distribution(vals)
        if any(isinstance(v,bool) for v in vals):
            d['count_true'] = sum(v is True for v in vals)
        out[k] = d
    return dict(frames=len(fs),episode_ids=sorted({f['episode'] for f in fs}),metrics=out)


def archive_image(path,intr):
    with np.load(path,allow_pickle=False) as f:
        # Geometry is confined to the historical appearance renderer. Only rendered
        # RGB, decoded depth and intrinsics leave this function.
        xyz = (f['nodes'].reshape(-1,3)-f['cam_t'])@f['cam_R']
        rgb = render_unprinted_twin(f['rgb'],f['depth'],intr,xyz,f['tissue_alive'],0)
        _,z,_ = data.make_stream_rgbd(rgb,f['depth'],intr,0.,0)
    crop,k = data.native_crop(intr)
    return rgb[crop],z[crop],k,np.array([crop[1].start,crop[0].start]),[
        hashlib.sha256(x.tobytes()).hexdigest() for x in (rgb,z)]


def load_models():
    nets = {}
    for v in data.VIEWS:
        state = torch.load(DEV/f's1b_tracker_v4_{v}.pt',map_location='cpu',weights_only=True)
        if state['registration_sha256']!=TRAIN_REG or state['epoch']!=18 or state['view']!=v:
            raise ValueError('wrong frozen model')
        net = TrackerV4(v).cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
        net.load_state_dict(state['model'])
        nets[v] = net
    return nets


@torch.inference_mode()
def main():
    manifests = [data.ROOT/f'D_train/ep{i:05d}.json' for i in HOLD]
    guard = Boundary(manifests)
    sys.addaudithook(guard)
    if DEST.exists():
        raise FileExistsError('diagnostic already exists')
    for p,h in PINS.items():
        data.checked(p,h)
    if tuple(sorted(json.loads((BASE/'s1_diag_v2/registration.json').read_bytes())['indices']))!=HOLD:
        raise ValueError('wrong held-out cohort')
    if hashlib.sha256(''.join(data.sha(p) for p in manifests).encode()).hexdigest()!=MANIFESTS:
        raise ValueError('different episode manifests')
    previous = json.loads((DEV/'preflight_16ep_v4_1.json').read_bytes())['records']
    old = {key:{(e['index'],f['frame']):f for e in episodes for f in e['frames']} for key,episodes in previous.items()}
    torch.set_num_threads(2)
    nets = load_models()
    rows,inventory = {k:[] for k in old},{k:Counter() for k in old}
    for i,manifest in zip(HOLD,manifests,strict=True):
        e = json.loads(manifest.read_bytes())
        folder = STORE/'D_train'/f'ep{i:05d}'/'markerless_v2_continued'
        rs = e['frames']
        names = [r['name'] for r in rs]
        if (Path(e['out'])!=folder or e['episode']['split']!='D_train' or e['episode']['index']!=i or
            len(set(names))!=len(names) or any(Path(n).name!=n for n in names)):
            raise ValueError('unbound episode')
        ref = names.index(e['reference_frame'])
        guard.allow.update(folder/n for n in names)
        refs = {}
        for j,r in enumerate(rs):
            with np.load(data.checked(folder/r['name'],r['sha256']),allow_pickle=False) as f:
                for v in data.VIEWS:
                    rgb,z,k,_ = data.sensor_crop(f,r,v,'stream_rgbd')
                    off = np.array([128,48] if v=='main' else [448,288])
                    for stream in data.STREAMS:
                        key = v+'_'+stream
                        reference,res,metrics = measure_optics(nets[v],refs[key] if j>ref else None,rgb,
                            z if stream=='stream_rgbd' else None,k,off)
                        if j==ref:
                            refs[key] = reference
                        saved = old[key][i,r['name']]
                        if (any(saved.get(q)!=res.get(q) for q in ('reason','aperture_supported','aperture_reason','station_pair','bridged','extended'))
                            or (saved['s_m'] is None)!=(metrics is None) or saved['loaded']!=(j>=ref)
                            or metrics is not None and abs(res['s_m']-saved['s_m'])>1e-9):
                            raise ValueError(f'not the frozen preflight: {i} {r["name"]} {key}')
                        truth = saved['truth_m']
                        counts = inventory[key]
                        counts['all'] += 1
                        counts['cut' if truth>0 else 'uncut'] += 1
                        counts['abstained' if metrics is None else 'finite'] += 1
                        if metrics is not None and truth>0:
                            error = res['s_m']-truth
                            rows[key].append(dict(episode=i,frame=r['name'],guide_band_m=e['episode']['guide_band_m'],
                                truth_mm=1000*truth,error_mm=1000*error,group=group(error),optics=metrics))
        print('observation-only replay',i,flush=True)
    for k,c in inventory.items():
        if c['all']!=271 or c['uncut']!=168 or len(old[k])!=271 or c['finite']!=len(rows[k]):
            raise ValueError('incomplete replay or unexpected finite uncut frame')
    sensor_meta = json.loads((ARCH/'meta.json').read_bytes())
    intr = np.array([sensor_meta[k] for k in ('W','H','f','far')])
    refs,g6,hashes = {},{},{}
    for tick in ('007','016'):
        rgb,z,k,off,hashes[tick] = archive_image(ARCH/f'tick_{tick}.npz',intr)
        for stream in data.STREAMS:
            key = 'main_'+stream
            refs[key],res,metrics = measure_optics(nets['main'],refs.get(key),rgb,z if stream=='stream_rgbd' else None,k,off)
            if tick=='016':
                if metrics is None:
                    raise ValueError('G6 did not reproduce finite reader prediction')
                g6[key] = metrics
    if hashes['016']!=['cff82a4c4463884029fe56ea4648e677b2083119c9f63928a25da26894e4ab19',
                        '0e758093501bdfe76f5507be3aabaf9e51b38a3deed1a25dbe7201dd057683dc']:
        raise ValueError('G6 sensor optics differ from archived identity')
    summary,comparison = {},{}
    for k,fs in rows.items():
        keys = scalars(fs[0]['optics']).keys()
        summary[k] = {g:summarize([f for f in fs if f['group']==g or
            g=='all_large_absolute' and f['group'] in ('large_under','large_over')],keys) for g in GROUPS}
        if k in g6:
            comparison[k] = {name:dict(tick_016=v,normal=summary[k]['normal']['metrics'][name],
                large_under=summary[k]['large_under']['metrics'][name]) for name,v in scalars(g6[k]).items()}
    report = dict(scope=SPEC,code_sha256=data.sha(Path(__file__)),historical_inputs_sha256={
        p.relative_to(data.REPO).as_posix():h for p,h in PINS.items()},manifest_chain_sha256=MANIFESTS,
        episodes=HOLD,inventory=inventory,all_frozen_decisions_matched=True,group_statistics=summary,
        G6=dict(optics=g6,sensor_hashes_rgb_depth=hashes,scope='Single archived observation; no native HD. '
            'Repeated visually identical hidden states are not separate samples.',compare=comparison),
        cut_finite_frames=rows,hard_stop='diagnostic only',trained=False,guard_designed=False)
    with DEST.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
    print('report',DEST,{k:len(v) for k,v in rows.items()},flush=True)


if __name__=='__main__':
    main()
