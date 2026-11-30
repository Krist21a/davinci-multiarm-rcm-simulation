"""Pre-registered, read-only Stage 1 diagnostic. No evaluation split, calibration or optimizer."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

import audit_keypoints
import calibrate_conformal_stage1_v2 as cal
from cache_s1b_v2 import CAD_SHA, write
import markerless_stage1_data as data
from markerless_stage1_supervision import ANCHORS, project, sheet_targets
import s1c_features_v1 as tool
import stage1_diag_v2_optics as optics

ROOT = data.ROOT.parent
OUT = ROOT/'s1_diag_v2'
HERE = Path(__file__).resolve().parent
PINS = {
    's1b_diag_v1/registration.json':'14f21ba4ce20488a23805362617310dccd709b6574165c4e58a9b4392c391029',
    's1b_dev_v2/fit.json':'3380bbc7a726bd93a62470cf1ef48b1b1cd65bb0ab8f125557235a869f1acfa2',
    's1c_detector_v1/fit.json':'65ab12c70452ea56f04a198bbf1b5e6b735bce3344b18af7f88e94f520bf94bb',
    's1c_replay_v1/replay.json':'e8830ecf4a6ef69ca8e57a2d5ad92ed1ebc99007af3b4f85865f657becb40e62',
}
METHOD = {
    'samples':'Only the same 16 D_train indices. C: every replay exposure and separately loaded-to-end; '
    'FK rejection cohort is exactly I0 and final per episode. Sheet: I0 and loaded-to-end for predictions. '
    'Uncut controls: all measured structural length==0 sheet exposures; pre-I0 samples are separate self-pairs. '
    'Pre-sheet zeros are not intact sheet controls.',
    'stations':'Four domains; all projected in-crop argmax errors and weak-supported / jointly declared subsets; '
    'for each row/column report membership of both predicted and oracle pixel in both masks. Image clipping '
    'is counted separately. I0 chart only: compare original, oracle rounded positions only, oracle '
    'positions+weak visibility on original and weak masks using untouched seed_chart. Also report the two '
    'scale predicates without any mask/visibility gate on perspective, rounded perspective and '
    'constant-Z projection; compare true 3D pitch to apparent projected pitch. Counts in independent I0s.',
    'depth_pitch':'Oracle rounded stations; no endpoint, mask membership or visibility preselection. '
    'Run on weak and predicted RGB-D bank masks separately, r6/r2 median (>=3 usable pixels); plane r6 '
    'fits inverse depth affine in normalized u,v (rank 3, >=3 usable bank pixels), intersects station ray; '
    'also run a one-pixel eroded interior plane variant to separate fitting from sample support. '
    'Report 3 fixed intervals and all-3-within inclusive [0.7,1.3] mm/row out of all 16 I0, complete-only, '
    'and matched across methods. Never extrapolate a missing station interval to an entire chart.',
    'attribution':'Raw-valid denominators only, native halo, registered noisy stream; assert per-pixel '
    'keep mask equivalence on every crop. Exclusive bit patterns: jump=1, specular=2, original grazing '
    'refuted=4 / still >70 degrees=8 / unresolved=16. For comparison discard adjacent jump pixels on each '
    'axis; use central if both sides usable, one-sided if exactly one, unresolved otherwise. Report strict '
    'all-neighbors-clean vs adjacency, flags including overlap. Confirmed steep is depth evidence, not '
    'independent material normals or a surface identification. Weak banks/lips pooled on loaded exposures '
    'with weak aperture; separately every raw-valid projected blade landmark and visible subset on all C frames.',
    'reverse_veto':'Diagnostic only. For every 4-connected mask==1 component >=2 pixels test if a gap pixel '
    'has opposing distinct semantic bank supports within 3 px (negative dot), each bank has >=3 decoded '
    'samples in r6. With no positive gap depths within r6 allow hole; otherwise all positive depths must '
    'exceed max(local bank medians)+2 mm. Also report v2-style median variant. Count frames and episodes, '
    'not repeated pixels. Separately stress-test proposing holes without an aperture mask, and check '
    'unchanged visibility/peak/apex corroboration before replacing just v2 gap_depth. No certificate tested. '
    'Weak aperture itself depends on structural supervision; zero weak-mask positives are not independent.',
    'tool':'Detector FP32 matching archived interface. Report truth-projection and detector peak single-pixel '
    'valid fraction, in predicted jaw mask, joint nonzero/in-mask, conditional valid in-mask, and r6 local '
    'coverage (>=1 and >=3 nonzero mask pixels; not substitutions for keypoint depth). Count all '
    '10, visibility-conditioned and unfiltered; raw-positive blade pixels get attribution even when occluded '
    '(not necessarily blade surfaces). Visibility = original depth-corroborated weak labels. Closer raw depth '
    'matching modeled tool foreground within 0.5 mm supports self-occlusion; unresolved is not called self. '
    'Clear stratum uses frozen independent raw depth point_status coarse_clear (not the 9x9 gate); also '
    'cross-tab all raw and decoded fixed patch results on native truth TCP, and conditional on raw patch clear. '
    'For failed silhouette fits, observe the unmodified solver return and compare to labelled TCP only after '
    'the decision. Must reproduce archived interface counts; no rejected coordinate passed to caller.',
    'limits':'In-sample diagnosis, no fitting, tuning, holdout, simulator, clinical or acceptance conclusions.'
}


def guard(event,args):
    if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(str,bytes)):
        return
    p = Path(args[0].decode() if isinstance(args[0],bytes) else args[0])
    if any(s.lower() in ('d_val','d_cal','h1_holdout','s1b_calibration_v1','s1b_calibration_v2') for s in p.parts):
        raise PermissionError('locked dataset/report')
    if event=='open' and args[1] and any(c in args[1] for c in 'wax+'):
        if p.resolve().parent!=OUT or p.name not in ('registration.json','diagnostic.json'):
            raise PermissionError(f'unregistered write: {p}')


def read(path):
    return json.loads(path.read_bytes())


def registration():
    bound = {key:read(data.checked(ROOT/key,h)) for key,h in PINS.items()}
    ids = bound['s1b_diag_v1/registration.json']['indices']
    replay = bound['s1c_replay_v1/replay.json']
    if len(ids)!=16 or set(ids)!=set(map(int,replay['verified'])):
        raise ValueError('cohort mismatch')
    fits = {}
    sources = {p:data.sha(HERE/p) for p in (Path(__file__).name,'stage1_diag_v2_optics.py',
               'markerless_stage1_supervision.py','audit_keypoints.py','../task/visibility.py',
               'build_visible_slit_labels.py','render_twin_unprinted.py')}
    for tag in ('s1b_dev_v2','s1c_detector_v1'):
        fit = bound[tag+'/fit.json']
        spec = read(data.checked(ROOT/tag/'registration.json',fit['registration_sha256']))
        for name,h in spec['source_sha256'].items():
            data.checked(HERE/name,h)
            sources[name] = h
        last = fit['epochs'][-1] if tag.startswith('s1b') else fit
        data.checked(last['checkpoint'],last['sha256'])
        fits[tag] = dict(checkpoint=last['checkpoint'],sha256=last['sha256'],registration_sha256=fit['registration_sha256'])
    rreg = read(data.checked(ROOT/'s1c_replay_v1/registration.json',replay['registration_sha256']))
    if rreg['indices']!=ids:
        raise ValueError('replay not paired')
    return dict(split='D_train',indices=ids,protocol_sha256=data.sha(data.PROTOCOL_PATH),
                audit_sha256=data.AUDIT_SHA256,report_sha256=PINS,weights=fits,source_sha256=sources,
                cad_sha256=CAD_SHA,method=METHOD,scope_oblique_deg=read(data.REPO/'config/endoscope/endoscope.json')['ecm']['oblique_deg'])


@contextmanager
def observe_return(fn,fields):
    """Read a frozen function's scorer intermediates without replacing it or modifying its return."""
    packet = {}
    previous = sys.getprofile()
    def observer(frame,event,value):
        if event=='return' and frame.f_code is fn.__code__ and value is not None:
            packet.update({k:frame.f_locals[k] for k in fields})
            packet['value'] = value
    sys.setprofile(observer)
    try:
        yield packet
    finally:
        sys.setprofile(previous)


def image(rgb,depth):
    return torch.from_numpy(data.image_channels(rgb,depth))[None].cuda()


def station_stats(rows):
    out = {}
    for name,events in rows.items():
        def summarize(rs):
            inside = [r for r in rs if r['oracle_in_crop']]
            summary = dict(frames=len(rs),outside_crop=len(rs)-len(inside),
                           error_px=optics.stats([r['error_px'] for r in inside]))
            for key in ('pred_in_pred_bank','pred_in_weak_bank','oracle_in_pred_bank','oracle_in_weak_bank',
                        'weak_visible','declared_visible'):
                summary[key] = optics.rate(sum(r[key] for r in inside),len(inside))
            return summary
        out[name] = {}
        for scope,subset in (('I0', [e for e in events if e['I0']]),('loaded_to_end',events)):
            out[name][scope] = {tag:summarize(rs) for tag,rs in (
                ('all',subset),('weak_visible',[r for r in subset if r['weak_visible']]),
                ('both_visible',[r for r in subset if r['weak_visible'] and r['declared_visible']]))}
    return out


def stations(out,pred,mask,target,xyz,k,is_ref):
    truth = project(xyz.reshape(-1,3),k).reshape(4,2,2)
    src,vis = cal.peaks(pred)
    xy,vis = src[3:].reshape(4,2,2),vis[3:].reshape(4,2)
    weak = target['mask']
    ok = target['anchor_ok'].reshape(14,2)[list(cal.STATIONS)]
    ix,inside = optics.ui(truth,mask.shape)
    for j,row in enumerate(cal.STATIONS):
        for b,col in enumerate((9,14)):
            x,y = xy[j,b]
            u,v = ix[j,b]
            out[f'r{row}_c{col}'].append(dict(I0=is_ref,oracle_in_crop=bool(inside[j,b]),
                weak_visible=bool(ok[j,b]),declared_visible=bool(vis[j,b]),
                error_px=float(np.linalg.norm(xy[j,b]-truth[j,b])),pred_in_weak_bank=bool(weak[y,x]==b+2),
                pred_in_pred_bank=bool(mask[y,x]==b+2),oracle_in_weak_bank=bool(weak[v,u]==b+2),
                oracle_in_pred_bank=bool(mask[v,u]==b+2)))
    return truth,ok,vis


def reference(pred,mask,target,xyz,k,z,meta,uv,ok,vis):
    out = dict(meta)
    out['seed_chart'] = {}
    for name,features,m in (
        ('unchanged',pred,mask),
        ('oracle_xy_only',optics.oracle_prediction(pred,uv,vis),mask),
        ('oracle_xy_visibility',optics.oracle_prediction(pred,uv,ok),mask),
        ('oracle_xy_visibility_weak_mask',optics.oracle_prediction(pred,uv,ok),target['mask'])):
        _,reason = cal.seed_chart(features,m,z,k)
        out['seed_chart'][name] = reason or 'pass'
    out['geometry_only'] = {name:optics.geometry_only(centres) for name,centres in (
        ('perspective_subpixel',uv.mean(1)),('perspective_rounded',np.rint(uv).mean(1)),
        ('orthographic',xyz.mean(1)[:,:2]),('true_3d',xyz.mean(1)))}
    out['oracle_true_pitch_mm'] = (1000*np.linalg.norm(np.diff(xyz.mean(1),axis=0),axis=1)/np.diff(cal.STATIONS)).tolist()
    out['px_per_row'] = (np.linalg.norm(np.diff(uv.mean(1),axis=0),axis=1)/np.diff(cal.STATIONS)).tolist()
    if z is not None:
        out['window_pitch_mm'] = {kind:{method:optics.measure_pitch(uv,m,z,k,method) for method in
            ('median_r6','median_r2','plane_r6','plane_r6_interior')} for kind,m in (('weak',target['mask']),('predicted',mask))}
    return out


def chart_summary(rows):
    out = dict(seed_chart={k:Counter(r['seed_chart'][k] for r in rows) for k in rows[0]['seed_chart']},
               geometry_only={k:Counter(r['geometry_only'][k] for r in rows) for k in rows[0]['geometry_only']},
               true_pitch_mm=optics.stats([v for r in rows for v in r['oracle_true_pitch_mm']]),
               reference_details=rows)
    if 'window_pitch_mm' not in rows[0]:
        return out
    summary = {}
    for mask in ('weak','predicted'):
        methods = list(rows[0]['window_pitch_mm'][mask])
        arrays = {m:np.array([r['window_pitch_mm'][mask][m] for r in rows],dtype=float) for m in methods}
        matched = np.logical_and.reduce([np.isfinite(arrays[m]) for m in ('median_r6','median_r2','plane_r6')])
        summary[mask] = {}
        for method,a in arrays.items():
            valid = np.isfinite(a)
            good = valid&(a>=.7)&(a<=1.3)
            summary[mask][method] = dict(all_observed_pitch_mm=optics.stats(a[valid]),by_interval_mm=[
                optics.stats(c[np.isfinite(c)]) for c in a.T],segments_pass_of_48=optics.rate(good.sum(),a.size),
                complete_I0=int(valid.all(1).sum()),I0_all_pass=optics.rate(good.all(1).sum(),len(a)),
                I0_pass_if_complete=optics.rate(good.all(1).sum(),valid.all(1).sum()),
                matched_I0_pass=optics.rate((good.all(1)&matched.all(1)).sum(),(valid.all(1)&matched.all(1)).sum()),
                matched_segment_pitch_mm=optics.stats(a[matched&valid]))
    return dict(out,windows=summary)


def depth_flag(z):
    return 'None' if z is None else z


def tcp_check(a,raw,z,intr,prefix):
    tcp = (a['label_tcp_M'][:3,3]-a[prefix+'cam_t'])@a[prefix+'cam_R']
    _,status = audit_keypoints.point_status(tcp,raw,intr)
    uv = tool.geo.project(tcp[None],intr)[0]
    pair = [depth_flag(tool.geo.fixed_depth_patch(d,intr,uv,tcp[2])) for d in (raw,z)]
    return dict(raw_class=status,raw=pair[0],stream=pair[1])


def xyz_shaft_hits(points,faces,rays):
    # Nearest positive ray/triangle intersection (including triangles straddling z=0).
    a,b,c = points[faces].transpose(1,0,2)
    e,f = b-a,c-a
    depths = []
    for ray in rays:
        cross = np.cross(ray,f)
        det = np.sum(e*cross,axis=1)
        with np.errstate(divide='ignore',invalid='ignore'):
            u = np.sum(-a*cross,axis=1)/det
            aux = np.cross(-a,e)
            v = (aux@ray)/det
            t = np.sum(f*aux,axis=1)/det
        hit = (abs(det)>1e-14)&(u>=0)&(v>=0)&(u+v<=1)&(t>0)
        depths.append(np.min(t[hit],initial=np.inf))
    return depths


def feature_rows(a,label,shaft,faces,cad,prefix,k,raw,z,netout,codes,regions):
    with observe_return(tool.supervision,('uv','full','zp','zjaw','verts','R','t')) as packet:
        _,visible,_ = tool.supervision(a,label,shaft,cad,prefix)
    uv = packet['uv']
    ix,inside = optics.ui(uv,z.shape)
    x,y = ix.T
    inside &= packet['full'][:,2]>0
    seg,heat,vis = (t[0].detach().cpu().numpy() for t in netout)
    predicted = heat.reshape(len(vis),-1).argmax(1)
    py,px = np.divmod(predicted,z.shape[1])
    declared = (vis>0)&(heat.max((1,2))>0)
    m = seg>0
    rays = np.column_stack(((k[2:]-ix)/k[:2],np.ones(len(ix))))
    own_z = np.minimum(packet['zp'][y,x],packet['zjaw'][y,x])
    own_z = np.minimum(own_z,xyz_shaft_hits(packet['verts'],faces,rays))
    own_z = np.minimum(own_z,xyz_shaft_hits(cad['yaw_mesh_V']@packet['R'].T+packet['t'],cad['yaw_mesh_F'],rays))
    front = (raw[y,x]>0)&(raw[y,x]+.0005<packet['full'][:,2])
    owns = abs(raw[y,x]-own_z)<=.0005
    rows = []
    oy,ox = np.where(np.fromfunction(lambda v,u:(v-6)**2+(u-6)**2<=36,(13,13)))
    def local(x0,y0):
        xs,ys = x0+ox-6,y0+oy-6
        ok = (xs>=0)&(ys>=0)&(xs<m.shape[1])&(ys<m.shape[0])
        return int((m[ys[ok],xs[ok]]&(z[ys[ok],xs[ok]]>0)).sum())
    for j,name in enumerate(tool.NAMES):
        if j>=4 and inside[j]:
            for site in ('all_projections','visible') if visible[j] else ('all_projections',):
                region = regions['blade_'+site+'/'+name]
                optics.region_counts(region,codes,(y[j:j+1],x[j:j+1]))
        rows.append(dict(name=name,inside=bool(inside[j]),visible=bool(visible[j]),declared=bool(declared[j]),
                self_front=bool(inside[j] and not visible[j] and front[j] and owns[j]),
                other_or_unmodelled_front=bool(inside[j] and not visible[j] and front[j] and not owns[j]),
                truth_depth=bool(z[y[j],x[j]]>0),truth_mask=bool(m[y[j],x[j]]),
                truth_local=local(x[j],y[j]),pred_local=local(px[j],py[j]),
                pred_depth=bool(z[py[j],px[j]]>0),pred_mask=bool(m[py[j],px[j]])))
    nd = tool.ndimage.binary_erosion(m)
    return rows,dict(pixels=int(m.sum()),nonzero=int((m&(z>0)).sum()),interior=int(nd.sum()),
                     interior_nonzero=int((nd&(z>0)).sum()))


def feature_summary(rows):
    out = {}
    for name in tool.NAMES:
        rs = [row for row in rows if row['name']==name]
        summary = {k:optics.rate(sum(r[k] for r in rs),len(rs)) for k in
                   ('visible','declared','inside','self_front','other_or_unmodelled_front')}
        for scope,subset,site in (('truth_in_crop',[r for r in rs if r['inside']],'truth'),
                                  ('truth_visible',[r for r in rs if r['visible']],'truth'),
                                  ('pred_all',rs,'pred'),('pred_declared',[r for r in rs if r['declared']],'pred')):
            nz = sum(r[site+'_depth'] for r in subset)
            mask = sum(r[site+'_mask'] for r in subset)
            both = sum(r[site+'_depth'] and r[site+'_mask'] for r in subset)
            summary[scope] = dict(nonzero=optics.rate(nz,len(subset)),in_jaw_mask=optics.rate(mask,len(subset)),
                                  nonzero_in_mask=optics.rate(both,len(subset)),nonzero_given_mask=optics.rate(both,mask),
                                  local_valid_mask_ge1=optics.rate(sum(r[site+'_local']>=1 for r in subset),len(subset)),
                                  local_valid_mask_ge3=optics.rate(sum(r[site+'_local']>=3 for r in subset),len(subset)))
        out[name] = summary
    return out


def fk_check(out,cad,k,a,prefix,intr):
    fk = a['sensor_fk_tcp_M'].copy()
    R,t = a[prefix+'cam_R'],a[prefix+'cam_t']
    fk[:3,:3],fk[:3,3] = R.T@fk[:3,:3],(fk[:3,3]-t)@R
    with observe_return(tool.geo.fit_features,()) as record:
        result = tool.pose_from_detection(out,cad,k,intr[3],prior=(fk,float(a['sensor_fk_jaw_rad'])))
    if 'value' in record:
        fit = record['value']
        tcp = fit.translation_m+fit.rotation@cad['tip_Y']
        truth = (a['label_tcp_M'][:3,3]-t)@R
        return dict(reason=result['reason'],iou=result['silhouette_iou'],tcp_error_mm=float(1000*np.linalg.norm(tcp-truth)))
    return dict(reason=result['reason'])


def packed_regions(regions):
    result = {}
    for region,c in regions.items():
        if sum(v for k,v in c.items() if k.startswith('bits_'))!=c['raw_valid']:
            raise ValueError('exclusive counts do not partition raw-valid samples')
        result[region] = dict(counts=dict(c),fractions_of_raw_valid={k:optics.rate(c[k],c['raw_valid'])['fraction']
              for k in ('jump','specular','grazing_refuted','grazing_supported','grazing_unresolved','kept')})
    return result


def record_sheet(regions,codes,target):
    mask = target['mask']
    if not (mask==1).any():
        return
    for name,v in (('aperture',1),('bank_left',2),('bank_right',3)):
        optics.region_counts(regions[name],codes,mask==v)
    for i,name in enumerate(('lip_left','lip_right')):
        if target['point_ok'][i]:
            x,y = np.rint(target['points'][i]).astype(int)
            optics.region_counts(regions[name],codes,([y],[x]))


def reverse_with_landmarks(mask,points,visible,z):
    gap = cal.v1.blob(mask==1)
    if len(gap)<cal.v1.APERTURE_MIN_PX:
        return 'no_aperture'
    if not all(visible[:3]):
        return 'not_visible'
    lips,apex = points[:2],points[2]
    if (any(not cal.near_mask(mask==b,p,2) for b,p in zip((2,3),lips))
            or any(np.linalg.norm(gap-p,axis=1).min()>cal.v1.LIP_DISTANCE_PX for p in points[:3])):
        return 'no_lip_apex_corroboration'
    banks = [cal.bank_depth(mask,z,p,b) for p,b in zip(lips,(2,3))]
    if None in banks:
        return 'no_bank_depth'
    near = gap[np.linalg.norm(gap-apex,axis=1)<=cal.LOCAL_PX]
    ds = z[near[:,1],near[:,0]]
    ds = ds[ds>0]
    if len(ds):
        return 'measured_accept' if np.all(ds>max(banks)+.002) else 'depth_veto'
    return 'hole_accept' if next(optics.bracket(mask,near),None) is not None else 'not_bracketed'


def controls(mask,points,visible,z):
    return dict(mask_aperture=optics.veto_candidates(mask,z),no_aperture_required=optics.veto_candidates(mask,z,True),
                with_landmarks=reverse_with_landmarks(mask,points,visible,z))


def negative_summary(rows):
    summary = {}
    for window,rs in (('I0',[r for r in rows if r['I0']]),('loaded_uncut',[r for r in rows if r['loaded']]),
                      ('pre_I0_sheet',[r for r in rows if not r['loaded']]),('all_sheet_uncut',rows)):
        summary[window] = {}
        for source in ('weak','stream_rgbd','stream_rgb_fk'):
            out = {}
            for name in ('mask_aperture','no_aperture_required','with_landmarks'):
                def accepted(r,median=False):
                    v = r[source][name]
                    if name=='with_landmarks':
                        return v in ('hole_accept','measured_accept')
                    return v['hole_accept']>0 or v['median_measured_accept' if median else 'measured_accept']>0
                hit = [r for r in rs if accepted(r)]
                out[name] = dict(false_positive_frames=optics.rate(len(hit),len(rs)),
                                 false_positive_episodes=optics.rate(len({r['ep'] for r in hit}),len({r['ep'] for r in rs})),
                                 examples=[(r['ep'],r['frame']) for r in hit],
                                 median_variant_false_positive_frames=None if name=='with_landmarks' else
                                 sum(accepted(r,True) for r in rs))
                if name=='with_landmarks':
                    out[name]['reasons'] = Counter(r[source][name] for r in rs)
                else:
                    out[name]['candidate_frames'] = sum(r[source][name]['components']>0 for r in rs)
                    out[name]['hole_accept_frames'] = sum(r[source][name]['hole_accept']>0 for r in rs)
            summary[window][source] = out
    return summary


def patch_summary(rs):
    def matrix(rows):
        return dict(n=len(rows),raw=dict(Counter(r['raw'] for r in rows)),stream=dict(Counter(r['stream'] for r in rows)),
                    paired=dict(Counter(f"{r['raw']}->{r['stream']}" for r in rows)),
                    first_blocker_versus_oracle_stream_patch=Counter(r['initialization']+'/'+r['stream'] for r in rows),
                    predicted_visible_CAD_count=optics.stats([r['n_cad'] for r in rows]),
                    predicted_CAD_with_depth_count=optics.stats([r['n_cad_depth'] for r in rows]))
    return dict(raw_visibility=Counter(r['raw_class'] for r in rs),all_frames=matrix(rs),
                coarse_clear=matrix([r for r in rs if r['raw_class']=='coarse_clear']),
                raw_patch_clear=matrix([r for r in rs if r['raw']=='clear']))


def count_mask(c):
    return dict(nonzero_in_predicted_mask=optics.rate(c['nonzero'],c['pixels']),
                nonzero_one_pixel_inside=optics.rate(c['interior_nonzero'],c['interior']))


def load_model(spec,cls):
    state = torch.load(data.checked(spec['checkpoint'],spec['sha256']),map_location='cpu',weights_only=True)
    if state['registration_sha256']!=spec['registration_sha256']:
        raise ValueError('checkpoint registration mismatch')
    model = cls().cuda().eval()
    model.load_state_dict(state['model'])
    return model.requires_grad_(False)


def frame_bundle(ep,index,replay,storage):
    tag = f'ep{index:05d}'
    folder = storage/'_s1c_replay_v1'/tag
    rec = read(data.checked(ROOT/f's1c_replay_v1/{tag}_verified.json',replay['verified'][str(index)]))
    data.checked(ROOT/f's1c_replay_v1/{tag}.json',rec['replay_sha256'])
    with np.load(data.checked(folder/'shaft_mesh.npz',rec['mesh_sha256']),allow_pickle=False) as mesh:
        shaft,faces = mesh['v'],mesh['f']
    for n,(r,extra) in enumerate(zip(ep['frames'],rec['frames'],strict=True)):
        if extra['frame_sha256']!=r['sha256'] or extra['name']!='label_'+r['name']:
            raise ValueError('sidecar exposure mismatch')
        with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as archive, \
             np.load(data.checked(folder/extra['name'],extra['sha256']),allow_pickle=False) as label:
            # Avoid repeatedly inflating HD depth or RGB when the scorer reuses the exposure.
            a = {k:archive[k] for k in archive.files}
            yield n,r,a,{k:label[k] for k in label.files},shaft,faces


@torch.inference_mode()
def diagnose(reg):
    proto = data.load_registered_protocol()
    storage = Path(proto['splits_and_budget']['storage']['root'])
    audit = read(data.checked(data.ROOT/'audit_v2.json',reg['audit_sha256']))
    if not audit['passed']:
        raise ValueError('unqualified source')
    manifests = read(data.checked(data.ROOT/'capture.json',audit['capture_sha256']))['outcomes']
    replay = read(data.checked(ROOT/'s1c_replay_v1/replay.json',PINS['s1c_replay_v1/replay.json']))
    with np.load(data.checked(storage/'s1_stage1_cad_v1.npz',CAD_SHA),allow_pickle=False) as archive:
        cad = {n[7:]:archive[n] for n in archive.files if n.startswith('420179_')}
    tracker = load_model(reg['weights']['s1b_dev_v2'],cal.StationTracker)
    detector = load_model(reg['weights']['s1c_detector_v1'],tool.ToolDetector)
    stations_by_domain,charts = defaultdict(lambda:defaultdict(list)),defaultdict(list)
    negative,regions,features = defaultdict(list),defaultdict(lambda:defaultdict(Counter)),defaultdict(list)
    mask_counts,patches,interface = defaultdict(Counter),defaultdict(list),defaultdict(list)
    count,by_episode = Counter(),{}
    for index in reg['indices']:
        tag = f'D_train/ep{index:05d}'
        manifest = read(data.checked(data.ROOT/(tag+'.json'),manifests[tag+'.json']['manifest_sha256']))
        folder = storage/tag/'markerless_v2_continued'
        if (manifest['episode']['split']!='D_train' or manifest['episode']['index']!=index
                or Path(manifest['out']).resolve()!=folder.resolve()):
            raise ValueError('unexpected split or capture')
        ep = dict(frames=manifest['frames'],folder=folder)
        ref = next(i for i,r in enumerate(ep['frames']) if r['name']==manifest['reference_frame'])
        by_episode[index] = dict(count=len(ep['frames']),reference=manifest['reference_frame'],state=manifest['final_state'])
        refs = {}
        for i,r,a,side,shaft,faces in frame_bundle(ep,index,replay,storage):
            count['replay_frames'] += 1
            loaded = i>=ref
            sheet = a['label_nodes'].size>0
            is_ref = i==ref
            zero = float(a['label_cut_length'])==0
            if is_ref and not (sheet and zero):
                raise ValueError('I0 must be an intact sheet')
            count['loaded_to_end'] += loaded
            count['I0'] += is_ref
            count['sheet_uncut'] += sheet and zero
            count['excluded_pre_sheet_zero'] += not sheet and zero
            meta = dict(ep=index,frame=r['name'],I0=is_ref,loaded=loaded)
            for view,prefix in zip(data.VIEWS,('','hd_'),strict=True):
                intr = a[prefix+'intrinsics']
                crop,k = data.native_crop(intr)
                raw,rgb = a[prefix+'depth'],a[prefix+'rgb']
                _,depth,valid = data.make_stream_rgbd(rgb,raw,intr,r['sigma_m'],r['rgbd_seed'])
                z = depth[crop]
                codes = optics.attribute(rgb,raw,intr,crop,valid[crop])
                pc = tcp_check(a,raw,depth,intr,prefix)
                inp_d,inp_m = image(rgb[crop],z),image(rgb[crop],None)
                c_out = detector(inp_d)
                feat,mc = feature_rows(a,side,shaft,faces,cad,prefix,k,raw[crop],z,c_out,codes,regions[view])
                n_cad = sum(r['declared'] for r in feat[3:])
                n_depth = sum(r['declared'] and r['pred_depth'] for r in feat[3:])
                pc.update(n_cad=n_cad,n_cad_depth=n_depth,initialization=(
                    'insufficient_visible_CAD_features' if n_cad<4 or not mc['pixels'] else
                    'insufficient_depth_correspondences' if n_depth<4 else 'enough_depth_points_not_fit_test'))
                for scope in ('all_replay','loaded') if loaded else ('all_replay',):
                    features[view,scope].extend(feat)
                    mask_counts[view,scope].update(mc)
                    patches[view,scope].append(pc)
                if is_ref or i==len(ep['frames'])-1:
                    interface[view,'stream_rgb_fk'].append(dict(meta,**fk_check(detector(inp_m),cad,k,a,prefix,intr)))
                    c = tool.pose_from_detection(c_out,cad,k,intr[3],depth=z)
                    interface[view,'stream_rgbd'].append(dict(meta,reason=c['reason']))
                if not sheet:
                    continue
                target = sheet_targets(a,prefix,cad)
                if loaded:
                    record_sheet(regions[view],codes,target)
                if not (loaded or zero):
                    continue
                nodes = a['label_nodes'].reshape(-1,3)[ANCHORS].reshape(14,2,3)[list(cal.STATIONS)]
                xyz = (nodes-a[prefix+'cam_t'])@a[prefix+'cam_R']
                if zero:
                    control = dict(meta,weak=controls(target['mask'],target['points'],target['point_ok'],z))
                for stream,inp in zip(data.STREAMS,(inp_d,inp_m),strict=True):
                    domain = view+'_'+stream
                    if is_ref:
                        refs[domain] = inp
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pred = tracker(refs[domain] if loaded else inp,inp,torch.from_numpy(k)[None].cuda())
                    mask = pred['mask'][0].argmax(0).cpu().numpy()
                    if loaded:
                        uv,ok,vis = stations(stations_by_domain[domain],pred,mask,target,xyz,k,is_ref)
                        if is_ref:
                            charts[domain].append(reference(pred,mask,target,xyz,k,z if stream=='stream_rgbd' else None,
                                                           meta,uv,ok,vis))
                    if zero:
                        xy,vis = cal.peaks(pred)
                        control[stream] = controls(mask,xy,vis,z)
                if zero:
                    negative[view].append(control)
        print(f'verified and scored D_train/{index}: {len(ep["frames"])} frames',flush=True)
    historic = read(ROOT/'s1c_detector_v1/fit.json')['training_interface_check']
    support = read(ROOT/'s1c_detector_v1/label_support.json')
    checks = {}
    outputs = {}
    for view in data.VIEWS:
        rows = interface[view,'stream_rgb_fk']
        failed = [r for r in rows if r['reason']=='silhouette_iou']
        reason = {s:Counter(r['reason'] for r in interface[view,s]) for s in data.STREAMS}
        checks[view+'_32_decisions_per_domain'] = all(dict(reason[s])==historic[view+'_'+s] and
            len(interface[view,s])==32 for s in data.STREAMS)
        fv = [sum(r['name']==n and r['visible'] for r in features[view,'loaded']) for n in tool.NAMES]
        checks[view+'_weak_visibility_matches_fit'] = fv==support['visible_counts'][view]
        outputs[view] = dict(features={s:feature_summary(features[view,s]) for s in ('all_replay','loaded')},
            patch={s:patch_summary(patches[view,s]) for s in ('all_replay','loaded')},
            predicted_mask={s:count_mask(mask_counts[view,s]) for s in ('all_replay','loaded')},
            first_last_reasons=reason,failed_silhouette_iou=optics.stats([r['iou'] for r in failed]),
            failed_silhouette_tcp_error_mm=optics.stats([r['tcp_error_mm'] for r in failed]),paired_iou_error=failed)
    checks.update(replay_frames=count['replay_frames']==271,loaded_frames=count['loaded_to_end']==179,
                  reference_count=count['I0']==16,decoded_mask_equivalence=True)
    return dict(counts=dict(count),episodes=by_episode,
                stations={k:station_stats(v) for k,v in stations_by_domain.items()},
                charts={k:chart_summary(v) for k,v in charts.items()},
                dropout={v:packed_regions(regions[v]) for v in data.VIEWS},
                uncut_counterfactual={v:negative_summary(negative[v]) for v in data.VIEWS},
                tool=outputs,checks=checks,complete=all(checks.values()),release_or_gate_change=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('register','measure'))
    action = p.parse_args().action
    sys.addaudithook(guard)
    spec = registration()
    if action=='register':
        OUT.mkdir(exist_ok=False)
        write(OUT/'registration.json',dict(registered_utc=datetime.now(timezone.utc).isoformat(),**spec))
        print('Registered only; no raw exposure or inference accessed.')
        return
    reg = read(OUT/'registration.json')
    if {k:v for k,v in reg.items() if k!='registered_utc'}!=spec or (OUT/'diagnostic.json').exists():
        raise ValueError('missing or changed registration or existing diagnostic')
    result = diagnose(reg)
    write(OUT/'diagnostic.json',dict(registration_sha256=data.sha(OUT/'registration.json'),**result))
    print(result['counts'],result['checks'],flush=True)
    if not result['complete']:
        raise RuntimeError('replay mismatch; do not qualify this report')


if __name__=='__main__':
    main()
