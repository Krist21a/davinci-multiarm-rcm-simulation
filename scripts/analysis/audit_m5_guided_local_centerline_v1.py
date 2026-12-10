"""Evaluate depth-backed bilateral outer silhouettes before considering control integration."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, digest, load, write
from cut_perception import _sheet_mask
from material_coordinate import DEPTH_EVIDENCE_M

ID = 'm5_guided_local_centerline_v1'
PLAN = ROOT/f'config/task/{ID}.json'
CAPTURE = ROOT/'validation/task/m5_guided_alignment_capture_v2_5'


def predict(rgb, z, R, t, focal, far, front, direction, normal, current, g):
    def reject(reason, **details):
        return dict(valid=False,reason=reason,**details)

    if not current or not all(np.isfinite(x).all() for x in (front,direction,normal)):
        return reject('no current optical front')
    lateral = np.cross(normal,direction)
    if np.linalg.norm(lateral)<1e-9:
        return reject('invalid optical basis')
    lateral /= np.linalg.norm(lateral)
    valid = np.isfinite(z)&(z>0)&(z<far*.999)
    sheet = _sheet_mask(np.asarray(rgb,dtype=float))
    samples = []
    for p,q in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])):
        for inside,outside in ((p,q),(q,p)):
            keep = sheet[inside]&~sheet[outside]&valid[inside]&valid[outside]
            keep &= (z[outside]-z[inside])>DEPTH_EVIDENCE_M
            v,u = np.where(keep)
            # Use the sheet pixel center, not the exterior background depth.
            m = z[inside][v,u]
            v = v+(inside[0].start or 0)
            u = u+(inside[1].start or 0)
            cam = np.column_stack(((z.shape[1]/2-u)*m/focal,(z.shape[0]/2-v)*m/focal,m))
            samples.append(cam@R.T+t-front)
    xyz = np.vstack(samples)
    forward,signed = xyz@direction,xyz@lateral
    # Exclude slit lips, then use only the outside part of the registered strip.
    inner = g['minimum_flank_separation_m']/2-g['maximum_correction_m']
    outer = g['maximum_flank_separation_m']/2+g['maximum_correction_m']
    sections = []
    for station in g['stations_m']:
        band = np.abs(forward-station)<=g['station_half_window_m']
        pair = [signed[band&(sign*signed>=inner)&(sign*signed<=outer)] for sign in (-1,1)]
        counts = [v.size for v in pair]
        if min(counts)<g['min_pairs_per_side']:
            return reject('insufficient exterior witnesses',station_m=station,counts=counts,
                          sections=sections)
        edges = [float(np.median(v)) for v in pair]
        width = edges[1]-edges[0]
        sections.append(dict(station_m=station,counts=counts,edges_m=edges,
                             width_m=width,midpoint_m=float(np.mean(edges))))
        if not g['minimum_flank_separation_m']<=width<=g['maximum_flank_separation_m']:
            return reject('exterior width inconsistent with full strip',sections=sections)
    mid = np.array([s['midpoint_m'] for s in sections])
    if (np.ptp(mid)>g['maximum_station_midpoint_range_m']
            or np.ptp([s['width_m'] for s in sections])>g['maximum_station_width_range_m']):
        return reject('exterior stations disagree',sections=sections)
    slope,adjustment = np.polyfit(g['stations_m'],mid,1)
    if abs(adjustment)>g['maximum_correction_m']:
        return reject('unbounded lateral correction',sections=sections)
    return dict(valid=True,reason='',sections=sections,correction_m=float(adjustment),
                local_slope=float(slope),front=(front+adjustment*lateral).tolist())


def predict_frame(path, g, controls):
    with np.load(path,allow_pickle=False) as f:
        rgb,z,R,t = (f[k] for k in ('rgb','depth','cam_R','cam_t'))
        focal,far = (f[k].item() for k in ('focal','far'))
        front,direction,normal = (f[k] for k in ('fix_front','fix_direction','fix_normal'))
        current = bool(f['fix_tick'].item()==f['tick'].item() and np.isfinite(f['visual_front']).all())
    def run(depth, current_flag):
        return predict(rgb,depth,R,t,focal,far,front,direction,normal,current_flag,g)

    raw = run(z,current)
    # Remove only one side's range data while retaining the other bank and its RGB.
    v,u = np.ogrid[:z.shape[0],:z.shape[1]]
    axis = R.T@np.cross(normal,direction)
    pos = (axis[0]*(z.shape[1]/2-u)/focal+axis[1]*(z.shape[0]/2-v)/focal+axis[2])*z
    side = pos+(t-front)@(R@axis)
    removed = {'no_left_depth':side<0,'no_right_depth':side>0}
    negatives = {k:run(np.where(removed[k],np.nan,z),current) if k in removed
                 else run(z,False) for k in controls}
    return dict(current=current,raw=raw,negative_controls=negatives)


def score(phase, prediction, scoring_ref, protocol, first_bite):
    raw = prediction['raw']
    labels = scoring_ref['samples'][phase]
    lateral = np.asarray(labels['material_basis'][1])
    center = np.asarray(labels['center_m'])
    baseline = -labels['position_components_m']['reference_front_minus_controller_front_m'][1]
    adjusted = float((np.asarray(raw['front'])-center)@lateral) if raw['valid'] else None
    g = protocol['scoring']
    ok = (adjusted is not None and abs(adjusted)<=g['maximum_raw_lateral_error_m']
          and (abs(adjusted)-abs(baseline)<=g['maximum_first_bite_degradation_m'] if first_bite
               else abs(baseline)-abs(adjusted)>=g['minimum_raw_improvement_m']))
    return dict(baseline_signed_lateral_m=baseline,adjusted_signed_lateral_m=adjusted,
                passes_raw_geometry=bool(ok),
                passes_negative_controls=not any(x['valid'] for x in prediction['negative_controls'].values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out','frames'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    plan = load(PLAN)
    source = CAPTURE/'decision.json'
    if digest(source)!=plan['source_sha256']:
        raise ValueError('capture decision does not match frozen input')
    a.out.mkdir(exist_ok=False)
    files = (PLAN,Path(__file__),ROOT/'scripts/vision/cut_perception.py',
             ROOT/'scripts/vision/material_coordinate.py')
    reg = a.out/'registration.json'
    write(reg,dict(plan=plan,sources={f.relative_to(ROOT).as_posix():digest(f) for f in files},
                   authorizes_motion=False))
    sealed = load(source)
    forecasts = {}
    phases = plan['phases']+plan['untreated_controls']
    for view in plan['views']:
        forecasts[view] = {}
        for phase in phases:
            mark = sealed['views'][view]['frames'][phase]
            frame = a.frames/view/'nominal'/mark['file']
            if digest(frame)!=mark['sha256']:
                raise ValueError('RGB-D seal mismatch')
            forecasts[view][phase] = dict(frame_sha256=mark['sha256'],**predict_frame(
                frame,plan['geometry'],plan['negative_controls']))
    predictions = a.out/'predictions.json'
    write(predictions,dict(registration_sha256=digest(reg),views=forecasts))
    # Offline material reference is joined only after prediction sealing.
    rows = {view:{phase:score(phase,entry,sealed['views'][view],plan,phase in plan['untreated_controls'])
                  for phase,entry in items.items()} for view,items in forecasts.items()}
    raw = [r for view in rows.values() for r in view.values()]
    qualified = all(r['passes_raw_geometry'] and r['passes_negative_controls'] for r in raw)
    write(a.out/'decision.json',dict(registration_sha256=digest(reg),predictions_sha256=digest(predictions),
                                    views=rows,qualified=qualified,authorizes_motion=False))


if __name__=='__main__':
    main()
