"""Score passive native-work retained stations on the sealed matched trajectories."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, digest, load, write
from capture_m5_guided_work_stations_v1 import ARCHIVE, ID, PLAN
from indexed_reference import _contacts, _station
from m5_retained_print_v7 import decode


def require(path, h):
    if digest(path)!=h:
        raise ValueError('changed seal: '+str(path))


def stations(labels, z, f, far, R, t):
    ink = np.argwhere(labels>=0)
    if not ink.size:
        return {}
    y0,x0 = ink.min(0)
    y1,x1 = ink.max(0)+1
    offset = np.array((z.shape[1]/2-x0,z.shape[0]/2-y0))
    cropped = np.s_[y0:y1,x0:x1]
    lab,depth = labels[cropped],z[cropped]
    contacts = _contacts(lab,depth,far)
    found = {}
    for j in range(1,13):
        for lane,col in ((0,9),(6,14)):
            q = _station(lab,depth,contacts,j,lane,offset,f,far)
            if q is not None:
                found.setdefault(j,{})[col] = (R@q[1]+t).tolist()
    return found


def lateral_front(rows, front, forward, normal, current, spec):
    if not current:
        return dict(valid=False,reason='no current raw front')
    g = spec['geometry']
    lateral = np.cross(normal,forward)
    norm = np.linalg.norm(lateral)
    if not np.isfinite(norm) or norm<1e-9:
        return dict(valid=False,reason='invalid optical axes')
    lateral = lateral/norm
    pairs = {}
    for j,stations_at_row in rows.items():
        if set(stations_at_row)!=set(spec['columns']):
            continue
        l,r = map(np.asarray,(stations_at_row[k] for k in spec['columns']))
        chord = r-l
        width = np.linalg.norm(chord)
        midpoint = (l+r)*.5-front
        if (g['minimum_chord_m']<=width<=g['maximum_chord_m'] and
                abs(chord@forward)<=g['maximum_pair_skew_m'] and
                0<midpoint@forward<=g['maximum_second_station_distance_m']):
            pairs[j] = float(midpoint@forward),float(midpoint@lateral)
    for j in sorted(pairs,key=lambda j:pairs[j][0]):
        s0,b0 = pairs[j]
        if j+1 not in pairs or s0>g['maximum_first_station_distance_m']:
            continue
        s1,b1 = pairs[j+1]
        if not g['minimum_station_spacing_m']<=s1-s0<=g['maximum_station_spacing_m']:
            continue
        adjust = b0-s0*(b1-b0)/(s1-s0)
        return dict(valid=True,rows=[j,j+1],correction_m=adjust,front=(front+adjust*lateral).tolist())
    return dict(valid=False,reason='no consecutive bilateral stations ahead',eligible_rows=sorted(pairs))


def predict(path, ref, spec, tick):
    with np.load(path,allow_pickle=False) as f:
        rgb,z,R,t = (f[k] for k in ('rgb','depth','cam_R','cam_t'))
        focal,far = f['focal'].item(),f['far'].item()
        optics = spec['optics']
        if (rgb.shape!=(optics['height'],optics['width'],3) or rgb.dtype!=np.uint8 or
                f['tick'].item()!=tick or abs(f['hfov_rad'].item()-np.deg2rad(optics['hfov_deg']))>1e-6 or
                abs(2*np.arctan(optics['width']/2/focal)-f['hfov_rad'].item())>1e-6):
            raise ValueError('native optics changed')
    with np.load(ref,allow_pickle=False) as f:
        front,direction,normal = (f[k] for k in ('fix_front','fix_direction','fix_normal'))
        current = bool(f['fix_tick'].item()==tick and np.isfinite(f['visual_front']).all())
    labels = decode(rgb)
    all_stations = stations(labels,z,focal,far,R,t)
    result = lateral_front(all_stations,front,direction,normal,current,spec)
    controls = {}
    for key,lanes in (('missing_left',(0,1)),('missing_right',(6,7))):
        # Remove one side's range data before junction fitting.
        variant = np.where((labels>=0)&np.isin(labels%8,lanes),np.nan,z)
        controls[key] = lateral_front(stations(labels,variant,focal,far,R,t),
                                     front,direction,normal,current,spec)
    controls['stale_front'] = lateral_front(all_stations,front,direction,normal,False,spec)
    return dict(current=current,stations=all_stations,correction=result,controls=controls)


def grade(entry, ref, score_ref, spec):
    with np.load(ref,allow_pickle=False) as f:
        nodes = f['nodes']
    rule = spec['qualification']
    errors = {j:{col:float(np.linalg.norm(p-nodes[j,col])) for col,p in items.items()}
              for j,items in entry['stations'].items()}
    correction = entry['correction']
    lateral = np.asarray(score_ref['material_basis'][1])
    base = -score_ref['position_components_m']['reference_front_minus_controller_front_m'][1]
    residual = None
    passed = False
    if correction['valid']:
        residual = float((np.asarray(correction['front'])-score_ref['center_m'])@lateral)
        passed = (all(v<=rule['max_station_position_error_m']
                      for j in correction['rows'] for v in errors[j].values()) and
                  abs(residual)<=rule['max_adjusted_lateral_error_m'] and
                  abs(base)-abs(residual)>=rule['min_lateral_improvement_m'])
    return dict(station_errors_m=errors,baseline_lateral_m=base,adjusted_lateral_m=residual,
                passed=bool(passed),negatives_passed=not any(c['valid'] for c in entry['controls'].values()))


def audit(out, frames, ref_frames):
    plan = load(PLAN)
    source = ARCHIVE/'decision.json'
    require(source,plan['capture_source_sha256'])
    frozen = load(source)
    forecasts, raw_paths, regs = {}, {}, {}
    if any((out/f).exists() for f in ('predictions.json','decision.json')):
        raise FileExistsError('sealed outputs already exist')
    for view in plan['views']:
        run_path = out/view/'nominal.json'
        run, baseline = load(run_path),frozen['views'][view]
        ref_run = ARCHIVE/view/'nominal.json'
        require(ref_run,baseline['capture_sha256'])
        reference = load(ref_run)
        reg = out/view/'registration.json'
        require(reg,run['registration_sha256'])
        sealed = load(reg)
        if sealed['policy']!=ID+'/'+view or run['error'] or run['cleanup_error'] or run['scoring_errors']:
            raise ValueError('incomplete work-view collector')
        for file,h in sealed['sources'].items():
            require(ROOT/file,h)
        if any(run[k]!=reference[k] for k in (*baseline['identity_fields'],'structures')):
            raise ValueError('control trace differs')
        require(out/view/run['structures']['final']['file'],run['structures']['final']['sha256'])
        folder = frames/view/'nominal'
        manifest_path = folder/'work_stations_frames.json'
        manifest = load(manifest_path)
        if set(manifest)!=set(plan['stages'].values()):
            raise ValueError('missing required work exposure')
        forecasts[view],raw_paths[view] = {},{}
        regs[view] = dict(registration_sha256=digest(reg),manifest_sha256=digest(manifest_path),
                          report_sha256=digest(run_path))
        for stamp,phase in plan['stages'].items():
            tick = int(stamp)
            mark,old = manifest[phase],baseline['frames'][phase]
            if mark['tick']!=tick or mark['raw_sha256']!=old['sha256']:
                raise ValueError('unmatched exposure')
            img,raw = folder/mark['file'],ref_frames/view/'nominal'/old['file']
            require(img,mark['sha256'])
            require(raw,old['sha256'])
            raw_paths[view][phase] = raw
            forecasts[view][phase] = dict(frame=mark,**predict(img,raw,plan,tick))
    pred_file = out/'predictions.json'
    write(pred_file,dict(registrations=regs,views=forecasts,authorizes_motion=False))
    scores = {v:{p:grade(x,raw_paths[v][p],frozen['views'][v]['samples'][p],plan)
                 for p,x in frameset.items()} for v,frameset in forecasts.items()}
    passed = all(r['passed'] and r['negatives_passed'] for view in scores.values() for r in view.values())
    write(out/'decision.json',dict(plan_sha256=digest(PLAN),predictions_sha256=digest(pred_file),
                                  views=scores,qualified=passed,authorizes_motion=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out','frames','reference-frames'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    audit(a.out,a.frames,a.reference_frames)
