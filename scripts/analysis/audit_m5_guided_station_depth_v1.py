"""Compare pooled and row-separated depth estimates at the identified right station."""
import argparse
from pathlib import Path

import numpy as np

import audit_m5_guided_work_stations_v1 as work
from bilateral_surface import _bank_plane, _ray
from capture_m5_guided_work_station_sampling_v1 import ID, PLAN
from replay_cell_v2 import ROOT, digest, load, write

STUDY = dict(
    scope=__doc__, source_predictions_sha256='f53a088816ffcdd3aee4e03533978a48c5d63bebf99dd28d8a335f4de750afff',
    source_decision_sha256='92ced45e40508d33d17d691a5c0d635d138c7e095136c883f715cf3b14b6b7c9',
    phases=['align3','advance3','closure3'], row=9, column=14,
    known_seeds=[1,2,3], new_seeds=[101,102,103], depth_sigma_m=.0005,
    maximum_row_fit_disagreement_m=.00075,
    procedure='Use the existing decoded contacts and original validated junction. At only the registered '
              'station, fit depth separately across the two material rows sharing it. Combine inverse depths '
              'weighted by reciprocal intercept leverage on each fit footprint. Require both fits, bounded '
              'agreement and unchanged native guards, with no pooled fallback at the target. Score all four '
              'target stations and current-frame corrections against the same bounds; all current samples '
              'must pass, stale front must abstain, and ablation of either adjacent row must reject the target. '
              'Previously unused draws are not independent geometries or live disturbances.',
    authorizes_motion=False)


def by_row_range(lab,z,far,f,uv,pp,codes):
    good = np.isfinite(z)&(z>0)&(z<far*.999)&np.isin(lab,codes)
    yy,xx = np.where(good)
    coords = np.column_stack((xx+.5,yy+.5))-uv
    radii = np.linalg.norm(coords,axis=1)
    local = radii<=3.
    if local.sum()<6:
        return None
    depth_init = float(np.median(z[yy[local],xx[local]]))
    q = _bank_plane(lab,z,codes,uv,pp,f,far,depth_init)
    if q is None:
        return None
    coords = coords[radii<=.0015*f/depth_init]
    A = np.column_stack((coords,np.ones(len(coords))))
    covariance = np.linalg.inv(A.T@A)
    leverage = float(covariance[2,2])
    return (float(q[0]),1./leverage) if np.isfinite(leverage) and leverage>0 else None


def target(lab,z,f,far):
    row,col = STUDY['row'],STUDY['column']
    # Same four-face geometry as the sealed reader; no guessed station if it fails.
    contacts = work._contacts(lab,z,far)
    pp = np.array(z.shape[::-1])/2
    base = work._station(lab,z,contacts,row,6,pp,f,far)
    if base is None:
        return dict(reason='original junction not verified')
    uv,xyz = base
    a = (row-1)*8+6
    rng = [by_row_range(lab,z,far,f,uv,pp,codes) for codes in ((a,a+1),(a+8,a+9))]
    prior = dict(row=row,column=col,uv=uv.tolist(),pooled_camera_m=xyz.tolist(),rows=rng)
    if any(q is None for q in rng):
        return dict(prior,reason='missing independent row fit')
    depths,weights = np.asarray(rng).T
    if np.ptp(depths)>STUDY['maximum_row_fit_disagreement_m']:
        return dict(prior,reason='row depths disagree')
    depth = 1./np.average(1./depths,weights=weights)
    return dict(prior,reason='',split_camera_m=(_ray(uv,pp,f)*depth).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out','frames','reference-frames'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    source = ROOT/'validation/task'/ID
    pred = source/'predictions.json'
    work.require(pred,STUDY['source_predictions_sha256'])
    work.require(source/'decision.json',STUDY['source_decision_sha256'])
    old = load(pred)
    spec_path = ROOT/load(PLAN)['native_plan']
    spec = load(spec_path)
    reference = work.ARCHIVE/'decision.json'
    work.require(reference,spec['capture_source_sha256'])
    frozen = load(reference)
    a.out.mkdir(exist_ok=False)
    reg = a.out/'registration.json'
    files = (Path(__file__),PLAN,spec_path,Path(work.__file__),ROOT/'scripts/vision/bilateral_surface.py',
             ROOT/'scripts/vision/indexed_reference.py',ROOT/'scripts/vision/m5_retained_print_v7.py')
    write(reg,dict(protocol=STUDY,sources={f.relative_to(ROOT).as_posix():digest(f) for f in files}))
    predicted,refs = [],{}
    for view in spec['views']:
        for phase in STUDY['phases']:
            entry = old['views'][view][phase]
            raw = frozen['views'][view]['frames'][phase]
            ref = a.reference_frames/view/'nominal'/raw['file']
            path = a.frames/view/'nominal'/entry['frame']['file']
            work.require(ref,raw['sha256'])
            work.require(path,entry['frame']['sha256'])
            refs[view,phase] = ref
            with np.load(ref,allow_pickle=False) as f:
                front,direction,normal = [f[k] for k in ('fix_front','fix_direction','fix_normal')]
            with np.load(path,allow_pickle=False) as f:
                lab,z,R,t = work.decode(f['rgb']),f['depth'],f['cam_R'],f['cam_t']
                focal,far,tick = (f[k].item() for k in ('focal','far','tick'))
            for seed in (None,*STUDY['known_seeds'],*STUDY['new_seeds']):
                noise = (0 if seed is None else np.random.default_rng(
                    np.random.SeedSequence([seed,tick])).normal(0,STUDY['depth_sigma_m'],z.shape))
                measured = z+noise
                native_stations = work.stations(lab,measured,focal,far,R,t)
                new_stations = {j:s.copy() for j,s in native_stations.items()}
                new_stations.setdefault(9,{}).pop(14,None)
                depth_fit = target(lab,measured,focal,far)
                if 'split_camera_m' in depth_fit:
                    new_stations[9][14] = (R@depth_fit['split_camera_m']+t).tolist()
                controls = {}
                if seed is None:
                    station_a = (STUDY['row']-1)*8+6
                    for k,codes in (('no_preceding_row',(station_a,station_a+1)),
                                    ('no_following_row',(station_a+8,station_a+9))):
                        controls[k] = 'split_camera_m' not in target(
                            lab,np.where(np.isin(lab,codes),np.nan,measured),focal,far)
                if controls and not all(controls.values()):
                    raise ValueError('row ablation emitted a station')
                forecasts = {}
                for name,stations in (('pooled',native_stations),('split',new_stations)):
                    correction = work.lateral_front(stations,front,direction,normal,entry['current'],spec)
                    forecasts[name] = dict(stations=stations,correction=correction,controls={})
                predicted.append(dict(view=view,phase=phase,seed=seed,current=entry['current'],
                                      frame_sha256=entry['frame']['sha256'],depth_fit=depth_fit,
                                      removed_row_controls=controls,R=R.tolist(),t=t.tolist(),**forecasts))
    out_pred = a.out/'predictions.json'
    write(out_pred,dict(registration_sha256=digest(reg),forecasts=predicted))
    scores = []
    bound = spec['qualification']['max_station_position_error_m']
    for e in predicted:
        view,phase = e['view'],e['phase']
        ref = refs[view,phase]
        with np.load(ref,allow_pickle=False) as f:
            reference_camera = np.asarray(e['R']).T@(f['nodes'][9,14]-e['t'])
        metrics = {}
        for name in ('pooled','split'):
            candidate = e[name]
            result = work.grade(candidate,ref,frozen['views'][view]['samples'][phase],spec)
            errors = result['station_errors_m']
            result['target_stations_passed'] = all(errors.get(j,{}).get(c,np.inf)<=bound
                                                  for j in (8,9) for c in spec['columns'])
            result['geometry_passed'] = bool(result['passed'] if e['current']
                                             else not candidate['correction']['valid'])
            point = e['depth_fit'].get(name+'_camera_m')
            if point is not None:
                point = np.asarray(point)
                ray_term = point*(reference_camera[2]/point[2])-reference_camera
                result.update(range_error_m=float(point[2]-reference_camera[2]),
                              lateral_at_reference_depth_m=float(np.linalg.norm(ray_term)))
            metrics[name] = result
        scores.append(dict(view=view,phase=phase,seed=e['seed'],current=e['current'],
                           row_ablation=e['removed_row_controls'],**metrics))
    qualified = all(x['split']['target_stations_passed'] and x['split']['geometry_passed']
                    and all(x['row_ablation'].values()) for x in scores)
    write(a.out/'decision.json',dict(predictions_sha256=digest(out_pred),scores=scores,
                                   qualified=qualified,authorizes_motion=False))


if __name__=='__main__':
    main()
