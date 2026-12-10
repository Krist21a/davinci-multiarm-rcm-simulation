"""Sealed symmetric split-depth replay before any return-pose capture."""
import argparse
from pathlib import Path

import numpy as np

import audit_m5_guided_station_depth_v1 as prior
from replay_cell_v2 import ROOT, digest, load, write

work = prior.work
ID = 'm5_guided_station_depth_v2'
STUDY = {
    'prior_decision_sha256': '1640b42be61630aca3519bede3f9d525287ba40bcaaedef272d102658986add3',
    'high_predictions_sha256': prior.STUDY['source_predictions_sha256'],
    'phases': ['align3','advance3','closure3'],
    'new_seeds': [201,202,203,204,205,206],
    'sigma_m': .0005,
    'maximum_depth_disagreement_m': prior.STUDY['maximum_row_fit_disagreement_m'],
    'scope': 'Same sealed RGB-D, new noise draws, no evaluation on previously used seeds in this version.',
    'procedure': 'Original four-face junction, then identical two-row fit on columns 9 and 14 of row 9, '
                 'with no pooled fallback at either station. All four row 8/9 stations retain the '
                 'native error threshold. Current front must pass existing lateral bounds; stale front '
                 'must abstain. Removing either adjacent row must reject the corresponding station. '
                 'Paired fresh noise draws are not independent scene runs. All these gates must pass '
                 'before a passive +3 degree return-pose capture.',
    'authorizes_motion': False,
}
ROW = 9
COLUMNS = {9:0,14:6}


def split_target(labels, depth, f, far, contacts, col):
    lane = COLUMNS[col]
    pp = np.array(depth.shape[::-1])/2
    initial = work._station(labels,depth,contacts,ROW,lane,pp,f,far)
    if initial is None:
        return dict(reason='original junction not verified')
    uv,_ = initial
    a = (ROW-1)*8+lane
    fits = [prior.by_row_range(labels,depth,far,f,uv,pp,c) for c in ((a,a+1),(a+8,a+9))]
    if any(q is None for q in fits):
        return dict(reason='missing independent row fit',fits=fits)
    values,weights = np.asarray(fits).T
    if np.ptp(values)>STUDY['maximum_depth_disagreement_m']:
        return dict(reason='row depths disagree',fits=fits)
    depth_at_junction = 1./np.average(1./values,weights=weights)
    return dict(camera_m=(prior._ray(uv,pp,f)*depth_at_junction).tolist(),fits=fits)


def predict(labels, depth, f, far, R, t, front, direction, normal, current, spec):
    native = work.stations(labels,depth,f,far,R,t)
    modified = {row:points.copy() for row,points in native.items()}
    modified[ROW] = {}
    contacts = work._contacts(labels,depth,far)
    fits = {}
    for col in COLUMNS:
        q = fits[col] = split_target(labels,depth,f,far,contacts,col)
        if 'camera_m' in q:
            modified[ROW][col] = (R@q['camera_m']+t).tolist()

    def replay(stations):
        g = work.lateral_front(stations,front,direction,normal,current,spec)
        return dict(stations=stations,correction=g,controls={})

    return dict(pooled=replay(native),symmetric=replay(modified),depth_fits=fits)


def ablate(labels, depth, f, far):
    results = {}
    for col,lane in COLUMNS.items():
        a = (ROW-1)*8+lane
        for name,codes in (('previous',(a,a+1)),('next',(a+8,a+9))):
            z = np.where(np.isin(labels,codes),np.nan,depth)
            contacts = work._contacts(labels,z,far)
            results[f'{col}_{name}'] = 'camera_m' not in split_target(labels,z,f,far,contacts,col)
    return results


def run(out, frames, refs):
    source = ROOT/'validation/task'/prior.ID/'predictions.json'
    work.require(source,STUDY['high_predictions_sha256'])
    anchor = ROOT/'validation/task/m5_guided_station_depth_v1/decision.json'
    work.require(anchor,STUDY['prior_decision_sha256'])
    sealed = load(source)
    plan = ROOT/load(prior.PLAN)['native_plan']
    spec = load(plan)
    lineage = work.ARCHIVE/'decision.json'
    work.require(lineage,spec['capture_source_sha256'])
    frozen = load(lineage)
    out.mkdir(exist_ok=False)
    reg = out/'registration.json'
    files = (Path(__file__).resolve(),Path(prior.__file__),Path(work.__file__),prior.PLAN,plan,
             *(ROOT/'scripts/vision'/f for f in ('indexed_reference.py','bilateral_surface.py',
                                                'm5_retained_print_v7.py')))
    write(reg,dict(protocol=STUDY,sources={p.relative_to(ROOT).as_posix():digest(p) for p in files}))
    forecasts,raw_paths = [],{}
    for view in spec['views']:
        for phase in STUDY['phases']:
            entry = sealed['views'][view][phase]
            ref = frozen['views'][view]['frames'][phase]
            raw = refs/view/'nominal'/ref['file']
            src = frames/view/'nominal'/entry['frame']['file']
            work.require(raw,ref['sha256'])
            work.require(src,entry['frame']['sha256'])
            raw_paths[view,phase] = raw
            with np.load(raw,allow_pickle=False) as f:
                front,direction,normal = (f[k] for k in ('fix_front','fix_direction','fix_normal'))
            with np.load(src,allow_pickle=False) as f:
                labels,z,R,t = work.decode(f['rgb']),f['depth'],f['cam_R'],f['cam_t']
                focal,far,tick = (f[k].item() for k in ('focal','far','tick'))
            for seed in (None,*STUDY['new_seeds']):
                noise = 0 if seed is None else np.random.default_rng(np.random.SeedSequence(
                    [seed,tick])).normal(0.,STUDY['sigma_m'],z.shape)
                measured = z+noise
                g = predict(labels,measured,focal,far,R,t,front,direction,normal,entry['current'],spec)
                tests = ablate(labels,measured,focal,far) if seed is None else {}
                forecasts.append(dict(view=view,phase=phase,seed=seed,current=entry['current'],
                                      frame_sha256=entry['frame']['sha256'],ablations=tests,**g))
    prediction = out/'predictions.json'
    write(prediction,dict(registration_sha256=digest(reg),forecasts=forecasts))
    scores = []
    bound = spec['qualification']['max_station_position_error_m']
    for e in forecasts:
        view,phase = e['view'],e['phase']
        row = {k:e[k] for k in ('view','phase','seed','current','ablations')}
        for name in ('pooled','symmetric'):
            p = e[name]
            result = work.grade(p,raw_paths[view,phase],frozen['views'][view]['samples'][phase],spec)
            errors = result['station_errors_m']
            result.update(four_stations=all(errors.get(j,{}).get(col,np.inf)<=bound
                                            for j in (8,9) for col in COLUMNS),
                          current_geometry=bool(result['passed'] if e['current']
                                                else not p['correction']['valid']))
            row[name] = result
        scores.append(row)
    qualified = all(e['symmetric']['four_stations'] and e['symmetric']['current_geometry']
                    and all(e['ablations'].values()) for e in scores)
    write(out/'decision.json',dict(registration_sha256=digest(reg),predictions_sha256=digest(prediction),
                                   scores=scores,qualified=qualified,authorizes_motion=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out','frames','reference-frames'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    run(args.out,args.frames,args.reference_frames)
