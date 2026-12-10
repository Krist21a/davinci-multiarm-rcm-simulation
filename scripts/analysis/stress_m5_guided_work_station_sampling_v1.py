"""Stress sealed high-sampling station depths, without re-estimating the raw front."""
import argparse
from pathlib import Path

import numpy as np

import audit_m5_guided_work_stations_v1 as work
from capture_m5_guided_work_station_sampling_v1 import ID, PLAN
from replay_cell_v2 import ROOT, digest, load, write

PROTOCOL = dict(scope=__doc__, sigma_m=.0005, seeds=[1,2,3],
                source_decision_sha256='92ced45e40508d33d17d691a5c0d635d138c7e095136c883f715cf3b14b6b7c9',
                source_predictions_sha256='f53a088816ffcdd3aee4e03533978a48c5d63bebf99dd28d8a335f4de750afff',
                noise='Independent Gaussian draws keyed by seed and tick, paired between views.',
                acceptance='No change to the inherited metric bounds. Each current-front sample must pass '
                           'the station and lateral metrics. All stale samples must abstain. Separately '
                           'require the four target stations on each third-bite frame as in the parent.',
                authorizes_motion=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out','frames','reference-frames'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    source = ROOT/'validation/task'/ID
    decision,prediction = (source/f'{k}.json' for k in ('decision','predictions'))
    for key,path in (('decision',decision),('predictions',prediction)):
        work.require(path,PROTOCOL[f'source_{key}_sha256'])
    old = load(prediction)
    spec = load(ROOT/load(PLAN)['native_plan'])
    baseline = work.ARCHIVE/'decision.json'
    work.require(baseline,spec['capture_source_sha256'])
    frozen = load(baseline)
    a.out.mkdir(exist_ok=False)
    reg = a.out/'registration.json'
    sources = (Path(__file__),PLAN,ROOT/load(PLAN)['native_plan'],Path(work.__file__),
               ROOT/'scripts/vision/indexed_reference.py',ROOT/'scripts/vision/bilateral_surface.py',
               ROOT/'scripts/vision/m5_retained_print_v7.py')
    write(reg,dict(protocol=PROTOCOL,sources={f.relative_to(ROOT).as_posix():digest(f) for f in sources}))
    forecasts,refs = [],{}
    for view in spec['views']:
        for stamp,phase in spec['stages'].items():
            tick = int(stamp)
            original = frozen['views'][view]['frames'][phase]
            native = old['views'][view][phase]
            ref = a.reference_frames/view/'nominal'/original['file']
            path = a.frames/view/'nominal'/native['frame']['file']
            work.require(ref,original['sha256'])
            work.require(path,native['frame']['sha256'])
            refs[view,phase] = ref
            with np.load(ref,allow_pickle=False) as f:
                front,direction,normal = (f[k] for k in ('fix_front','fix_direction','fix_normal'))
            with np.load(path,allow_pickle=False) as f:
                labels,z,R,t = work.decode(f['rgb']),f['depth'],f['cam_R'],f['cam_t']
                focal,far = f['focal'].item(),f['far'].item()
            for seed in PROTOCOL['seeds']:
                rng = np.random.default_rng(np.random.SeedSequence([seed,tick]))
                measured = z+rng.normal(0,PROTOCOL['sigma_m'],z.shape)
                stations = work.stations(labels,measured,focal,far,R,t)
                correction = work.lateral_front(stations,front,direction,normal,native['current'],spec)
                forecasts.append(dict(view=view,phase=phase,seed=seed,current=native['current'],
                                      stations=stations,correction=correction,controls={}))
    pred = a.out/'predictions.json'
    write(pred,dict(registration_sha256=digest(reg),forecasts=forecasts))
    rows = []
    for e in forecasts:
        view,phase = e['view'],e['phase']
        row = work.grade(e,refs[view,phase],frozen['views'][view]['samples'][phase],spec)
        row.update(view=view,phase=phase,seed=e['seed'],current=e['current'],
                   correction_valid=e['correction']['valid'])
        if phase.endswith('3'):
            bound = spec['qualification']['max_station_position_error_m']
            row['paired_target_stations_passed'] = all(
                row['station_errors_m'].get(j,{}).get(c,np.inf)<=bound for j in (8,9) for c in spec['columns'])
        rows.append(row)
    passed = all((r['passed'] if r['current'] else not r['correction_valid'])
                 and r.get('paired_target_stations_passed',True) for r in rows)
    write(a.out/'decision.json',dict(predictions_sha256=digest(pred),rows=rows,
                                   qualified=passed,authorizes_motion=False))


if __name__=='__main__':
    main()
