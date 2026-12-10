"""Compare paired 70 degree exposures without substituting stale front evidence."""
import argparse
from pathlib import Path

import numpy as np

import audit_m5_guided_work_stations_v1 as work
from capture_m5_guided_work_station_sampling_v1 import ID, NATIVE_ARCHIVE, PLAN
from replay_cell_v2 import ROOT, digest, load, write


def contacts_at_row(path, row):
    with np.load(path,allow_pickle=False) as f:
        labels,z,far = work.decode(f['rgb']),f['depth'],f['far'].item()
    contacts = work._contacts(labels,z,far)
    result = {}
    for col,lane in ((9,0),(14,6)):
        a = (row-1)*8+lane
        codes = (a,a+1,a+8,a+9)
        result[col] = [len(contacts.get((codes[i],codes[j]),()))
                       for i,j in ((0,1),(2,3),(0,2),(1,3))]
    return result


def audit(out, frames, reference_frames):
    plan = load(PLAN)
    spec = load(ROOT/plan['native_plan'])
    source = work.ARCHIVE/'decision.json'
    work.require(source,spec['capture_source_sha256'])
    frozen = load(source)
    old_prediction,old_decision = (NATIVE_ARCHIVE/f'{k}.json' for k in ('predictions','decision'))
    work.require(old_prediction,plan['native_predictions_sha256'])
    work.require(old_decision,plan['native_decision_sha256'])
    old = load(old_prediction)
    forecasts, raw_paths, identity = {}, {}, {}
    if any((out/f).exists() for f in ('predictions.json','decision.json')):
        raise FileExistsError('sealed outputs already exist')
    high_spec = dict(spec,optics=plan['candidate_optics'])
    for view in spec['views']:
        folder = out/view
        run_path = folder/'nominal.json'
        run, baseline = load(run_path),frozen['views'][view]
        ref_run = NATIVE_ARCHIVE/view/'nominal.json'
        work.require(ref_run,old['registrations'][view]['report_sha256'])
        reference = load(ref_run)
        reg = folder/'registration.json'
        work.require(reg,run['registration_sha256'])
        sealed = load(reg)
        if sealed['policy']!=ID+'/'+view or run['error'] or run['cleanup_error'] or run['scoring_errors']:
            raise ValueError('incomplete sampling collector')
        for path,h in sealed['sources'].items():
            work.require(ROOT/path,h)
        if any(run[k]!=reference[k] for k in (*baseline['identity_fields'],'structures')):
            raise ValueError('control trace differs')
        work.require(folder/run['structures']['final']['file'],run['structures']['final']['sha256'])
        frame_dir = frames/view/'nominal'
        manifest_path = frame_dir/'sampling_frames.json'
        manifest = load(manifest_path)
        if list(manifest)!=list(spec['stages'].values()):
            raise ValueError('missing required sampling exposure')
        identity[view] = dict(registration_sha256=digest(reg),manifest_sha256=digest(manifest_path),
                              report_sha256=digest(run_path))
        forecasts[view],raw_paths[view] = {},{}
        for key,phase in spec['stages'].items():
            tick = int(key)
            m,ref = manifest[phase],baseline['frames'][phase]
            native = old['views'][view][phase]
            if (m['tick']!=tick or m['raw_sha256']!=ref['sha256'] or
                    native['frame']['raw_sha256']!=m['raw_sha256']):
                raise ValueError('unmatched exposure across resolutions')
            image,raw = frame_dir/m['file'],reference_frames/view/'nominal'/ref['file']
            work.require(image,m['sha256'])
            work.require(raw,ref['sha256'])
            with np.load(image,allow_pickle=False) as im, np.load(raw,allow_pickle=False) as src:
                if any(not np.array_equal(im[k],src[k]) for k in ('cam_R','cam_t')):
                    raise ValueError('camera pose is not matched')
            raw_paths[view][phase] = raw
            pred = work.predict(image,raw,high_spec,tick)
            if pred['current']!=native['current']:
                raise ValueError('current-front status differs')
            forecasts[view][phase] = dict(frame=m,**pred)
            if phase.endswith('3'):
                forecasts[view][phase]['row9_contacts'] = contacts_at_row(image,9)
    pred_file = out/'predictions.json'
    write(pred_file,dict(registrations=identity,views=forecasts,authorizes_motion=False))
    scores = {}
    for view,frameset in forecasts.items():
        scores[view] = {}
        for phase,p in frameset.items():
            row = work.grade(p,raw_paths[view][phase],frozen['views'][view]['samples'][phase],spec)
            native = old['views'][view][phase]
            row.update(current=p['current'],native_paired_rows=[
                int(j) for j,s in native['stations'].items() if len(s)==2],high_paired_rows=[
                j for j,s in p['stations'].items() if len(s)==2],
                correct_stale_behavior=bool(p['current'] or not p['correction']['valid']))
            if phase.endswith('3'):
                bound = spec['qualification']['max_station_position_error_m']
                row['paired_target_stations_passed'] = all(
                    row['station_errors_m'].get(j,{}).get(col,np.inf)<=bound
                    for j in (8,9) for col in spec['columns'])
            scores[view][phase] = row
    rows = [r for view in scores.values() for r in view.values()]
    sampling = all(r['paired_target_stations_passed'] for r in rows if 'paired_target_stations_passed' in r)
    detailed = all((r['passed'] if r['current'] else r['correct_stale_behavior']) and r['negatives_passed']
                   for r in rows)
    write(out/'decision.json',dict(protocol_sha256=digest(PLAN),predictions_sha256=digest(pred_file),
                                   views=scores,station_sampling_passed=sampling,
                                   current_geometry_and_negatives_passed=detailed,
                                   all_phases_qualified=bool(sampling and detailed and
                                                             all(r['current'] for r in rows)),
                                   authorizes_motion=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out','frames','reference-frames'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    audit(a.out,a.frames,a.reference_frames)
