"""Compare sealed bite commands, structural labels and narrow evidence. Offline only."""
import argparse
from itertools import groupby
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, digest, load, material_state, write
import m5_guided_bank_corridor_v4 as reader

V2 = 'm5_guided_benchmark_v2'
EXACT = 'm5_guided_10mm_terminal_online_v1'
PRE = 'm5_guided_view_preflight_v2_5'
CASES = {
    'historical_9': (V2, 'nominal', V2+'_nominal'),
    'historical_10': (EXACT, 'nominal', EXACT),
    **{view+'_'+case: (PRE+'/'+view, case, PRE+'/'+view+'/'+case)
       for view in ('original','plus3') for case in ('nominal','exact_10mm')},
}


def checked(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError('changed seal: '+str(path))
    return actual


def optical_geometry(path, sigma):
    with np.load(path,allow_pickle=False) as f:
        rgb,z,far = f['rgb'],f['measured'],f['far'].item()
        if sigma!=0 or not np.array_equal(z,f['depth']) or not np.isclose(
                float(f['hfov_rad']),np.deg2rad(20),rtol=0,atol=1e-6):
            raise ValueError('expected native no-noise narrow exposure')
        camera = dict(R=f['cam_R'].tolist(),t=f['cam_t'].tolist())
    result = reader.measure(rgb,z,far=far,sigma=sigma)
    ink = reader.inks(rgb)
    y,x = np.where(ink>=0)
    offset = np.array([y.min(),x.min()])
    roi = np.s_[y.min():y.max()+1,x.min():x.max()+1]
    bank,z = ink[roi],z[roi]
    cap,face = reader.decode(rgb[roi])
    good = np.isfinite(z)&(z>0)&(z<far*.999)
    detail = {}
    for row in (7,8):
        record,proof = reader.read_row(row,bank,cap,face,z,good,offset,sigma)
        d = dict(native_row=record,final_row_status=result['rows'][row]['status'])
        if proof is not None:
            _,_,line,ceil = proof
            p = tuple(line.T)
            codes = face[p]
            lo,hi = sorted(record['flank_depth_m'])
            measured = good[p]
            centre = measured&np.isin(codes,(2*row,2*row+1))&(z[p]>=lo-.001)&(z[p]<=hi+.001)
            deep = measured&(bank[p]<0)&(cap[p]<0)&(codes<0)&(z[p]>ceil+.002)
            if (int(centre.sum()),int(deep.sum()))!=(record['center'],record['deep']):
                raise ValueError('sample attribution does not reproduce the reader')
            classes = np.full(len(line),'unresolved',dtype='<U12')
            classes[deep] = 'deep'
            classes[centre] = 'center'
            corridor_depth = good&(z>=lo-.001)&(z<=hi+.001)
            patches = []
            for code in (2*row,2*row+1):
                m = corridor_depth&(face==code)
                blocks = m[:-1,:-1]&m[1:,:-1]&m[:-1,1:]&m[1:,1:]
                patches.append(dict(code=code,chord=int((centre&(codes==code)).sum()),
                                    crop_pixels=int(m.sum()),crop_blocks_2x2=int(blocks.sum())))
            d.update(chord_runs=[[k,len(list(g))] for k,g in groupby(classes.tolist())],
                     flank_compatible_face_pixels=patches)
        detail[str(row)] = d
    return dict(verdict=result['verdict'],prefix_mm=result['prefix_mm'],reason=result['reason'],
                states=[r['status'] for r in result['rows']],rows=detail,camera=camera)


def audit(folder, case, frames, optical_cache):
    reg = folder/'registration.json'
    rpath = folder/(case+'.json')
    r = load(rpath)
    checked(reg,r['registration_sha256'])
    if r['error'] or r['cleanup_error']:
        raise ValueError('incomplete run: '+str(rpath))
    events,obs = r['events'],r['observations']
    bites,reserves = ([e for e in events if e['event']==name] for name in ('closure','advance_reserve'))
    if len(bites)!=3 or len(reserves)!=3:
        raise ValueError('expected three paired closures: '+str(rpath))
    records = []
    for index,(c,a) in enumerate(zip(bites,reserves,strict=True)):
        first = next(o for o in obs if o['tick']>c['tick'])
        at = next(o for o in obs if o['tick']==c['tick'])
        if not a['tick']<c['tick']<first['tick']:
            raise ValueError('advance/closure ordering changed')
        if index and a['tick']<=bites[index-1]['tick']:
            raise ValueError('ambiguous advance pairing')
        # Report only joint command increments, not an unrecorded TCP displacement.
        by_tick = {e['tick']:e for e in events[:events.index(a)]
                   if e['event']=='guided_v21_set_tool_pose' and e['accepted']}
        advance = next((e for e in events if e['event']=='guided_v21_set_tool_pose'
                        and e['tick']==a['tick'] and e['state']=='CUT' and e['accepted']),None)
        prior = by_tick[max(by_tick)] if by_tick else None
        records.append(dict(advance_tick=a['tick'],closure_tick=c['tick'],commanded_m=a['commanded_m'],
                            native_budget_m=a['native_budget_m'],visual_progress_at_closure_m=at['cut_progress_m'],
                            structural_prefix_before_m=at['cut_length_m'],
                            structural_prefix_after_m=first['cut_length_m'],
                            first_post_closure_tick=first['tick'],
                            lateral_truth_m=c['lateral_truth_m'],fix_age=c['fix_age'],
                            commanded_joint_insertion_delta_m=advance['q'][2]-prior['q'][2]
                            if advance and prior else None))
    struct = r.get('structures',{}).get('final') or dict(
        file=r['structure_file'],sha256=r['structure_sha256'])
    struct_path = folder/struct['file']
    checked(struct_path,struct['sha256'])
    with np.load(struct_path,allow_pickle=False) as z:
        state = material_state(z['edges'])
    pictures = []
    for event in events:
        if event['event'] not in ('guided_v2_optical','guided_v21_optical'):
            continue
        logs = [x for x in events if x['event']=='guided_prefix_review' and x['tick']==event['tick']
                and x['file']==event['file'] and x['physically_closed']]
        if len(logs)!=1 or logs[0]['noise_sigma_m']!=event['sigma']:
            raise ValueError('expected one closed camera exposure')
        path = frames/event['file']
        frame_hash = checked(path,logs[0]['frame_sha256'])
        if frame_hash not in optical_cache:
            optical_cache[frame_hash] = optical_geometry(path,event['sigma'])
        geometry = optical_cache[frame_hash]
        if (event['verdict'],event['prefix_mm'])!=(geometry['verdict'],geometry['prefix_mm']):
            raise ValueError('frozen v4 does not reproduce this optical decision')
        label = next(o['cut_length_m'] for o in obs if o['tick']==event['tick'])
        pictures.append(dict(tick=event['tick'],file=event['file'],frame_sha256=frame_hash,
                             structural_prefix_at_tick_m=label,evidence=geometry))
    if len(pictures)!=2:
        raise ValueError('expected one intermediate and one final optical verdict')
    return dict(report=rpath.relative_to(ROOT).as_posix(),report_sha256=digest(rpath),
                registration_sha256=digest(reg),structure_sha256=struct['sha256'],
                structure=state,bites=records,narrow=pictures)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out','frames'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    cache = {}
    rows = {k:audit(ROOT/'validation/task'/d,case,a.frames/view,cache)
            for k,(d,case,view) in CASES.items()}
    reference = rows['historical_9']['narrow'][0]['evidence']['camera']
    for row in rows.values():
        for shot in row['narrow']:
            camera = shot['evidence']['camera']
            delta = np.asarray(camera['R'])@np.asarray(reference['R']).T
            shot['camera_delta_from_historical_9_below'] = dict(
                translation_m=float(np.linalg.norm(np.asarray(camera['t'])-reference['t'])),
                rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1)))))
    a.out.mkdir(exist_ok=False)
    write(a.out/'diagnosis.json',dict(scope=__doc__,source_sha256={
        p.relative_to(ROOT).as_posix():digest(p) for p in
        (Path(__file__).resolve(),Path(reader.__file__),ROOT/'scripts/task/seam_topology.py')},
        cases=rows,authorizes_motion=False))


if __name__=='__main__':
    main()
