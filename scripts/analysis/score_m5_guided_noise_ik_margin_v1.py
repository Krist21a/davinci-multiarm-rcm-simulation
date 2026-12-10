"""Verify the sealed native noise trajectory and independently score dry FK poses."""
import argparse
import math
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, digest, load, write
from tool_pose import _MARGIN

ID = 'm5_guided_noise_ik_margin_v1'
CASE = 'depth_noise_0p5'
OLD = 'm5_guided_disturbance_fault_trace_v1'
REF = ROOT/'validation/task'/OLD
DRY = ROOT/'validation/task/m5_guided_disturbance_dry_diagnostic_v1'
SPEC = ROOT/f'config/task/{ID}.json'


def verify(folder,name,sha):
    p = folder/name
    if p.name!=name or digest(p)!=sha:
        raise ValueError(f'unsealed file: {p}')


def score_pose(e,row,original,plan):
    m = row['required_yaw_margin_deg']
    lower,upper = np.array(original['lo'])+_MARGIN,np.array(original['hi'])-_MARGIN
    lower[0] += m
    upper[0] -= m
    seed = np.clip(np.array(original['variants'][0]['result']['q']),lower,upper)
    if not np.array_equal(seed,row['seed_q']):
        raise ValueError('unregistered diagnostic seed')
    if row['error'] is not None:
        return dict(required_yaw_margin_deg=m,error=row['error'],native_residuals_pass=False,
                    extra_headroom_pass=False,passes_stencil=False)
    q,pose = np.array(row['q']),np.array(row['tcp'])
    if (q.shape!=(6,) or pose.shape!=(3,4) or not np.isfinite(q).all() or not np.isfinite(pose).all()
            or not np.all((q>=lower-1e-12)&(q<=upper+1e-12))
            or not 0<row['nfev']<=plan['least_squares_max_nfev']):
        raise ValueError('out-of-envelope diagnostic pose')
    position = float(np.linalg.norm(pose[:,3]-e['target_m']))
    axis = math.acos(float(np.clip(pose[:,e['axis_col']]@e['axis'],-1,1)))
    hinge = math.acos(float(np.clip(abs(pose[:,e['hinge_col']]@e['hinge']),0,1)))
    if not np.allclose((position,axis,hinge),(row['pos_err_m'],row['axis_err_rad'],row['hinge_err_rad']),
                       rtol=0,atol=1e-12):
        raise ValueError('FK residual did not reproduce')
    yaw = float(min(q[0]-(original['lo'][0]+_MARGIN[0]),(original['hi'][0]-_MARGIN[0])-q[0]))
    native = position<.0002 and max(axis,hinge)<.02
    opt = plan['diagnostic_residual_scale']
    extra = (native and yaw>=.25-1e-12 and position<opt['position_m'] and max(axis,hinge)<opt['axis_rad'])
    stencil = native and row['clear'] is not None and row['clear']>=13 and row['at_front']>=2
    return dict(required_yaw_margin_deg=m,yaw_slack_deg=yaw,position_mm=position*1000,axis_rad=axis,
                hinge_rad=hinge,clear=row['clear'],at_front=row['at_front'],q=q.tolist(),
                native_residuals_pass=bool(native),extra_headroom_pass=bool(extra),passes_stencil=bool(stencil),
                error=None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    plan,lock = load(SPEC),load(a.out/'registration.json')
    r,prior = load(a.out/(CASE+'.json')),load(REF/(CASE+'.json'))
    if (lock['policy']!=ID or r['registration_sha256']!=digest(a.out/'registration.json')
            or any(digest(ROOT/k)!=v for group in (plan['pins'],lock['sources']) for k,v in group.items())
            or r['error'] or r['cleanup_error']):
        raise ValueError('unregistered or incomplete dry screen')
    keys = ('case','scenario','config','observations','log','transitions','ticks','final_state',
            'reason','structure_sha256','structure_file','actual_closed','actual_ready',
            'strict_truth','attempts_camera','truth_purposes','controller_sha256')
    cleaned = [e for e in r['events'] if e['event']!='fault_trace_margin_probe'
               and not (e['event']=='fault_trace_fk_refused' and not e['in_solve'] and e['tick']==plan['tick'])]
    if any(r[k]!=prior[k] for k in keys) or cleaned!=prior['events']:
        raise ValueError('original noise trajectory changed')
    for folder in (a.out,REF):
        verify(folder,r['structure_file'],r['structure_sha256'])
    for e in cleaned:
        if e['event'] in ('fault_trace_working_frame','retained_coded_exposure','guided_prefix_review'):
            for folder in (OLD,ID):
                verify(a.frames/(folder+'_'+CASE),e['file'],e.get('sha256') or e['frame_sha256'])
    archived = load(DRY/'diagnosis.json')['dry_ik'][CASE]['targets']
    probes = [e for e in r['events'] if e['event']=='fault_trace_margin_probe']
    if len(probes)!=3 or len(archived)!=3:
        raise ValueError('unregistered target count')
    trials = []
    for i,(e,old) in enumerate(zip(probes,archived,strict=True),1):
        if (e['tick']!=plan['tick'] or old['target_m']!=e['target_m']
                or [v['required_yaw_margin_deg'] for v in e['results']]!=plan['yaw_margin_deg']):
            raise ValueError('dry target identity or schedule changed')
        trials.extend(dict(target=i,**score_pose(e,v,old,plan)) for v in e['results'])
    result = dict(registration_sha256=r['registration_sha256'],scorer_sha256=digest(Path(__file__)),
                  original_trajectory_matched=True,results=trials,
                  native_pose_count=sum(v['native_residuals_pass'] for v in trials),
                  extra_headroom_count=sum(v['extra_headroom_pass'] for v in trials),
                  combined_headroom_and_stencil_count=sum(v['extra_headroom_pass'] and v['passes_stencil']
                                                           for v in trials),
                  interpolation_or_wrist_collision_qualified=False,authorizes_motion=False)
    write(a.out/'decision.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
