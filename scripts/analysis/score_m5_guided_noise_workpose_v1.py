"""Score one sealed work-pose screen without granting any motion permit."""
import argparse
import math
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, digest, load, write
from score_m5_guided_noise_ik_margin_v1 import CASE, verify
from tool_pose import _MARGIN

ID = 'm5_guided_noise_workpose_v1'
PRIOR = 'm5_guided_noise_ik_margin_v1'
REF = ROOT/'validation/task'/PRIOR
SPEC = ROOT/f'config/task/{ID}.json'


def unit(v):
    v = np.asarray(v,dtype=float)
    n = np.linalg.norm(v)
    if v.shape!=(3,) or not np.isfinite(v).all() or n<=0:
        raise ValueError('invalid visual axis')
    return v/n


def grade(p,row,original,cut,plan):
    margin,offset = row['required_yaw_margin_deg'],row['offset_mm']
    direction,lateral = unit(p['axis']),unit(p['lateral'])
    target = np.asarray(p['target_base_m'])+.001*offset*lateral
    if not np.allclose(target,row['target_m'],atol=1e-12,rtol=0):
        raise ValueError('candidate target did not match its lateral offset')
    lo,hi = np.asarray(p['lo'])+_MARGIN,np.asarray(p['hi'])-_MARGIN
    lower,upper = lo.copy(),hi.copy()
    lower[0] += margin
    upper[0] -= margin
    if not np.array_equal(np.clip(original['results'][0]['q'],lower,upper),row['seed_q']):
        raise ValueError('candidate seed changed')
    ans = dict(offset_mm=offset,required_yaw_margin_deg=margin,error=row['error'])
    if row['error'] is not None:
        return dict(ans,native_residuals_pass=False,tight_residuals_pass=False,
                    predicted_align_pass=False,predicted_stencil_pass=False,qualified=False)
    q,tcp = np.array(row['q']),np.array(row['tcp'])
    if (q.shape!=(6,) or tcp.shape!=(3,4) or not np.isfinite(q).all() or not np.isfinite(tcp).all()
            or not np.all((q>=lower-1e-12)&(q<=upper+1e-12)) or not 0<row['nfev']<=plan['max_nfev']):
        raise ValueError('dry candidate outside registered bounds')
    dz = np.linalg.norm(tcp[:,3]-target)
    a = math.acos(float(np.clip(tcp[:,p['axis_col']]@direction,-1,1)))
    b = math.acos(float(np.clip(abs(tcp[:,p['hinge_col']]@lateral),0,1)))
    if not np.allclose((dz,a,b),(row['pos_err_m'],row['axis_rad'],row['hinge_rad']),atol=1e-12,rtol=0):
        raise ValueError('dry FK residuals changed')
    current = np.asarray(p['current_tcp'])
    front,tip = np.asarray(p['front']),np.asarray(p['tip'])
    rot = tcp[:,:3]@current[:,:3].T
    moved_tip = tcp[:,3]+rot@(tip-current[:,3])
    jaw,hinge = unit(rot@p['jaw']),unit(rot@p['opening'])
    rel = front-moved_tip
    gap = float(rel@direction)
    cross = float(np.linalg.norm(np.cross(rel,jaw)))
    cos_tol = math.cos(math.radians(cut['vision_axis_tolerance_deg']))
    jaws_cos,hinge_cos = float(jaw@direction),float(abs(hinge@lateral))
    align = max(cross,abs(gap-.001))<=cut['align_tolerance_m'] and min(jaws_cos,hinge_cos)>=cos_tol
    native = bool(dz<.0002 and max(a,b)<.02)
    tight = bool(dz<.00015 and max(a,b)<.015)
    if native!=(row['clear'] is not None and row['at_front'] is not None):
        raise ValueError('stencil is not from a residual-qualified pose')
    stencil = native and row['clear']>=13 and row['at_front']>=2
    return dict(ans,q=q.tolist(),yaw_slack_deg=float(min(q[0]-lo[0],hi[0]-q[0])),position_error_mm=float(dz*1000),
                axis_rad=a,hinge_rad=b,predicted_gap_mm=gap*1000,predicted_cross_track_mm=cross*1000,
                predicted_jaw_cos=jaws_cos,predicted_hinge_cos=hinge_cos,
                clear=row['clear'],at_front=row['at_front'],native_residuals_pass=native,tight_residuals_pass=tight,
                predicted_align_pass=align,predicted_stencil_pass=stencil,qualified=tight and align and stencil)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    plan = load(SPEC)
    run,lock = a.out/(CASE+'.json'),a.out/'registration.json'
    r,reg,old = load(run),load(lock),load(REF/(CASE+'.json'))
    if (reg['policy']!=ID or r['registration_sha256']!=digest(lock)
            or any(digest(ROOT/k)!=v for group in (plan['pins'],reg['sources']) for k,v in group.items())
            or r['error'] or r['cleanup_error']):
        raise ValueError('incomplete or unregistered work-pose screen')
    keys = ('case','scenario','config','observations','log','transitions','ticks','final_state','reason',
            'structure_sha256','structure_file','actual_closed','actual_ready','strict_truth',
            'attempts_camera','truth_purposes','controller_sha256')

    def baseline(rows):
        return [e for e in rows if e['event'] not in ('fault_trace_margin_probe','fault_trace_workpose_probe')
                and not (e['event']=='fault_trace_fk_refused' and not e['in_solve'] and e['tick']==plan['tick'])]

    base = baseline(r['events'])
    if any(r[k]!=old[k] for k in keys) or base!=baseline(old['events']):
        raise ValueError('original noisy trajectory did not reproduce')
    for folder in (a.out,REF):
        verify(folder,r['structure_file'],r['structure_sha256'])
    frames = {}
    for e in base:
        if e['event'] in ('fault_trace_working_frame','retained_coded_exposure','guided_prefix_review'):
            name,sha = e['file'],e.get('sha256') or e['frame_sha256']
            for folder in (ID,PRIOR):
                verify(a.frames/(folder+'_'+CASE),name,sha)
            frames[name] = sha
    probes = [e for e in r['events'] if e['event']=='fault_trace_workpose_probe']
    original = next(e for e in old['events'] if e['event']=='fault_trace_margin_probe')
    if len(probes)!=1 or probes[0]['tick']!=plan['tick']:
        raise ValueError('wrong probe tick or count')
    e = probes[0]
    if (e['target_base_m']!=original['target_m']
            or not np.allclose(e['axis'],original['axis'],atol=1e-14,rtol=0)
            or not np.allclose(e['lateral'],original['hinge'],atol=1e-14,rtol=0)
            or (e['axis_col'],e['hinge_col'])!=(original['axis_col'],original['hinge_col'])):
        raise ValueError('original target geometry changed')
    camera = r['config']['perception']['camera_pose_error']
    if camera['rot_deg']!=0. or camera['trans_m']!=0.:
        raise ValueError('visual and kinematic pose transport requires the noiseless camera pose')
    if [(row['offset_mm'],row['required_yaw_margin_deg']) for row in e['results']]!=[
            (o,m) for o in plan['offsets_mm'] for m in plan['yaw_margin_deg']]:
        raise ValueError('screen schedule changed')
    rows = [grade(e,row,original,r['config']['cut'],plan) for row in e['results']]
    result = dict(registration_sha256=digest(lock),run_sha256=digest(run),scorer_sha256=digest(Path(__file__)),
                  matched_native_trajectory=True,frames=frames,structure_sha256=r['structure_sha256'],
                  terminal=dict(state=r['final_state'],reason=r['reason'],closed=r['actual_closed'],ready=r['actual_ready']),
                  qualified_count=sum(v['qualified'] for v in rows),rows=rows,
                  interpolation_or_wrist_collision_qualified=False,authorizes_motion=False)
    write(a.out/'decision.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
