"""Join verified v2.5 passive captures to offline material coordinates."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, digest, load, material_state, write
from capture_m5_guided_alignment_v2_5 import ARCHIVE, DECISION_SHA256, ID, STAGES


def require_hash(path, expected):
    if digest(path)!=expected:
        raise ValueError('changed artifact: '+str(path))


def unit(a):
    n = np.linalg.norm(a)
    if not np.isfinite(n) or n<1e-9:
        raise ValueError('degenerate local axis')
    return a/n


def score_frame(path, tick):
    with np.load(path,allow_pickle=False) as z:
        state = material_state(z['edges'])
        row = state['prefix_rows']
        ns = z['nodes']
        left,right = np.moveaxis(ns[:,ns.shape[1]//2-1:ns.shape[1]//2+1,:],1,0)
        centers = (left+right)/2
        if row+1>=len(centers) or z['tick'].item()!=tick:
            raise ValueError('unexpected frame identity')
        front = centers[row]
        forward = unit(centers[row+1]-front)
        bank_vector = (right[row]-left[row])+(right[row+1]-left[row+1])
        lateral = unit(bank_vector-(bank_vector@forward)*forward)
        if lateral@z['sheet_u']<0:
            lateral = -lateral
        normal = unit(np.cross(lateral,forward))
        basis = np.array([forward,lateral,normal])
        actual_tip = z['tcp'][:,3]
        actual_jaw = unit(z['tcp'][:,z['jaw_axis_col'].item()])
        est_tip,est_jaw = z['visual_tip'],z['visual_jaw']
        estimate = z['fix_front']
        direct = z['visual_front']
        direction = z['fix_direction']
        def local(a):
            return (basis@a).tolist()
        def heading(a):
            q = basis@unit(a)
            return list(map(float,np.degrees([np.arctan2(q[1],q[0]),
                                             np.arctan2(q[2],np.hypot(q[0],q[1]))])))
        def project_off_axis(a):
            return a-(a@actual_jaw)*actual_jaw

        separation = front-actual_tip
        signed = project_off_axis(separation)
        result = dict(tick=tick,structure_prefix_rows=row,farthest_row_end=state['farthest_row_end'],
                      sim_time=z['sim_time'].item(),fix_tick=z['fix_tick'].item(),
                      center_m=front.tolist(),tcp_m=actual_tip.tolist(),actual_jaw=actual_jaw.tolist(),
                      material_basis=basis.tolist(),actual_front_minus_tip_m=local(separation),
                      actual_line_residual_m=local(signed),actual_cross_m=float(np.linalg.norm(signed)),
                      actual_heading_deg=heading(actual_jaw))
        if np.isfinite(direct).all() and np.isfinite(estimate).all():
            result['current_front_minus_fix_m'] = local(direct-estimate)
        if all(np.isfinite(a).all() for a in (estimate,est_tip,est_jaw,direction)):
            parts = dict(controller_front_minus_visual_tip_m=estimate-est_tip,
                         reference_front_minus_controller_front_m=front-estimate,
                         visual_tip_minus_actual_tip_m=est_tip-actual_tip)
            if not np.allclose(sum(parts.values()),separation,rtol=0,atol=1e-12):
                raise ValueError('residual decomposition does not close')
            result.update(position_components_m={k:local(v) for k,v in parts.items()},
                          line_components_m={k:local(project_off_axis(v)) for k,v in parts.items()},
                          visual_cross_m=float(np.linalg.norm(np.cross(estimate-est_tip,unit(est_jaw)))),
                          visual_heading_deg=heading(est_jaw),front_heading_deg=heading(direction))
    return result


def audit(out, frames):
    require_hash(ARCHIVE/'decision.json',DECISION_SHA256)
    rows = {}
    for view in ('original','plus3'):
        root = out/view
        capture_dir = frames/view/'nominal'
        source = ARCHIVE/view/'nominal.json'
        report_file = root/'nominal.json'
        ref, run = load(source), load(report_file)
        reg_file = root/'registration.json'
        require_hash(reg_file,run['registration_sha256'])
        registration = load(reg_file)
        for name, h in registration['sources'].items():
            require_hash(ROOT/name,h)
        if (registration['policy']!=ID+'/'+view or run['error'] or run['cleanup_error']
                or run['scoring_errors']):
            raise ValueError('incomplete capture: '+view)
        fields = ('config','observations','events','log','final_state','reason','actual_closed','actual_ready',
                  'attempts_camera','controller_sha256')
        if any(run[k]!=ref[k] for k in fields):
            raise ValueError('trajectory mismatch: '+view+': '+str([k for k in fields if run[k]!=ref[k]]))
        if run['structures']!=ref['structures']:
            raise ValueError('final structure seal changed: '+view)
        require_hash(root/run['structures']['final']['file'],run['structures']['final']['sha256'])
        manifest_path = capture_dir/'alignment_frames.json'
        manifest = load(manifest_path)
        if list(manifest)!=list(STAGES.values()):
            raise ValueError('incomplete phase manifest: '+view)
        samples = {}
        for tick,phase in STAGES.items():
            row = manifest[phase]
            if row['tick']!=tick or row['file']!=f'{tick:03d}_{phase}.npz':
                raise ValueError('phase manifest mismatch')
            path = capture_dir/row['file']
            require_hash(path,row['sha256'])
            sample = samples[phase] = score_frame(path,tick)
            if phase.startswith('closure'):
                event, = (e for e in run['events'] if e['event']=='closure' and e['tick']==tick)
                if (event['fix_age']!=0 or sample['fix_tick']!=tick or
                        abs(sample['actual_cross_m']-event['lateral_truth_m'])>1e-10):
                    raise ValueError('closure scorer identity changed: '+phase)
        motions = []
        for i in (1,2,3):
            a,b = (samples[f'{p}{i}'] for p in ('advance','closure'))
            dp = np.asarray(b['tcp_m'])-a['tcp_m']
            df = np.asarray(b['center_m'])-a['center_m']
            motions.append(dict(bite=i,tcp_delta_in_start_material_basis_m=(
                np.asarray(a['material_basis'])@dp).tolist(),
                material_front_drift_in_start_material_basis_m=(np.asarray(a['material_basis'])@df).tolist()))
        rows[view] = dict(reference_sha256=digest(source),capture_sha256=digest(report_file),
                          registration_sha256=digest(reg_file),identity_fields=fields,frames=manifest,
                          manifest_sha256=digest(manifest_path),samples=samples,advance_motion=motions)
    write(out/'decision.json',dict(scope=__doc__,scorer_sha256=digest(Path(__file__)),
                                   basis_order=['forward','lateral','normal'],views=rows,authorizes_motion=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out','frames'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    audit(args.out,args.frames)
