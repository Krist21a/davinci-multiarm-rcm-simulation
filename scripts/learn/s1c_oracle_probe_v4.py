"""First, write-once v4 qualification. No detector inference, training, or evaluation-split frames."""
from collections import Counter

import numpy as np

from check_raster_alignment_v3_1 import pose
from diag_bias_and_gates_v3_2 import EPISODES, cohort
from markerless_tool_reader_v2 import articulated
from raster_v3_1 import Jaws, STORE
from s1c_oracle_probe_v3 import scorer_visibility
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import io, data
from tcp_occlusion_gate_v1_3 import alignment, gate, surface, valid

SIGNED = '993b56aaa1f2d8f6a03490cef737e5fec543d2ddff7bd5e7e68a4789945cd6df'
RUN = io.ROOT/'s1c_detector_v4'
CACHE = STORE.parent/'_s1c_detector_v4'
RELEASE = RUN/'release_criteria.json'
PROOF = RUN/'oracle_probe_v4.json'
SHIFTS = dict(identity=0.,plus=.0008,minus=-.0008)
SURFACE_REASONS = ('surface_median_bias','surface_spread')


def bind(split='D_train'):
    err.bind(split)
    spec = io.read(data.checked(data.PROTOCOL_PATH.with_name('markerless_stage1_v1_3.json'),SIGNED))
    if not spec['status'].startswith('REGISTERED'):
        raise ValueError('unregistered v1.3')
    for key,rel in spec['predecessors'].items():
        if key.endswith('_path'):
            data.checked(data.REPO/rel,spec['predecessors'][key[:-5]+'_sha256'])
    return spec


def oracle_decision(views):
    if set(views)!=set(data.VIEWS):
        return False
    for view,d in views.items():
        clear,noise,blocked = (d[k] for k in ('clear_all','clear_1mm','depth_blocked'))
        threshold = 85 if view=='main' else 95
        if (clear['n']!=253 or noise['n']!=134 or blocked['n']!=18 or
                blocked['identity'].get('ok',0)!=0 or any(100*s['identity'].get('ok',0)<threshold*s['n']
                for s in (clear,noise)) or any(5*sum(clear[k].get(r,0) for r in SURFACE_REASONS)<=4*clear['n']
                for k in ('plus','minus'))):
            return False
    return True


def summarize(rows):
    clear = [r for r in rows if r['visibility']=='coarse_clear']
    groups = dict(clear_all=clear,clear_1mm=[r for r in clear if r['sigma_m']==.001],
                  depth_blocked=[r for r in rows if r['visibility']=='depth_blocked'])
    return {k:dict(n=len(rs),**{shift:dict(Counter(r[shift]['first_reason'] for r in rs)) for shift in SHIFTS},
                   surface_alone={shift:dict(Counter(r[shift]['surface']['reason'] for r in rs)) for shift in SHIFTS})
            for k,rs in groups.items()}


def require_oracle():
    proof = io.read(PROOF)
    reg = io.read(data.checked(RELEASE,proof['registration_sha256']))
    if reg['amendment_sha256']!=SIGNED or not proof['passed'] or not oracle_decision(proof['views']):
        raise PermissionError('v4 oracle did not qualify')
    for n,h in reg['source_sha256'].items():
        data.checked(io.HERE/n,h)
    return reg


def main():
    spec = bind()
    eps = cohort()
    if len(eps)!=16 or sum(len(e[4]) for e in eps)!=271:
        raise ValueError('wrong oracle cohort')
    cad = io.cutter(CACHE.parent)
    mesh = Jaws(cad)
    tips_local = np.stack([cad[k+'_V'][np.argmax(cad[k+'_V'][:,1])] for k in ('jaw_plus','jaw_minus')])
    RUN.mkdir(exist_ok=False)
    io.write(RELEASE,dict(amendment_sha256=SIGNED,predecessors=spec['predecessors'],
        held_out=sorted(EPISODES),train=sorted(set(range(320))-set(EPISODES)),
        oracle='True jaw-only CAD; rank assumed 7 (oracle pose). Both optical masks fixed at identity. '
        'Move the entire tool including TCP and both tips in camera Z. Use actual first veto from the full '
        'gate; isolated surface rejections separately reported, never counted toward release. Full identity '
        '>=85% Main / >=95% HD on clear_all and clear_1mm, bias/spread first >80% for each sign/view; '
        'zero explicit blocked accepted, with exact 253/134/18 denominators.',
        detector='No gradient on any held-out episode. Train from scratch, one shared stereo/monocular model '
        'per view. Fixed final epoch, no model selection from held-out labels. Calibrate per-view monocular '
        'coordinate sigma only after both checkpoints frozen; report all four domains. The 16 episodes '
        'are out of gradient training but already used for design and sigma calibration; not independent H1.',
        dcal='Joint release only. All domains 18/18 blocked rejected. Each stereo >=80% clear coverage, '
        '>2mm rate <5%, abs(median signed dZ)<0.20mm. Each FK >=85% clear coverage, p50<1.2mm, >2mm '
        'rate <5% (compare to v3.1). Also require FK sigma not above its signed diagnostic 32-point '
        'p90 pixel budget for 1.5mm Z with angle-only priors (development target, not a G2 definition). '
        'Any failure blocks all D_cal. If qualified: single write-once frozen evaluation; no other split.',
        source_sha256=io.sources('s1c_oracle_probe_v4.py','../vision/tcp_occlusion_gate_v1_3.py',
                                 '../vision/tcp_occlusion_gate_v1_2.py','../vision/tcp_occlusion_gate_v1_1.py',
                                 'raster_v3_1.py','raster_v3_1.cpp','diag_bias_and_gates_v3_2.py',
                                 'check_raster_alignment_v3_1.py','render_twin_unprinted.py')))
    rows = {v:[] for v in data.VIEWS}
    for ix,folder,_,ref,frames,_ in eps:
        for i,r in enumerate(frames):
            with np.load(data.checked(folder/r['name'],r['sha256']),allow_pickle=False) as f:
                a = {k:f[k] for k in ('rgb','depth','cam_R','cam_t','intrinsics','hd_rgb','hd_depth','hd_cam_R',
                                       'hd_cam_t','hd_intrinsics','label_jaw_rad','label_yaw_M','label_tcp_M')}
            for v,p in zip(data.VIEWS,('','hd_')):
                tcp,vis = scorer_visibility(a,p)
                rgb,raw,intr = a[p+'rgb'],a[p+'depth'],a[p+'intrinsics']
                crop,k = data.native_crop(intr)
                _,z,_ = data.make_stream_rgbd(rgb,raw,intr,r['sigma_m'],r['rgbd_seed'])
                A,b,jaw = pose(a,p)
                tips = articulated(tips_local,np.array([1,-1]),cad['hinge_Y'],jaw)@A.T+b
                row = dict(index=ix,frame=r['name'],sha256=r['sha256'],loaded=i>=ref,sigma_m=r['sigma_m'],visibility=vis)
                for name,dz in SHIFTS.items():
                    delta = np.array([0.,0.,dz])
                    rz = mesh.render(A,b+delta,jaw,k)
                    if name=='identity':
                        amodal = np.isfinite(rz)&(rz>0)
                        visible = amodal&valid(raw[crop],intr[3])&(abs(raw[crop].astype(float)-rz)<=.0005)
                    reason = gate(rgb,z,intr,tcp+delta,tips+delta,visible,amodal,rz,rank=7,surface_crop=crop)
                    row[name] = dict(first_reason=reason,surface=surface(z[crop],visible,rz,intr[3]),
                                     alignment=alignment(visible,amodal,rz))
                rows[v].append(row)
    views = {v:summarize(rs) for v,rs in rows.items()}
    passed = oracle_decision(views)
    io.write(PROOF,dict(registration_sha256=data.sha(RELEASE),passed=passed,views=views,frames=rows,
                        raw_depth_role='oracle truth mask and scoring only; all gate inputs use registered decoded z'))
    print('oracle_passed',passed,views,flush=True)
    if not passed:
        raise SystemExit(2)


if __name__=='__main__':
    main()
