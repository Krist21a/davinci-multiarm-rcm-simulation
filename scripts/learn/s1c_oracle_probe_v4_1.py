"""Fresh v1.3.1 full-gate qualification and hash-bound downstream release criteria."""
import numpy as np

import s1c_oracle_probe_v4 as previous
from s1c_oracle_probe_v4 import EPISODES, Jaws, SHIFTS, articulated, cohort, data, io, oracle_decision, pose, scorer_visibility, summarize
from tcp_occlusion_gate_v1_3_1 import alignment, gate, surface, valid

SIGNED = 'bdb3d8d8da848d8eecd6d9785c1ed7c254fd622cb5d5eddf5ef43a75533f33f4'
RUN = io.ROOT/'s1c_detector_v4_1'
CACHE = previous.CACHE.parent/'_s1c_detector_v4_1'
RELEASE = RUN/'release_criteria.json'
PROOF = RUN/'oracle_probe_v4_1.json'
TRAIN = frozenset(range(320))-frozenset(EPISODES)


def bind(split='D_train'):
    previous.bind(split)
    spec = io.read(data.checked(data.PROTOCOL_PATH.with_name('markerless_stage1_v1_3_1.json'),SIGNED))
    if not spec['status'].startswith('REGISTERED'):
        raise ValueError('unregistered v1.3.1')
    for k,path in spec['predecessors'].items():
        if k.endswith('_path'):
            data.checked(data.REPO/path,spec['predecessors'][k[:-5]+'_sha256'])
    return spec


def require_oracle():
    decision = io.read(RUN/'decision.json')
    proof = io.read(data.checked(PROOF,decision['oracle_sha256']))
    reg = io.read(data.checked(RELEASE,proof['registration_sha256']))
    if (reg['amendment_sha256']!=SIGNED or decision['status']!='ORACLE_PASS_TRAIN_ONLY' or
        set(reg['train'])!=TRAIN or set(reg['held_out'])!=set(EPISODES) or not proof['passed'] or
        not oracle_decision(proof['views'])):
        raise PermissionError('unqualified oracle')
    for k,h in reg['source_sha256'].items():
        data.checked(io.HERE/k,h)
    return reg


def main():
    spec = bind()
    eps = cohort()
    cad = io.cutter(CACHE.parent)
    mesh = Jaws(cad)
    tips0 = np.stack([cad[k+'_V'][cad[k+'_V'][:,1].argmax()] for k in ('jaw_plus','jaw_minus')])
    historical = io.read(previous.PROOF)
    prior_rules = io.read(data.checked(previous.RELEASE,historical['registration_sha256']))
    RUN.mkdir(exist_ok=False)
    io.write(RELEASE,dict(amendment_sha256=SIGNED,predecessors=spec['predecessors'],held_out=sorted(EPISODES),
        train=sorted(TRAIN),oracle=prior_rules['oracle'],detector=prior_rules['detector'],dcal=prior_rules['dcal'],
        comparison='Clear coverage and >2mm rate vs both archived v3.1/v3.2; gate jointly as in v4. '
        'Separate 20-epoch fixed-final models from scratch, no holdout early stopping. '
        'Use pooled per-coordinate centred sigma of jointly visible and detected clear held-out points, '
        'per domain; use FK domain sigma for that camera MAP. One residual per observed coordinate/physical DOF.',
        source_sha256=io.sources('s1c_oracle_probe_v4_1.py','s1c_oracle_probe_v4.py','../vision/tcp_occlusion_gate_v1_3_1.py',
            '../vision/tcp_occlusion_gate_v1_3.py','../vision/tcp_occlusion_gate_v1_2.py','../vision/tcp_occlusion_gate_v1_1.py',
            'raster_v3_1.cpp','raster_v3_1.py','render_twin_unprinted.py')))
    rows = {v:[] for v in data.VIEWS}
    for ix,folder,_,ref,frames,_ in eps:
        for i,r in enumerate(frames):
            with np.load(data.checked(folder/r['name'],r['sha256']),allow_pickle=False) as f:
                a = {k:f[k] for k in ('rgb','depth','intrinsics','cam_R','cam_t','hd_rgb','hd_depth','hd_intrinsics',
                                       'hd_cam_R','hd_cam_t','label_tcp_M','label_yaw_M','label_jaw_rad')}
            for view,p in zip(data.VIEWS,('','hd_')):
                old = historical['frames'][view][len(rows[view])]
                if old['sha256']!=r['sha256'] or old['index']!=ix:
                    raise ValueError('unpaired oracle replay')
                rgb,raw,intr = a[p+'rgb'],a[p+'depth'],a[p+'intrinsics']
                crop,k = data.native_crop(intr)
                _,depth,_ = data.make_stream_rgbd(rgb,raw,intr,r['sigma_m'],r['rgbd_seed'])
                tcp,vis = scorer_visibility(a,p)
                A,b,jaw = pose(a,p)
                tips = articulated(tips0,np.array([1,-1]),cad['hinge_Y'],jaw)@A.T+b
                row = dict(index=ix,frame=r['name'],sha256=r['sha256'],loaded=i>=ref,sigma_m=r['sigma_m'],visibility=vis)
                for name,dz in SHIFTS.items():
                    delta = np.array([0.,0.,dz])
                    rz = mesh.render(A,b+delta,jaw,k)
                    if name=='identity':
                        amodal = np.isfinite(rz)&(rz>0)
                        visible = amodal&valid(raw[crop],intr[3])&(abs(raw[crop].astype(float)-rz)<=.0005)
                    reason = gate(rgb,depth,intr,tcp+delta,tips+delta,visible,amodal,rz,rank=7,surface_crop=crop)
                    row[name] = dict(first_reason=reason,surface=surface(depth[crop],visible,rz,intr[3]),
                                     alignment=alignment(visible,amodal,rz))
                    was = old[name]['first_reason']
                    if (row[name]['surface']!=old[name]['surface'] or row[name]['alignment']!=old[name]['alignment'] or
                            (reason!=was and (was,reason)!=('blade_tip_foreground','ok'))):
                        raise ValueError('change outside signed tip erratum')
                rows[view].append(row)
    views = {v:summarize(rs) for v,rs in rows.items()}
    passed = oracle_decision(views)
    io.write(PROOF,dict(registration_sha256=data.sha(RELEASE),passed=passed,views=views,frames=rows))
    io.write(RUN/'decision.json',dict(status='ORACLE_PASS_TRAIN_ONLY' if passed else 'BLOCKED_AT_ORACLE',
                                     oracle_sha256=data.sha(PROOF),dcal_authorized=False))
    print('oracle qualified',passed,views,flush=True)
    if not passed:
        raise SystemExit(2)


if __name__=='__main__':
    main()
