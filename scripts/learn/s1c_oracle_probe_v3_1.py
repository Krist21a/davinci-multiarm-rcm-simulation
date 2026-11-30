"""Independent scored jaw poses on identity-verified D_train captures; no detection or solver."""
from collections import Counter

import numpy as np

from check_raster_alignment_v3_1 import pose
from raster_v3_1 import Jaws, RUN
from s1c_oracle_probe_v3 import replay, scorer_visibility
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import io, data
from tcp_occlusion_gate_v1_2 import gate, surface

DZ = dict(identity=0.,plus=.0008,minus=-.0008)


def summary(rows,view):
    groups = dict(all=rows,clear=[r for r in rows if r['vis']=='coarse_clear'],
                  blocked=[r for r in rows if r['vis']=='depth_blocked'])
    groups['clear_1mm'] = [r for r in groups['clear'] if r['sigma']==.001]
    d = {}
    for key,group in groups.items():
        out = dict(frames=len(group),identity_gate=Counter(r['identity_gate'] for r in group))
        for condition in DZ:
            counts = Counter(r[condition]['reason'] for r in group)
            out[condition] = dict(reasons=counts,bias_or_spread_rejected=counts['surface_median_bias']+counts['surface_spread'],
                                  passed=counts['ok'])
        d[key] = out
    s,c = d['clear_1mm'],d['clear']
    passed = (len(rows)==271 and c['frames']==253 and d['blocked']['frames']==18 and
              d['blocked']['identity_gate']['ok']==0 and s['frames']>0 and
              s['identity']['passed']/s['frames']>=(.85 if view=='main' else .95) and
              all(c[key]['bias_or_spread_rejected']>.80*c['frames'] for key in ('plus','minus')))
    return dict(passed=passed,groups=d)


def main():
    err.bind('D_train')
    align = io.read(RUN/'raster_alignment_check.json')
    err.check(io.read(data.checked(RUN/'alignment_registration.json',align['registration_sha256'])))
    if not align['passed']:
        raise ValueError('no qualified renderer')
    eps = replay()
    cad = io.cutter(eps[0]['folder'].parents[2])
    mesh = Jaws(cad)
    reg = RUN/'oracle_registration.json'
    io.write(reg,dict(amendment_sha256=err.SIGNED,alignment_sha256=data.sha(RUN/'raster_alignment_check.json'),
        rules='All 271 exposures/view. Oracle jaw mask uses raw visible surface within 0.5mm, frozen at identity '
        'for both perturbations. Surface uses only decoded depth. >=85%/95% identity surface passes on '
        'clear 1mm-sigma Main/HD; strict >80% bias/spread rejections out of 253 clear frames for each '
        'sign in each view; 18 blocked and zero full-gate accepts. Oracle labels only to scorer, '
        'not optimizer/estimator. Oracle rank=7 and IoU of oracle mask vs rendered jaws for patch check; '
        'not a detector preflight. No training before PASS.',
        source_sha256=io.sources('s1c_oracle_probe_v3_1.py','raster_v3_1.py','../vision/tcp_occlusion_gate_v1_2.py',
                                   'check_raster_alignment_v3_1.py','s1c_oracle_probe_v3.py')))
    rs = {v:[] for v in data.VIEWS}
    tip_pts = np.stack([cad[key+'_V'][np.argmax(cad[key+'_V'][:,1])] for key in ('jaw_plus','jaw_minus')])
    for ep in eps:
        for r in ep['frames']:
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                for view,pfx in zip(data.VIEWS,('','hd_')):
                    tcp,vis = scorer_visibility(a,pfx)
                    intr = a[pfx+'intrinsics']
                    crop,k = data.native_crop(intr)
                    rgb,raw = a[pfx+'rgb'],a[pfx+'depth']
                    _,depth,_ = data.make_stream_rgbd(rgb,raw,intr,r['sigma_m'],r['rgbd_seed'])
                    A,b,jaw = pose(a,pfx)
                    angles = np.array([jaw/2,-jaw/2])
                    tips = tip_pts.copy()
                    tips[:,0] = np.cos(angles)*tip_pts[:,0]-np.sin(angles)*tip_pts[:,1]
                    tips[:,1] = np.sin(angles)*tip_pts[:,0]+np.cos(angles)*tip_pts[:,1]
                    tips = (tips+cad['hinge_Y'])@A.T+b
                    row = dict(index=ep['index'],frame=r['name'],sigma=r['sigma_m'],vis=vis)
                    for cond,dz in DZ.items():
                        rz = mesh.render(A,b+[0.,0.,dz],jaw,k)
                        if cond=='identity':
                            render = np.isfinite(rz)
                            mask = render&(raw[crop]>0)&(abs(raw[crop].astype(float)-rz)<=.0005)
                            iou = float(mask.sum()/max(1,render.sum()))
                            row['identity_gate'] = gate(rgb,depth,intr,tcp,tips,mask,rz,rank=7,iou=iou,surface_crop=crop)
                        row[cond] = surface(depth[crop],mask,rz,intr[3])
                    rs[view].append(row)
    out = {v:summary(rows,v) for v,rows in rs.items()}
    passed = all(d['passed'] for d in out.values())
    io.write(RUN/'oracle_probe_v3_1.json',dict(passed=passed,registration_sha256=data.sha(reg),views=out,frames=rs))
    print('Oracle qualified:',passed,{v:[d['groups']['clear_1mm']['identity']['passed'],
        d['groups']['clear']['plus']['bias_or_spread_rejected'],d['groups']['clear']['minus']['bias_or_spread_rejected']]
        for v,d in out.items()},flush=True)
    if not passed:
        raise RuntimeError('training and D_cal blocked by oracle gate')


if __name__=='__main__':
    main()
