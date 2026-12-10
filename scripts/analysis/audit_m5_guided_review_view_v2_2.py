"""Project sealed work-pose marker samples into the registered review camera."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, digest, load, write
from cut_perception import MARKER_COLOURS, MARKER_RADIUS, MIN_MARKER_PX, _back_project, _mask

ID = 'm5_guided_benchmark_v2_1'


def open_sealed(frames,case,kind,tick):
    p = ROOT/'validation/task'/ID/f'{case}.json'
    e = next(e for e in load(p)['events'] if e['event']==kind and e['tick']==tick)
    f = frames/ID/case/e['file']
    if digest(f)!=e['frame_sha256']:
        raise ValueError(f'changed source exposure: {f}')
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    view = open_sealed(a.frames,'nominal','guided_prefix_review',26)
    with np.load(view,allow_pickle=False) as v:
        R,t = v['cam_R'],v['cam_t']
        narrow_f = v['focal'].item()
    rows = []
    for case,tick in [('slip_regrasp',32),('relax',18)]:
        f = open_sealed(a.frames,case,'retained_coded_exposure',tick)
        with np.load(f,allow_pickle=False) as v:
            rgb,z,focal = v['rgb'],v['depth'],v['focal'].item()
            h,w = z.shape
            uv_center = np.array([w/2,h/2])
            markers = []
            for color in MARKER_COLOURS:
                y,x = np.where(_mask(rgb,color)&np.isfinite(z)&(z>0)&(z<v['far'].item()*.999))
                if len(y)<MIN_MARKER_PX:
                    raise ValueError('source marker missing')
                cam = _back_project(x,y,z[y,x],w,h,focal)
                q = (cam@v['cam_R'].T+v['cam_t']-t)@R
                projections = {}
                for label,ff in [('work_focal',focal),('review_narrow',narrow_f)]:
                    uv = uv_center-ff*q[:,:2]/q[:,2,None]
                    inside = (q[:,2]>0)&(uv>=0).all(1)&(uv<2*uv_center).all(1)
                    projections[label] = dict(in_view=int(inside.sum()),uv_min=uv.min(0).tolist(),
                                              uv_max=uv.max(0).tolist(),radius_px=float(ff*MARKER_RADIUS/np.median(q[:,2])))
                markers.append(dict(source_pixels=len(y),projections=projections))
        rows.append(dict(case=case,source=str(f.relative_to(a.frames)),sha256=digest(f),markers=markers))
    write(a.out,dict(review_source=str(view.relative_to(a.frames)),review_sha256=digest(view),cases=rows,
         scope='Reprojected source-visible surface samples at the sealed near pose; no new visibility, occlusion, chart, or motion authorization.'))


if __name__=='__main__':
    main()
