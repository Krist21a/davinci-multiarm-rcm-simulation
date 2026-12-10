"""Capture retained-print stations at original work optics without changing control."""
import argparse
import json
from pathlib import Path

import numpy as np

from capture_m5_guided_alignment_v2_5 import pre, candidate, REPO, add_arguments, sha256

ID = 'm5_guided_work_stations_v1'
PLAN = REPO/f'config/task/{ID}.json'
ARCHIVE = REPO/'validation/task/m5_guided_alignment_capture_v2_5'


def instrument(w, spec, baseline, reference_dir):
    pre.instrument(w)
    observe = w.observe
    manifest = {}
    stages = {int(k):v for k,v in spec['stages'].items()}

    def sample(**kwargs):
        obs = observe(**kwargs)
        tick = w.tick
        if tick not in stages:
            return obs
        s, cam = w.sim, w.cam
        time, R, t, closed = s.getSimulationTime(), *w.camera(), w.jaws_closed()
        angle = s.getObjectFloatParam(cam,s.visionfloatparam_perspective_angle)
        W,H = spec['optics']['width'],spec['optics']['height']
        if (list(s.getVisionSensorRes(cam))!=[W,H] or (w.W,w.H)!=(W,H) or
                abs(angle-np.deg2rad(spec['optics']['hfov_deg']))>1e-6):
            raise ValueError('unexpected native work optics')
        rgb0,z0 = np.asarray(w.image).copy(),w.depth.copy()
        phase = stages[tick]
        mark = baseline['frames'][phase]
        ref = reference_dir/mark['file']
        if sha256(ref)!=mark['sha256']:
            raise ValueError('raw reference seal mismatch')
        with np.load(ref,allow_pickle=False) as f:
            if any(not np.array_equal(a,f[k]) for a,k in (
                    (rgb0,'rgb'),(z0,'depth'),(R,'cam_R'),(t,'cam_t'),(time,'sim_time'))):
                raise ValueError('raw reference frame did not reproduce: '+phase)
        try:
            if not w.call('drawRetainedPrintV7',True):
                raise ValueError('retained render refused')
            w.render()
            rgb,z = np.asarray(w.image).copy(),w.depth.copy()
        finally:
            if not w.call('drawRetainedPrintV7',False):
                raise ValueError('retained render restore refused')
            w.render()
        if (w.tick!=tick or s.getSimulationTime()!=time or w.jaws_closed()!=closed
                or not all(np.array_equal(a,b) for a,b in zip((R,t),w.camera(),strict=True))
                or not np.array_equal(rgb0,np.asarray(w.image)) or not np.array_equal(z0,w.depth)):
            raise ValueError('passive work exposure did not restore')
        path = w.args.evidence_out/f'{tick:03d}_{phase}_retained.npz'
        with path.open('xb') as fp:
            np.savez_compressed(fp,rgb=rgb,depth=z,cam_R=R,cam_t=t,focal=w.f,far=w.far,
                                tick=tick,hfov_rad=angle)
        manifest[phase] = dict(file=path.name,sha256=sha256(path),tick=tick,raw_sha256=mark['sha256'],
                               depth_changed_pixels=int(np.count_nonzero(z!=z0)))
        if tick==max(stages):
            candidate.parent.put(w.args.evidence_out/'work_stations_frames.json',manifest)
        return obs

    w.observe = sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    p.add_argument('--view',choices=('original','plus3'),required=True)
    for key in ('out','evidence-out','reference-frames'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    spec = json.loads(PLAN.read_bytes())
    source = ARCHIVE/'decision.json'
    if sha256(source)!=spec['capture_source_sha256']:
        raise ValueError('passive trajectory audit changed')
    baseline = json.loads(source.read_bytes())['views'][a.view]
    previous_reg = ARCHIVE/a.view/'registration.json'
    previous_report = ARCHIVE/a.view/'nominal.json'
    pins = json.loads(previous_reg.read_bytes())['sources']
    if (sha256(previous_reg)!=baseline['registration_sha256'] or
            sha256(previous_report)!=baseline['capture_sha256'] or
            any(sha256(REPO/k)!=h for k,h in pins.items())):
        raise ValueError('passive trajectory sources changed')
    plan = json.loads(pre.PARENT.read_bytes())
    plan['initial_view'] = json.loads(previous_report.read_bytes())['initial_view']
    a.case = 'nominal'
    a.out,a.evidence_out = a.out/a.view,a.evidence_out/a.view
    files = (PLAN,source,previous_report,previous_reg,Path(__file__).resolve(),
             REPO/'scripts/analysis/audit_m5_guided_work_stations_v1.py',
             REPO/'scripts/vision/m5_retained_print_v7.py',
             REPO/'scripts/vision/indexed_reference.py',REPO/'scripts/vision/bilateral_surface.py',
             *(REPO/k for k in pins))
    base = candidate.parent.register(a.out,ID+'/'+a.view,files)
    return candidate.run_case(a,plan,base,sha256(a.out/'registration.json'),
                              instrument=lambda w:instrument(
                                  w,spec,baseline,a.reference_frames/a.view/a.case))


if __name__=='__main__':
    raise SystemExit(main())
