"""Double work-plane pixel sampling for a passive retained-print diagnostic."""
import argparse
import json
from pathlib import Path

import numpy as np

import capture_m5_guided_work_stations_v1 as native
from capture_m5_guided_alignment_v2_5 import pre, candidate, REPO, add_arguments, sha256

ID = 'm5_guided_work_station_sampling_v1'
PLAN = REPO/f'config/task/{ID}.json'
NATIVE_ARCHIVE = REPO/'validation/task'/native.ID


def instrument(w, spec, high, baseline, reference_dir):
    pre.instrument(w)
    observe = w.observe
    manifest = {}
    stages = {int(k):v for k,v in spec['stages'].items()}
    target = [high['width'],high['height']]

    def sample(**kwargs):
        obs = observe(**kwargs)
        tick = w.tick
        if tick not in stages:
            return obs
        s,cam = w.sim,w.cam
        time,R,t,closed = s.getSimulationTime(),*w.camera(),w.jaws_closed()
        param = s.visionfloatparam_perspective_angle
        angle = s.getObjectFloatParam(cam,param)
        resolution = [spec['optics']['width'],spec['optics']['height']]
        if (list(s.getVisionSensorRes(cam))!=resolution or (w.W,w.H)!=tuple(resolution) or
                abs(angle-np.deg2rad(high['hfov_deg']))>1e-6):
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
            s.setIntArray2Property(cam,'resolution',target)
            if not w.call('drawRetainedPrintV7',True):
                raise ValueError('retained render refused')
            s.handleVisionSensor(cam)
            raw,im_res = s.getVisionSensorImg(cam)
            raw_z,z_res = s.getVisionSensorDepth(cam,1)
            if any(list(dim)!=target for dim in (im_res,z_res,s.getVisionSensorRes(cam))) or abs(
                    s.getObjectFloatParam(cam,param)-angle)>1e-6:
                raise ValueError('sampling changed optics beyond resolution')
            W,H = target
            rgb = np.frombuffer(bytes(raw),np.uint8).reshape(H,W,3)[::-1]
            depth = np.frombuffer(bytes(raw_z),'<f4').reshape(H,W)[::-1]
        finally:
            s.setIntArray2Property(cam,'resolution',resolution)
            if not w.call('drawRetainedPrintV7',False):
                raise ValueError('retained render restore refused')
            w.render()
        if (w.tick!=tick or s.getSimulationTime()!=time or w.jaws_closed()!=closed
                or not all(np.array_equal(a,b) for a,b in zip((R,t),w.camera(),strict=True))
                or list(s.getVisionSensorRes(cam))!=resolution or s.getObjectFloatParam(cam,param)!=angle
                or not np.array_equal(rgb0,np.asarray(w.image)) or not np.array_equal(z0,w.depth)):
            raise ValueError('passive high-sampling exposure did not restore')
        path = w.args.evidence_out/f'{tick:03d}_{phase}_high.npz'
        with path.open('xb') as fp:
            np.savez_compressed(fp,rgb=rgb,depth=depth,cam_R=R,cam_t=t,focal=W/2/np.tan(angle/2),
                                far=w.far,tick=tick,hfov_rad=angle)
        manifest[phase] = dict(file=path.name,sha256=sha256(path),tick=tick,raw_sha256=mark['sha256'])
        if tick==max(stages):
            candidate.parent.put(w.args.evidence_out/'sampling_frames.json',manifest)
        return obs

    w.observe = sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    p.add_argument('--view',choices=('original','plus3'),required=True)
    for key in ('out','evidence-out','reference-frames'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    study = json.loads(PLAN.read_bytes())
    spec = json.loads(native.PLAN.read_bytes())
    high = study['candidate_optics']
    n = spec['optics']
    if (REPO/study['native_plan']!=native.PLAN or high['width']!=2*n['width'] or
            high['height']!=2*n['height'] or high['hfov_deg']!=n['hfov_deg']):
        raise ValueError('unregistered paired resolution')
    summary = native.ARCHIVE/'decision.json'
    if sha256(summary)!=spec['capture_source_sha256']:
        raise ValueError('reference trajectory changed')
    baseline = json.loads(summary.read_bytes())['views'][a.view]
    decision,pred = (NATIVE_ARCHIVE/f'{k}.json' for k in ('decision','predictions'))
    if (sha256(decision)!=study['native_decision_sha256'] or
            sha256(pred)!=study['native_predictions_sha256']):
        raise ValueError('matched native geometry report changed')
    native_reg = NATIVE_ARCHIVE/a.view/'registration.json'
    native_report = NATIVE_ARCHIVE/a.view/'nominal.json'
    prior = json.loads(pred.read_bytes())['registrations'][a.view]
    pins = json.loads(native_reg.read_bytes())['sources']
    if (sha256(native_reg)!=prior['registration_sha256'] or sha256(native_report)!=prior['report_sha256']
            or any(sha256(REPO/k)!=h for k,h in pins.items())):
        raise ValueError('matched native registration changed')
    plan = json.loads(pre.PARENT.read_bytes())
    plan['initial_view'] = json.loads(native_report.read_bytes())['initial_view']
    a.case = 'nominal'
    a.out,a.evidence_out = a.out/a.view,a.evidence_out/a.view
    files = (PLAN,decision,pred,native_reg,native_report,Path(__file__).resolve(),
             REPO/'scripts/analysis/audit_m5_guided_work_station_sampling_v1.py',
             *(REPO/k for k in pins))
    base = candidate.parent.register(a.out,ID+'/'+a.view,files)
    return candidate.run_case(a,plan,base,sha256(a.out/'registration.json'),
                              instrument=lambda w:instrument(
                                  w,spec,high,baseline,a.reference_frames/a.view/a.case))


if __name__=='__main__':
    raise SystemExit(main())
