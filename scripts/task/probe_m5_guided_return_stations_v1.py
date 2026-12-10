"""Read-only same-pose station capture at the +3 degree closed return."""
import argparse
from pathlib import Path
import sys

import numpy as np

from capture_m5_guided_alignment_v2_5 import pre, candidate, REPO, add_arguments, sha256

sys.path.insert(0,str(REPO/'scripts/analysis'))
import audit_m5_guided_station_depth_v2 as depth_audit

ID = 'm5_guided_return_stations_v1'
DATA = REPO/'validation/task'
OFFLINE = DATA/depth_audit.ID/'decision.json'
REFERENCE = DATA/'m5_guided_alignment_capture_v2_5'
RULE = dict(scope=__doc__, view='plus3', ticks=[20,21], size=[2560,1920], fov_deg=70,
            offline_sha256='f0a4f0b73936f80c0b17ccad95b36210144e0265929cc44fcc5fd9fefe6e4445',
            procedure='At the two frozen ticks, require physical closed jaws, raw current direct slit, '
                      'no awaiting slit, restored native work image, a qualified consecutive station '
                      'pair from the paired no-step exposure, and passing independent geometry. '
                      'Also require all four row 8/9 stations within the original bound and an '
                      'unchanged native control trace. No station evidence enters the controller.',
            authorizes_motion=False)


def attach(w):
    pre.instrument(w)
    observe = w.observe
    manifest = {}

    def sample(**kwargs):
        obs = observe(**kwargs)
        tick = w.tick
        if tick not in RULE['ticks']:
            return obs
        s,cam = w.sim,w.cam
        time,R,t,closed = s.getSimulationTime(),*w.camera(),w.jaws_closed()
        cut = (w._last_est or {}).get('cut') or {}
        fix = w._fix if w._fix_valid() else None
        mode = cut.get('mode','')
        current = bool(fix and fix['tick']==tick and cut.get('front_valid') and
                       mode in ('slit','bank_slit') and not w.awaiting_new_slit)
        param = s.visionfloatparam_perspective_angle
        angle = s.getObjectFloatParam(cam,param)
        if list(s.getVisionSensorRes(cam))!=[1280,960] or abs(angle-np.deg2rad(RULE['fov_deg']))>1e-6:
            raise ValueError('native working optics changed')
        raw,z0 = np.asarray(w.image).copy(),w.depth.copy()
        with w.truth.purpose('scoring'):
            nodes = w.truth.nodes()
            edges = np.asarray(w.truth._read('constraints',lambda:w.call('tissueConstraints')))
        W,H = RULE['size']
        try:
            s.setIntArray2Property(cam,'resolution',RULE['size'])
            if not w.call('drawRetainedPrintV7',True):
                raise ValueError('working print refused')
            s.handleVisionSensor(cam)
            rgb,im_res = s.getVisionSensorImg(cam)
            depths,z_res = s.getVisionSensorDepth(cam,1)
            if list(im_res)!=[W,H] or list(z_res)!=[W,H] or s.getObjectFloatParam(cam,param)!=angle:
                raise ValueError('working print exposure mismatch')
            im = np.frombuffer(bytes(rgb),np.uint8).reshape(H,W,3)[::-1]
            z = np.frombuffer(bytes(depths),'<f4').reshape(H,W)[::-1]
        finally:
            s.setIntArray2Property(cam,'resolution',[1280,960])
            if not w.call('drawRetainedPrintV7',False):
                raise ValueError('working print restore refused')
            w.render()
        if (w.tick!=tick or s.getSimulationTime()!=time or w.jaws_closed()!=closed or
                not all(np.array_equal(a,b) for a,b in zip((R,t),w.camera(),strict=True)) or
                list(s.getVisionSensorRes(cam))!=[1280,960] or s.getObjectFloatParam(cam,param)!=angle or
                not np.array_equal(raw,np.asarray(w.image)) or not np.array_equal(z0,w.depth)):
            raise ValueError('same-pose exposure did not restore exactly')
        f = w.args.evidence_out/f'{tick:03d}_return.npz'
        with f.open('xb') as fp:
            np.savez_compressed(fp,rgb=im,depth=z,raw_rgb=raw,raw_depth=z0,cam_R=R,cam_t=t,
                                focal=W/2/np.tan(angle/2),far=w.far,nodes=nodes,edges=edges,
                                sheet_u=w.u,front=fix['front'] if fix else np.full(3,np.nan),
                                direction=fix['direction'] if fix else np.full(3,np.nan),
                                normal=fix['normal'] if fix else np.full(3,np.nan))
        manifest[str(tick)] = dict(file=f.name,sha256=sha256(f),closed=closed,current=current,
                                   fix_tick=fix['tick'] if fix else None,raw_mode=mode,sim_time=time)
        if tick==RULE['ticks'][-1]:
            candidate.parent.put(w.args.evidence_out/'return_frames.json',manifest)
        return obs

    w.observe = sample


def reference():
    if sha256(OFFLINE)!=RULE['offline_sha256'] or not depth_audit.load(OFFLINE)['qualified']:
        raise ValueError('offline station gate not satisfied')
    lineage = depth_audit.load(REFERENCE/'decision.json')['views'][RULE['view']]
    folder = REFERENCE/RULE['view']
    depth_audit.work.require(folder/'nominal.json',lineage['capture_sha256'])
    depth_audit.work.require(folder/'registration.json',lineage['registration_sha256'])
    return folder,lineage


def capture(a):
    folder,_ = reference()
    pins = depth_audit.load(folder/'registration.json')['sources']
    for path,h in pins.items():
        depth_audit.work.require(REPO/path,h)
    offline_reg = OFFLINE.with_name('registration.json')
    offline_sources = depth_audit.load(offline_reg)['sources']
    for path,h in offline_sources.items():
        depth_audit.work.require(REPO/path,h)
    plan = depth_audit.load(pre.PARENT)
    plan['initial_view'] = [3.,0.,.08]
    a.case = 'nominal'
    files = (Path(__file__).resolve(),OFFLINE,offline_reg,folder/'nominal.json',folder/'registration.json',
             REFERENCE/'decision.json',*(REPO/k for k in (*pins,*offline_sources)))
    base = candidate.parent.register(a.out,ID,files)
    candidate.parent.put(a.out/'capture_protocol.json',RULE)
    return candidate.run_case(a,plan,base,sha256(a.out/'registration.json'),instrument=attach)


def audit(a):
    from seam_topology import material_state

    folder,lineage = reference()
    load,write = depth_audit.load,depth_audit.write
    if load(a.out/'capture_protocol.json')!=RULE:
        raise ValueError('unmatched protocol')
    run,old = (load(p/'nominal.json') for p in (a.out,folder))
    reg = a.out/'registration.json'
    if (load(reg)['policy']!=ID or sha256(reg)!=run['registration_sha256'] or
            run['error'] or run['cleanup_error'] or run['scoring_errors'] or
            any(run[k]!=old[k] for k in (*lineage['identity_fields'],'structures'))):
        raise ValueError('capture not an unchanged +3 trajectory')
    for path,h in load(reg)['sources'].items():
        depth_audit.work.require(REPO/path,h)
    resumed, = [e for e in run['events'] if e['event']=='guided_v2_resume']
    if resumed['tick']!=20 or resumed['material_source']!='current':
        raise ValueError('expected native closed return to trail[1]')
    manifest = load(a.evidence_out/'nominal'/'return_frames.json')
    if list(manifest)!=[str(t) for t in RULE['ticks']]:
        raise ValueError('required return observations not available')
    spec = load(REPO/load(depth_audit.prior.PLAN)['native_plan'])
    predictions,paths = {},{}
    for key,m in manifest.items():
        path = paths[key] = a.evidence_out/'nominal'/m['file']
        depth_audit.work.require(path,m['sha256'])
        with np.load(path,allow_pickle=False) as f:
            if f['rgb'].shape!=(1920,2560,3):
                raise ValueError('unexpected optical sampling')
            labels = depth_audit.work.decode(f['rgb'])
            result = depth_audit.predict(labels,f['depth'],f['focal'].item(),f['far'].item(),f['cam_R'],
                                         f['cam_t'],f['front'],f['direction'],f['normal'],m['current'],spec)
        predictions[key] = dict(exposure=m,**result)
    name = a.out/'predictions.json'
    write(name,dict(registration_sha256=sha256(reg),predictions=predictions,authorizes_motion=False))
    results = {}
    for key,p in predictions.items():
        m,g = p['exposure'],p['symmetric']
        with np.load(paths[key],allow_pickle=False) as f:
            state = material_state(f['edges'])
            row = state['prefix_rows']
            nodes = f['nodes']
            mid = (nodes[:,11]+nodes[:,12])/2
            along = mid[row+1]-mid[row]
            along /= np.linalg.norm(along)
            u = nodes[row:row+2,12].sum(0)-nodes[row:row+2,11].sum(0)
            u -= (along@u)*along
            u /= np.linalg.norm(u)
            if u@f['sheet_u']<0:
                u = -u
            base = float((f['front']-mid[row])@u) if m['current'] else None
        errs = {j:{c:float(np.linalg.norm(q-nodes[j,c])) for c,q in s.items()}
                for j,s in g['stations'].items()}
        corr = g['correction']
        lateral = float((np.asarray(corr['front'])-mid[row])@u) if corr['valid'] else None
        rule = spec['qualification']
        bound = rule['max_station_position_error_m']
        passed = (m['closed'] and m['current'] and m['fix_tick']==int(key)
                  and corr['valid'] and abs(lateral)<=rule['max_adjusted_lateral_error_m']
                  and abs(base)-abs(lateral)>=rule['min_lateral_improvement_m']
                  and all(errs.get(j,{}).get(c,np.inf)<=bound for j in corr['rows']+[8,9]
                          for c in depth_audit.COLUMNS))
        results[key] = dict(closed=m['closed'],current=m['current'],raw_mode=m['raw_mode'],
                            fix_tick=m['fix_tick'],baseline_lateral_m=base,adjusted_lateral_m=lateral,
                            paired_rows=corr.get('rows'),station_errors_m=errs,passed=bool(passed))
    write(a.out/'decision.json',dict(predictions_sha256=sha256(name),results=results,
                                    passed=all(r['passed'] for r in results.values()),authorizes_motion=False))
    return 0


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    p.add_argument('action',choices=('capture','audit'))
    for key in ('out','evidence-out'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    raise SystemExit(capture(a) if a.action=='capture' else audit(a))
