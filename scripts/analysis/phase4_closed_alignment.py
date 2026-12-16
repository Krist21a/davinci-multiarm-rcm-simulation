"""Compare held optical 1 mm alignment candidates offline. No approach, jaw or cut interface."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_closed_stage_audit as audit
from phase4_closed_stage_audit import live,ROOT,stage,geo,read,sha,emit,check,reach,SLOTS
import run_phase4_closed_stage_v2 as experiment

frozen,control = live.previous.support.frozen,live.previous.fsm
ID = 'phase4_closed_alignment_v1'
OUT = live.DATA/ID
RAW = experiment.OUT
KEYS = ('arrival','confirm')
MODES = ('setback_orientation','planar','direct')


def design():
    check(sha(experiment.SPEC)==experiment.PIN and read(experiment.SPEC)['order'][2:]==list(KEYS)
          and (RAW/'registration.json').is_file() and read(RAW/'registration.json')==experiment.registration(),
          'changed fixture')
    paths = (Path(__file__),Path(experiment.__file__),Path(audit.__file__),Path(stage.__file__),
             Path(frozen.__file__),Path(control.__file__),Path(geo.__file__),Path(geo.tool_pose.__file__),
             ROOT/'scripts/learn/s2c_online_perception_v1.py',experiment.SPEC,reach.CAL,reach.DESIGN)
    return dict(id=ID,slots=SLOTS,shots=list(KEYS),modes=list(MODES),source=sha(RAW/'registration.json'),
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                scope='Post-staging projection only on both new arrival images of all four P1 preparations. '
                      'Require the exact recorded visible surface and current encoder, lock all hypotheses '
                      'before evaluating with support positions. No sampling from qualification or holdouts. '
                      'No search across views or selection between solvers. No inference of motion safety.',
                hypotheses='Retain the hinge compensation used at 5 mm, apply the original bounded planar '
                           'solver at 1 mm, or directly align tool Z to visible v and X to minus u with '
                           'the same tight servo tolerances as the 5 mm solve. Same requested point in all. '
                           'Properties of the tool frame and of its offset pivot-to-tip segment differ.',
                limits='Use original closed alignment requirements for each computed FK at the same exposure. '
                       'Hinge vs opening <=5 deg, jaw cross-axis <=sin(5 deg), jaw vs forward <=15 deg, '
                       'lateral <=0.28 mm, axial 1 plus or minus 0.40 mm, position error <=0.40 mm and '
                       'shaft <=3 deg. Check against the image and independently the held mechanical axes '
                       'and row zero. Also report pivot-line offset. Eight of eight per mode. '
                       'No actual 1 mm pose or image is available, no motion or review authority.',
                authority=False,new_families=0)


def axes(pose,front,u,v):
    matrix = geo.orthogonal(pose[:,:3])
    hinge,jaw = matrix[:,0],matrix[:,2]
    diff = (front-pose[:,3])*1000.
    lateral = float(np.linalg.norm(np.cross(diff,v)))
    axial = float(diff@v)
    error = float(np.linalg.norm(diff-v))
    hinge_cos = abs(float(hinge@u))
    cross = abs(float(jaw@u))
    forward = float(jaw@v)
    angle = float(np.rad2deg(np.arccos(np.clip(hinge_cos,-1.,1.))))
    good = (hinge_cos>=np.cos(np.deg2rad(5.)) and cross<=np.sin(np.deg2rad(5.))
            and forward>=np.cos(np.deg2rad(15.)) and lateral<=.28 and abs(axial-1.)<=.40 and error<=.40)
    return dict(hinge_deg=angle,jaw_cross=cross,jaw_cos=forward,axial_mm=axial,lateral_mm=lateral,
                error_mm=error,ok=bool(good))


def project(mode,model,limits,q,front,u,v):
    check(mode in MODES,'unknown approach')
    target = front-.001*v
    if mode=='setback_orientation':
        answer = stage.stage_pose(model,limits,q,target,u,v)
    elif mode=='planar':
        answer = frozen.solve_inplane(model.pose,q,limits,target,v,-u,staging=False)['q']
    else:
        result = geo.tool_pose.solve(model.pose,q,limits,target,v,-u,yaw_col=0,
                                     tol_p=geo.POSITION_M,tol_axis=geo.ANGLE_RAD)
        check(result['converged'] and result['pos_err_m']<geo.POSITION_M
              and max(result['axis_err_rad'],result['yaw_axis_err_rad'])<geo.ANGLE_RAD,
              'direct convergence failure')
        answer = result['q']
    solved = geo.array(answer,(6,))
    check(geo.in_limits(solved,limits,3.) and not np.allclose(q,solved,atol=1.e-6,rtol=0.),'limit or no move')
    pose = model.pose(solved)
    pivot = pose[:,:3]@model.blade_local()[0][0]
    return dict(q=solved.tolist(),visible=axes(pose,front,u,v),pivot_cross_mm=float(1000.*abs(pivot@u)),
                reserve_deg=float(4.5-np.max(abs(solved[:2]))))


def acquire(pin):
    check(read(OUT/'start.json')==design() and sha(RAW/'lock.json')==pin
          and read(RAW/'lock.json')==experiment.seal(),'wrong live evidence')
    model,limits,_ = reach.constants()
    trials = {}
    for slot in SLOTS:
        log = read(RAW/slot/'run.json')
        history = trials[slot] = {}
        # No scorer data, TCP readback, structural label or arm other than current cutter encoders.
        for key in KEYS:
            row = log['observations'].get(key)
            if not row or not row['consumed']:
                history[key] = None
                continue
            dec = row['decision']
            q = geo.array(row['q'],(6,))
            front,u,v = [geo.array(dec[k],(3,)) for k in ('row0','u','v')]
            geo.orthogonal([u,v,np.cross(u,v)])
            candidates = {}
            for mode in MODES:
                start = perf_counter_ns()
                try:
                    values = project(mode,model,limits,q,front,u,v)
                except (ValueError,frozen.Stop) as exc:
                    values = dict(reason=str(exc))
                candidates[mode] = dict(values,ms=(perf_counter_ns()-start)*1.e-6)
            history[key] = dict(token=row['digest'],candidates=candidates)
    emit(OUT/'predictions.json',trials)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),prior=pin,predictions=sha(OUT/'predictions.json')))
    print('alignment lock',sha(OUT/'lock.json'),flush=True)


def summarize(data):
    check(list(data)==SLOTS and all(list(history)==list(KEYS) for history in data.values()),
          'incomplete alignment screen')
    summary = {}
    for mode in MODES:
        rows = [r[mode] for slots in data.values() for r in slots.values() if r is not None]
        seen = [r for r in rows if 'mechanical' in r]
        visible = sum(r['visible']['ok'] for r in seen)
        physical = sum(r['mechanical']['ok'] for r in seen)
        summary[mode] = dict(solved=len(seen),visible=visible,mechanical=physical,
                             passed=visible==physical==8,
                             max_ms=max((r['ms'] for r in rows),default=None),
                             max_pivot_cross_mm=max((r['pivot_cross_mm'] for r in seen),default=None),
                             maxima={k:max((r['mechanical'][k] for r in seen),default=None)
                                     for k in ('error_mm','hinge_deg','lateral_mm')})
    return summary


def score(pin):
    lock = read(OUT/'lock.json')
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==design()
          and lock['start']==sha(OUT/'start.json') and lock['predictions']==sha(OUT/'predictions.json'),
          'different alignment predictions')
    batch = audit.verify(experiment,lock['prior'])
    verified = read(RAW/'audit/summary.json')
    check(verified['audit']==sha(Path(audit.__file__)) and verified['lock']==lock['prior']
          and verified['scores']==sha(RAW/'audit/scores.json'),'unverified replay')
    grades = read(RAW/'audit/scores.json')
    data = read(OUT/'predictions.json')
    model,limits,_ = reach.constants()
    output = {}
    for slot,shots in data.items():
        folder = RAW/slot
        log = read(folder/'run.json')
        _,nodes,frame = audit.mechanics(folder,log,read(folder/'result.json'),batch)
        scores = output[slot] = {}
        for key,row in shots.items():
            current = log['observations'].get(key)
            if not row:
                check(not current or not current['consumed'],'omitted shot')
                scores[key] = None
                continue
            check(grades[slot]['observations'][key]['replay'] and row['token']==current['digest']
                  and list(row['candidates'])==list(MODES),'unbound projection')
            scores[key] = row['candidates']
            front = nodes[current['steps']-1,0,11:13].mean(0)
            for item in scores[key].values():
                if 'q' in item:
                    q = geo.array(item.pop('q'),(6,))
                    check(geo.in_limits(q,limits,3.),'unbounded estimate')
                    item['mechanical'] = axes(model.pose(q),front,*frame[:2])
    summary = summarize(output)
    emit(OUT/'scores.json',output)
    emit(OUT/'summary.json',dict(comparison=summary,lock=pin,scores=sha(OUT/'scores.json'),
                                 authority=False,online=False,new_families=0))
    print(summary,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true')
    group.add_argument('--predict')
    group.add_argument('--score')
    args = p.parse_args()
    if args.register:
        plan = design()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',plan)
        print(sha(OUT/'start.json'))
    elif args.predict:
        acquire(args.predict)
    else:
        score(args.score)
