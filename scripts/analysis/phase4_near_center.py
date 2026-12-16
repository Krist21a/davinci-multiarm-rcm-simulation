"""Post-hoc geometric centring study. Static copies only, no commands or changed guards."""
import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

import phase4_near_sweep as prior
from phase4_near_sweep import (ROOT,HOME,live,audit,native,geo,reach,sha,read,emit,check,
                               CLOSE,SLOTS,directions,incompatibility)

OUT = live.DATA/'phase4_near_center_v1'
MODES = ('as_held','four_degrees')
CONTROL = live.HOME/prior.OUT.name


def design():
    start = prior.design()
    result = read(CONTROL/'summary.json')
    check(sha(CONTROL/'summary.json')=='e458a0954fd17c470a68689b7d7478acad03d5860091dcfad692e04dd46d7d4c'
          and sha(CONTROL/'lock.json')==result['lock'] and sha(CONTROL/'scores.json')==result['scores']
          and read(CONTROL/'start.json')==start and result['all_controls'],'different fixed baseline')
    for path in (Path(__file__),CONTROL/'summary.json',CONTROL/'scores.json',CONTROL/'lock.json',
                 CONTROL/'start.json'):
        start['sources'][path.relative_to(ROOT).as_posix()] = sha(path)
    start.update(id=OUT.name,modes=list(MODES),
                 design='Post-hoc check on the same snapshots, no new evidence of generalization. '
                 'Center the line between the visible entrance and proposed end with a single transverse '
                 'translation derived from the current image and pivot projection. No per-band fit. '
                 'Keep the held orientation or project the 4 degree posture around the same closed tip '
                 'before translating. Solve a 2.999 mm vector budget including the lateral component. '
                 'No interpolation, no changed controller and no permission to execute either proposal. '
                 'Score the same mechanical and optical directions independently at the end and require '
                 'the actual closed-position projection to satisfy the near limits before translation.')
    return start


def centered(start,line,front,u,v):
    """Center lateral deviations at both ends of the engaged line while preserving the norm."""
    check(float(line@v)>.009,'nonforward blade')
    slope = float(line@u)/float(line@v)
    check(abs(slope)<.2,'invalid projected blade')
    # At advance y, the required lateral translation is a + b*y.
    a = float((front-start)@u)+.5*slope*float((start-front)@v)
    b = .5*slope
    radius = .002999
    disc = (1.+b*b)*radius**2-a*a
    check(disc>0.,'no forward solution')
    y = (np.sqrt(disc)-a*b)/(1.+b*b)
    x = a+b*y
    goal = start+y*v+x*u
    check(y>0. and (goal-front)@v>0. and abs(np.linalg.norm(goal-start)-radius)<1.e-10,
          'outside advance envelope')
    return goal,float(1000.*x)


def solve(model,limits,q,target,x,z):
    r = geo.tool_pose.solve(model.pose,q,limits,target,z,x,yaw_col=0,tol_p=geo.POSITION_M,
                            tol_axis=geo.ANGLE_RAD)
    cmd = geo.array(r['q'],(6,))
    pose = model.pose(cmd)
    check(r['converged'] and geo.in_limits(cmd,limits,3.)
          and np.linalg.norm(pose[:,3]-target)<geo.POSITION_M
          and max(np.linalg.norm(pose[:,0]-x),np.linalg.norm(pose[:,2]-z))<geo.ANGLE_RAD,
          'infeasible reorientation')
    return cmd


def pose_for(mode,model,limits,q,u,v,front):
    check(mode in MODES and geo.in_limits(q,limits,3.),'invalid projection')
    geo.orthogonal([u,v,np.cross(u,v)])
    start = model.pose(q)
    if mode=='four_degrees':
        angle = np.deg2rad(4.)
        c,s = np.cos(angle),np.sin(angle)
        q = solve(model,limits,q,start[:,3],-c*u-s*v,c*v-s*u)
        start = model.pose(q)
    check(live.near.geometry(model,start,front,u,v)['ok'],'image near limits')
    line = -start[:,:3]@model.blade_local()[0][0]
    goal,shift = centered(start[:,3],line,front,u,v)
    end = solve(model,limits,q,goal,start[:,0],start[:,2])
    final = model.pose(end)
    travel = float(1000.*np.linalg.norm(final[:,3]-start[:,3]))
    check(2.998<=travel<=3.,'stroke limit')
    return dict(q=end.tolist(),start_q=q.tolist(),shift_mm=shift,travel_mm=travel,
                visible=directions(model,final,u,v))


def predict():
    plan = design()
    audit.verify(live,plan['prior'])
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    model,limits,_ = reach.constants()
    results = {}
    for slot in SLOTS:
        observations = read(live.OUT/slot/'run.json')['observations']
        shots = results[slot] = {}
        for key in CLOSE:
            item = observations[key]
            check(item['consumed'] and item['decision']['optical']['ok'],'unavailable near reading')
            q = geo.array(item['q'],(6,))
            u,v = (geo.array(item['decision'][k],(3,)) for k in ('u','v'))
            modes = {}
            for mode in MODES:
                try:
                    modes[mode] = pose_for(mode,model,limits,q,u,v,
                                           geo.array(item['decision']['row0'],(3,)))
                except ValueError as exc:
                    modes[mode] = dict(refused=str(exc))
            shots[key] = dict(digest=item['digest'],modes=modes)
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('lock',sha(OUT/'lock.json'),flush=True)


def summarize(data):
    check(list(data)==SLOTS and all(list(x)==list(CLOSE) for x in data.values()),'missing snapshot')
    rows = [row for group in data.values() for row in group.values()]
    check(all(list(row['modes'])==list(MODES) for row in rows),'missing mode')
    summary = {}
    for mode in MODES:
        solved = [x['modes'][mode] for x in rows if 'physical' in x['modes'][mode]]
        summary[mode] = dict(solved=len(solved),exact=sum(r['exact_three'] for r in solved),
                             near=sum(r['near']['ok'] for r in solved),
                             centered=sum(r['near']['ok'] and r['exact_three'] and r['physical']['tool']
                                          and r['visible']['tool'] for r in solved),
                             off_centre=sum(bool(r['off_centre']) for r in solved),
                             tool=sum(r['physical']['tool'] for r in solved),
                             blade=sum(r['physical']['blade'] for r in solved),
                             joint=sum(r['near']['ok'] and r['physical']['blade'] and r['physical']['tool']
                                       and r['exact_three'] for r in solved),
                             worst_entry_mm=max((abs(r['entry_lateral_mm']) for r in solved),default=None))
    return dict(comparison=summary,negative_controls=sum(x['intact'] for x in rows),
                all_controls=all(x['intact'] for x in rows),motion=False,new_families=0)


def score(pin):
    lock = read(OUT/'lock.json')
    cfg = design()
    check(pin==sha(OUT/'lock.json') and cfg==read(OUT/'start.json') and lock['start']==sha(OUT/'start.json')
          and lock['predictions']==sha(OUT/'predictions.json'),'changed predictions')
    batch = audit.verify(live,cfg['prior'])
    data = read(OUT/'predictions.json')
    model,limits,_ = reach.constants()
    runtime = native.LuaRuntime()
    for slot,shots in data.items():
        folder = live.OUT/slot
        log = read(folder/'run.json')
        _,nodes,frame = audit.mechanics(folder,log,read(folder/'result.json'),batch)
        uncut = read(folder/'uncut.json')
        for key,row in shots.items():
            exposure = log['observations'][key]
            check(row['digest']==exposure['digest'],'swapped projection')
            xyz = nodes[exposure['steps']-1]
            actual = geo.array(log['scoring_sidecars'][key]['tcp'],(3,4))
            # The original replay harness creates and cleans only scratch edge files under its cwd.
            with chdir(OUT):
                row['intact'] = bool(np.array_equal(native.sweep(runtime,model,actual,xyz,uncut),
                                                   np.asarray(uncut).ravel()))
                for item in row['modes'].values():
                    if 'q' not in item:
                        continue
                    q = geo.array(item.pop('q'),(6,))
                    check(geo.in_limits(q,limits,3.),'unbounded snapshot pose')
                    pose = model.pose(q)
                    _,result = native.evaluate(runtime,model,pose,xyz,uncut,*frame[:2])
                    start = model.pose(geo.array(item.pop('start_q'),(6,)))
                    near = live.near.geometry(model,start,xyz[0,11:13].mean(0),*frame[:2])
                    item.update(result,physical=directions(model,pose,*frame[:2]),near=near)
    stats = dict(summarize(data),geometry=incompatibility(model))
    emit(OUT/'scores.json',data)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    op = cli.add_mutually_exclusive_group(required=True)
    op.add_argument('--predict',action='store_true')
    op.add_argument('--score')
    args = cli.parse_args()
    if args.predict:
        predict()
    else:
        score(args.score)
