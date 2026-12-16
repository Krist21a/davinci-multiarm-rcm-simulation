"""Static first-stroke counterfactuals on closed development snapshots. No motion interface."""
import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

import phase4_near_stage_audit as audit
from phase4_near_stage_audit import geo,reach,sha,read,emit,check,SLOTS,CLOSE
import run_phase4_near_stage as live
import phase3_first_sweep as native

ROOT = live.ROOT
OUT = live.DATA/'phase4_near_sweep_v1'
HOME = live.HOME/live.ID
PRIOR = 'f50e377f7c890bddf7ad65122a1402fc5deeb03d4d314fec3bf44797216a56e7'
MODES = ('as_held','four_degrees','line_aligned')


def design():
    summary = read(HOME/'audit/summary.json')
    check(sha(HOME/'audit/summary.json')==PRIOR and summary['passed'] and not summary['cut_authority']
          and summary['audit']==sha(Path(audit.__file__)) and summary['near_accurate']==8
          and summary['scores']==sha(HOME/'audit/scores.json') and summary['lock']==sha(HOME/'lock.json'),
          'unverified source')
    paths = [Path(__file__),native.TISSUE,reach.CAL,reach.DESIGN,live.SPEC,HOME/'audit/summary.json',
             HOME/'audit/scores.json',HOME/'lock.json',ROOT/'scripts/tests/test_lua_safety.py',
             ROOT/'scripts/task/seam_damage_v2.py',ROOT/'scripts/task/m5_v3_rigid_fk_v2.py',
             *[Path(x.__file__) for x in (native,native.audit,audit,live,live.near,geo,
               geo.tool_pose,reach,live.cut,live.near.alignment.control)]]
    return dict(id=OUT.name,slots=SLOTS,shots=list(CLOSE),modes=list(MODES),prior=summary['lock'],
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                design='Use both registered 1 mm stops from four known uncut P1 holds. Use only current '
                       'image axes and encoder FK for all proposals. Translate forward 2.999 mm in that '
                       'frame with the held orientation, 4 degrees of compensation, or the full calibrated '
                       'hinge compensation. No replacement, search or retries. Lock outputs before scoring. '
                       'This probes the original first travel ceiling, without a READ or open image. '
                       'These are hypothetical end poses, never executable trajectories.',
                score='Run the unchanged canonical Lua sweep on separate copies of the stationary pre-approach '
                      'sheet. Also test the held pose without translation as a negative control. Require zero '
                      'loss there. Report exact six central losses for rows 0..2, any off-centre loss, '
                      'the Q5 tool direction and the P1 blade direction separately against the same physical '
                      'frame. Report joint success over eight per mode. Neither test replaces a live guard. '
                      'No tissue evolution, motion, timing, endpoint or acceptance claim.',
                motion=False,new_families=0)


def incompatibility(model):
    """Best possible blade cosine with the fixed hinge error bound in one orthogonal frame."""
    p = model.blade_local()[0][0]
    # The blade has an invariant component along the tool X axis. A material forward
    # perpendicular to material U can make at most 5 degrees of that component disappear.
    angle = np.degrees(np.arcsin(abs(p[0])/np.linalg.norm(p)))
    minimum = max(0.,angle-5.)
    ceiling = float(np.cos(np.deg2rad(minimum)))
    return dict(offset_deg=float(angle),minimum_blade_deg=float(minimum),cosine_ceiling=ceiling,
                required_cosine=.999,impossible=ceiling<=.999)


def directions(model,pose,u,v):
    rot = geo.orthogonal(pose[:,:3])
    geo.orthogonal([u,v,np.cross(u,v)])
    hinge,jaw = rot[:,0],rot[:,2]
    forward = min(float((rot@(-p))@v/np.linalg.norm(p)) for p,a in model.blade_local())
    cross = min(abs(float((rot@a)@u)) for p,a in model.blade_local())
    tool = (abs(hinge@u)>=np.cos(np.deg2rad(5.)) and abs(jaw@u)<=np.sin(np.deg2rad(5.))
            and jaw@v>=np.cos(np.deg2rad(15.)))
    return dict(tool=bool(tool),blade=forward>.999 and cross>.98,blade_cos=forward,hinge_cos=cross)


def pose_for(mode,model,limits,q,u,v):
    check(mode in MODES and geo.in_limits(q,limits,3.),'invalid projection')
    geo.orthogonal([u,v,np.cross(u,v)])
    start = model.pose(q)
    target = start[:,3]+.002999*v
    if mode=='as_held':
        x,z = start[:,0],start[:,2]
    else:
        p = model.blade_local()[0][0]
        angle = np.deg2rad(4.) if mode=='four_degrees' else np.arctan2(p[0],-p[2])
        c,s = np.cos(angle),np.sin(angle)
        x,z = -c*u-s*v,c*v-s*u
    solved = geo.tool_pose.solve(model.pose,q,limits,target,z,x,yaw_col=0,tol_p=geo.POSITION_M,
                                 tol_axis=geo.ANGLE_RAD)
    cmd = geo.array(solved['q'],(6,))
    pose = model.pose(cmd)
    travel = float(np.linalg.norm(pose[:,3]-start[:,3])*1000.)
    check(solved['converged'] and geo.in_limits(cmd,limits,3.) and 2.998<=travel<=3.
          and np.linalg.norm(pose[:,3]-target)<geo.POSITION_M
          and max(np.linalg.norm(pose[:,0]-x),np.linalg.norm(pose[:,2]-z))<geo.ANGLE_RAD,
          'unreachable first stroke')
    return dict(q=cmd.tolist(),travel_mm=travel,visible=directions(model,pose,u,v))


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
                    modes[mode] = pose_for(mode,model,limits,q,u,v)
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
                             off_centre=sum(bool(r['off_centre']) for r in solved),
                             tool=sum(r['physical']['tool'] for r in solved),
                             blade=sum(r['physical']['blade'] for r in solved),
                             joint=sum(r['physical']['blade'] and r['physical']['tool']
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
                    item.update(result,physical=directions(model,pose,*frame[:2]))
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
