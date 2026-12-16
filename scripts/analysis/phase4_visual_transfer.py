"""Post-hoc stage and stroke geometry, relative optical vectors at fixed and off-axis views."""
import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

import phase4_visual_restage as earlier
from phase4_visual_restage import (prior,ROOT,read,sha,emit,require,geo,axes,native,live,reach,PROGRESS,
                                   TARGETS,kinematics,STATION,images,optics)
import phase4_entry_offset as offset

ID = 'phase4_visual_transfer_v1'
OUT = live.DATA/ID
LIGHT = live.DATA/'phase4_approach_evidence_v1'
REFERENCE = live.HOME/earlier.ID
GROUPS = {'fixed':prior.CASES,'off_axis':offset.SLOTS}
RAW = {'fixed':prior.RAW,'off_axis':offset.fixture.original.VIEWS}


def design():
    source = earlier.design()
    old = read(REFERENCE/'summary.json')
    require(sha(REFERENCE/'summary.json')=='edcb2cdb8804f78f65fb142c02571ba7909da96bef1226c051533bc17a6c7ce8'
            and old['replayed']==old['matched']==32 and not old['eligible']
            and old['lock']==sha(REFERENCE/'lock.json') and old['scores']==sha(REFERENCE/'scores.json')
            and source==read(REFERENCE/'start.json'),'bad prior')
    off = read(offset.LIGHT/'start.json')
    require(sha(offset.LIGHT/'lock.json')=='309724c0fb9781c3e760c7206624b78a442a5effba9cc13ee24af617b85849ca'
            and sha(offset.LIGHT/'start.json')==read(offset.LIGHT/'lock.json')['start']
            and off['rotations']==offset.calibration() and off['yaw']==read(offset.ANGLES)['yaw_deg']
            and sha(LIGHT/'lock.json')=='80405b1a75c39dad067170cbdfc320b05c45889ecd376e83569f8fdcd52d868d'
            and sha(LIGHT/'start.json')==read(LIGHT/'lock.json')['start'],'bad archived perception')
    records = read(reach.archive.PROOF/'summary.json')['slots']
    inputs = {r['name']:{'run.json':r['run_sha256'],'result.json':r['result_sha256']} for r in records}
    require(list(inputs)==GROUPS['off_axis'] and all(sha(LIGHT/(k+'.json'))==v
            for k,v in read(LIGHT/'lock.json')['files'].items()),'missing inputs')
    fixed = read(prior.TRIPLET/'start.json')['receipts']
    pins = dict(source['sources'])
    for path in (Path(__file__),Path(earlier.__file__),Path(offset.__file__),Path(offset.correction.__file__),
                 offset.ANGLES,reach.archive.PROOF/'summary.json',REFERENCE/'start.json',REFERENCE/'summary.json',
                 REFERENCE/'scores.json',REFERENCE/'lock.json'):
        pins[path.relative_to(ROOT).as_posix()] = sha(path)
    return dict(id=ID,sources=pins,groups=GROUPS,settings=source['settings'],parent=old['lock'],
                receipts=dict(fixed=fixed,off_axis=inputs),yaw=off['yaw'],
                rotations=dict(off['rotations'],fixed=read(STATION)['station']['cam_R']),
                scope='Retrospective development screen motivated by the prior fixed-view failures. '
                      'Old independent snapshots, previously known off-axis records, no new mechanical '
                      'families. Never continue a rejected run, infer a new endpoint or issue commands.',
                method='Use the locked camera measurements of the closed tool and material. Use the original '
                       'yaw-specific rotation calibration. Express all displacements relative to the current '
                       'optical tip, anchored on current encoder FK. No per-exposure simulator extrinsics. '
                       'Reposition closed before every proposed stroke and keep 2 um for two IK solves. '
                       'Apply midspan for intermediate strokes and preserve the Phase 3 terminal fraction '
                       'only at measured prefix seven. No switching between slots or reruns. Lock before '
                       'loading any sheet snapshot, post-move state or scoring pose.',
                gates=source['gates']+' For each group independently require 32/32 control replays and '
                      '32/32 complete paired start/end checks, including the independent start frame. '
                      'Require the source optical tip within 0.40 mm of the recorded camera-space tip. '
                      'Report maximum proposed closed reposition separately, no validation of the motion '
                      'between endpoints or optical row visibility.',
                online=False,authority=False,new_families=0)


def plan(model,limits,protocol,q,R,obs,settings):
    require(obs['bound'] and obs['mode']=='measured' and obs['jaw']=='closed','missing observation')
    mark = obs['landmark']
    p = mark['prefix']
    require(type(p) is int and p in PROGRESS and mark['cross_checked'] is False,'unknown prefix')
    index = PROGRESS.index(p)
    R = geo.orthogonal(R)
    u,v,_ = geo.orthogonal(obs['chart']['axes'])@R.T
    start = model.pose(q)
    tip = geo.array(obs['tip_m'],(3,))
    displacement = geo.array(mark['displacement_m'],(3,))
    require(np.allclose(tip+displacement,mark['point_m'],rtol=0.,atol=1.e-9)
            and geo.in_limits(q,limits,3.),'unbound displacement')
    front = start[:,3]+R@(geo.array(obs['front_m'],(3,))-tip)
    far = start[:,3]+R@(geo.array(obs['chart']['far_m'],(3,))-tip)
    aim = start[:,3]+R@displacement
    pitch = float((far-front)@v)/(13-p)
    angle,fraction = settings[str(p)]
    c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    x,z = -c*u-s*v,c*v-s*u
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    require(.0007<pitch<.0011 and line@v>.009 and displacement@(R.T@v)>0.,'invalid chart')
    target = TARGETS[index]
    arm = .001*fraction*target if p==7 else .5*((target-.5)*pitch-.0001)
    shift = arm*float(line@u)/float(line@v)
    cap = .001*protocol['max_advance_mm'][index]
    available = cap-2.*geo.POSITION_M
    require(abs(shift)<available,'transverse budget')
    stage_q = kinematics.solve(model,limits,q,aim-np.sqrt(available**2-shift**2)*v,x,z)
    pose = model.pose(stage_q)
    end_q = kinematics.solve(model,limits,stage_q,aim+shift*u,x,z)
    end = model.pose(end_q)
    travelled = float(np.linalg.norm(end[:,3]-pose[:,3]))
    require(.0002<=travelled<=cap and (end[:,3]-pose[:,3])@v>0.,'excess stroke')
    return dict(prefix=p,q=end_q.tolist(),stage_q=stage_q.tolist(),shift_mm=1000.*shift,
                travel_mm=1000.*travelled,closed_mm=1000.*float(np.linalg.norm(pose[:,3]-start[:,3])),
                initial=live.near.geometry(model,pose,front,u,v),attitude=axes.alignment(model,pose,front,u,v),
                measured=axes.alignment(model,end,front,u,v))


def predict():
    spec = design()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    fixed = read(prior.OUT/'predictions.json')
    config = reach.constants()
    output = {}
    for group,names in GROUPS.items():
        records = output[group] = {}
        for n,name in enumerate(names):
            folder = RAW[group]/name
            require(sha(folder/'run.json')==spec['receipts'][group][name]['run.json'],'wrong recording')
            log = read(folder/'run.json')
            items = records[name] = []
            if group=='off_axis':
                calls = read(LIGHT/(name+'.json'))
            for i in range(4):
                key = prior.keys(i)[0]
                if group=='fixed':
                    r = fixed[name][i]
                    require(r['key']==key,'wrong fixed exposure')
                    call,obs,pin = r['call'],r['call']['result'],r['image']
                    R = spec['rotations']['fixed']
                else:
                    r = calls[key]
                    call = r['call']
                    require(r['issue'] is None and call['bound'] and call['agreement'],'missing evidence')
                    obs,pin = call['observation'],r['sha256']
                    R = spec['rotations'][str(spec['yaw'][n])]
                q = reach.joint(folder,log,key,pin)
                require(not call['late'] and sha(folder/(key+'.npz'))==pin,'unverified frame')
                row = dict(key=key,pin=pin,digest=obs['digest'])
                items.append(row)
                t0 = images.perf_counter_ns()
                try:
                    row['proposal'] = plan(*config,q,R,obs,spec['settings'])
                except (KeyError,ValueError,TypeError,np.linalg.LinAlgError) as exc:
                    row['refusal'] = str(exc)
                row['ms'] = call['ms']+(images.perf_counter_ns()-t0)*1.e-6
                row['tip_m'] = obs.get('tip_m')
    require(design()==spec,'changed inputs')
    emit(OUT/'predictions.json',output)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('lock',sha(OUT/'lock.json'),flush=True)


def summarize(data):
    require(list(data)==list(GROUPS),'missing camera group')
    summary = {}
    for group,cases in data.items():
        require(list(cases)==GROUPS[group] and all([r['target'] for r in seq]==list(TARGETS)
                for seq in cases.values()),'missing or swapped case')
        rows = [r for seq in cases.values() for r in seq]
        valid = [r for r in rows if 'exact' in r]
        summary[group] = dict(solved=len(valid),replayed=sum(r['replayed'] for r in rows),
            accurate_tip=sum(r['tip_mm']<=.40 for r in rows),start=sum(r['start_ok'] for r in valid),
            exact=sum(r['exact'] for r in valid),off_centre=sum(r['off_centre']>0 for r in valid),
            max_closed_mm=max((r['closed_mm'] for r in valid),default=None),
            min_room_mm=min((r['room_mm'] for r in valid),default=None),
            max_ms=max(r['ms'] for r in rows),passed=sum(r['passed'] for r in rows),
            by_target=[sum(r['passed'] for r in rows[i::4]) for i in range(4)])
    return dict(groups=summary,passed=all(s['passed']==s['replayed']==s['accurate_tip']==32
                                         for s in summary.values()),online=False,authority=False,new_families=0)


def score(pin):
    spec = design()
    lock = read(OUT/'lock.json')
    require(pin==sha(OUT/'lock.json') and lock['predictions']==sha(OUT/'predictions.json')
            and lock['start']==sha(OUT/'start.json') and read(OUT/'start.json')==spec,'changed proposals')
    model,_,_ = reach.constants()
    runtime = native.initial.LuaRuntime()
    data = read(OUT/'predictions.json')
    grades = {}
    for group,cases in data.items():
        result = grades[group] = {}
        for name,items in cases.items():
            folder = RAW[group]/name
            require(all(sha(folder/k)==v for k,v in spec['receipts'][group][name].items())
                    and sha(folder/'support.npz')==read(folder/'result.json')['support_sha256'],
                    'wrong physical record')
            log = read(folder/'run.json')
            with np.load(folder/'support.npz',allow_pickle=False) as f:
                u,v = f['u'],f['v']
                frame = geo.orthogonal([u,v,np.cross(u,v)])
            scores = result[name] = []
            for i,row in enumerate(items):
                keys = prior.keys(i)
                require(keys[0]==row['key'] and row['pin']==sha(folder/(keys[0]+'.npz'))
                        and row['digest']==optics.fingerprint(images.old.legacy.sensor(folder/(keys[0]+'.npz'))),
                        'different camera frame')
                labels = [images.old.legacy.labels(folder,log,k,sha(folder/(k+'.npz'))) for k in keys]
                require([x[0] for x in labels]==['closed','open','closed'],'wrong shutter order')
                tip_error = float(1000.*np.linalg.norm(labels[0][1]-geo.array(row['tip_m'],(3,))))
                before,current,post = [x[-1] for x in labels]
                xyz,edges = current['nodes'],current['edges']
                require(np.array_equal(before['edges'],edges) and native.exact(edges,PROGRESS[i]),
                        'missing exact starting state')
                origin = before['nodes'][PROGRESS[i],11:13].mean(0)
                with chdir(OUT):
                    original = native.sweep(runtime,model,model.pose(current['q']),xyz,edges)
                    item = earlier.score_pose(row,model,frame,xyz,edges,TARGETS[i],origin,runtime)
                reproduced = bool(np.array_equal(original,post['edges'].ravel()))
                scores.append(dict(item,key=keys[0],target=TARGETS[i],tip_mm=tip_error,replayed=reproduced,
                                   passed=bool(item['passed'] and reproduced and tip_error<=.40)))
            print(name,'graded',flush=True)
    stats = summarize(grades)
    emit(OUT/'scores.json',grades)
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
