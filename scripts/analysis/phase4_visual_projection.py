"""Joint start/end feasibility of a hypothetical optical stroke. No control interface."""
import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

import phase4_visual_transfer as prior_study
from phase4_visual_transfer import (prior,earlier,live,ROOT,RAW,LIGHT,GROUPS,PROGRESS,TARGETS,images,
                                    native,read,sha,emit,reach,require,axes,geo,kinematics,optics,summarize)

ID = 'phase4_visual_projection_v1'
OUT = live.DATA/ID
HOME = live.HOME/prior_study.ID


def design():
    plan = prior_study.design()
    record = read(HOME/'summary.json')
    require(sha(HOME/'summary.json')=='4890eb566cede87644139b12c844ead47e610c1e8613f18ce9e006ab474d54d9'
            and record['lock']==sha(HOME/'lock.json') and record['scores']==sha(HOME/'scores.json')
            and read(HOME/'start.json')==plan and record['groups']['off_axis']['start']==30,
            'different prior geometry')
    for path in (Path(__file__),Path(prior_study.__file__),HOME/'summary.json',HOME/'scores.json',
                 HOME/'lock.json',HOME/'start.json'):
        plan['sources'][path.relative_to(ROOT).as_posix()] = sha(path)
    plan.update(id=ID,parent=record['lock'],
                change='Retain every optical proposal before projecting both ends onto the segment from '
                       'the ideal observed start (1 mm before the front) to the proposed end. Pick the '
                       'closest closed start to the ideal within reach. Reserve 2 um of IK travel. Leave '
                       '0.05 mm margin inside the 0.40 mm position limit. Shorten the end only when '
                       'needed and by at most 0.15 mm. No raising forward reach, no movement policy, '
                       'no fallback. Score all previous failures again, on the same data. '
                       'This is an exploratory change after inspecting both camera groups.')
    return plan


def segment(front,v,goal,cap):
    """Closest feasible start to the measured 1 mm setback on the intended approach ray."""
    v = geo.array(v,(3,))
    require(abs(np.linalg.norm(v)-1.)<1.e-6 and cap in (.003,.002),'unknown stroke')
    ideal = geo.array(front,(3,))-.001*v
    delta = geo.array(goal,(3,))-ideal
    distance = float(np.linalg.norm(delta))
    require(delta@v>.0002 and distance>.0002,'backward or empty stroke')
    ray = delta/distance
    budget = cap-2.*geo.POSITION_M
    length = min(distance,budget)
    offset = min(.00035,distance-length)
    loss = max(0.,distance-length-offset)
    require(loss<=.00015 and np.linalg.norm(np.cross(offset*ray,v))<=.00028,
            'insufficient geometric margin')
    start = ideal+offset*ray
    return start,start+length*ray,1000.*loss


def plan(model,limits,protocol,q,R,obs,settings):
    require(obs['bound'] and obs['mode']=='measured' and obs['jaw']=='closed','missing observation')
    mark = obs['landmark']
    p = mark['prefix']
    require(type(p) is int and p in PROGRESS and mark['cross_checked'] is False,'unknown prefix')
    index = PROGRESS.index(p)
    baseline = prior_study.plan(model,limits,protocol,q,R,obs,settings)
    R = geo.orthogonal(R)
    u,v,_ = geo.orthogonal(obs['chart']['axes'])@R.T
    tip = geo.array(obs['tip_m'],(3,))
    original = model.pose(q)
    front = original[:,3]+R@(geo.array(obs['front_m'],(3,))-tip)
    cap = .001*protocol['max_advance_mm'][index]
    initial = model.pose(baseline['stage_q'])
    target = model.pose(baseline['q'])
    a,b,loss = segment(front,v,target[:,3],cap)
    x,z = initial[:,0],initial[:,2]
    start_q = kinematics.solve(model,limits,q,a,x,z)
    pose = model.pose(start_q)
    end_q = kinematics.solve(model,limits,start_q,b,x,z)
    end = model.pose(end_q)
    travelled = float(np.linalg.norm(end[:,3]-pose[:,3]))
    require(.0002<=travelled<=cap and (end[:,3]-pose[:,3])@v>0.
            and (end[:,3]-target[:,3])@v<geo.POSITION_M,'invalid projected reach')
    return dict(prefix=p,q=end_q.tolist(),stage_q=start_q.tolist(),shift_mm=baseline['shift_mm'],
                loss_mm=loss,travel_mm=1000.*travelled,
                closed_mm=1000.*float(np.linalg.norm(pose[:,3]-original[:,3])),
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
                                   loss_mm=row.get('proposal',{}).get('loss_mm'),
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
