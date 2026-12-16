"""Independent static tests of optical shift and closed restaging. No controls or authority."""
import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

import phase4_visual_series as prior
from phase4_visual_series import (ROOT,RAW,read,sha,emit,require,archive,images,optics,kinematics,
                                  geo,axes,native,live,reach,CASES,STATION,TRIPLET,PROGRESS,TARGETS)

ID = 'phase4_visual_restage_v1'
OUT = live.DATA/ID
HOME = live.HOME/prior.ID
MODES = ('original','midspan','restage','both')


def design():
    before = prior.design()
    stats = read(HOME/'summary.json')
    require(sha(HOME/'summary.json')=='19526a5e49f944c26fb53f8b811a85141383fec232cd035cf2b6eed010ce58b7'
            and stats['total']['controls']==32 and stats['total']['passed']==14
            and sha(HOME/'lock.json')==sha(prior.OUT/'lock.json')==stats['lock']
            and sha(prior.OUT/'predictions.json')==read(HOME/'lock.json')['predictions']
            and read(HOME/'start.json')==before and sha(HOME/'scores.json')==stats['scores'],
            'unverified series')
    pins = dict(before['sources'])
    for path in (Path(__file__),HOME/'start.json',HOME/'lock.json',HOME/'summary.json',HOME/'scores.json',
                 Path(live.near.__file__),Path(live.near.alignment.__file__)):
        pins[path.relative_to(ROOT).as_posix()] = sha(path)
    return dict(id=ID,sources=pins,parent=stats['lock'],modes=list(MODES),settings=before['settings'],
                slots=CASES,targets=list(TARGETS),online=False,authority=False,new_families=0,
                scope='Post-hoc paired geometry screen on the same locked observations. No new photographs '
                      'or independent validation. Hold the calibrated camera, optical target, axes, selected '
                      'angles, travel limits, Lua cutter and grading fixed. No given slot, true progress, '
                      'simulator position or subsequent capture in a solve.',
                design='Cross the previous fractions with centring over half the optically estimated '
                       'material span. Cross the actual stage with a hypothetical closed pose short of the '
                       'observed diagonal by the longest admissible forward displacement after reserving '
                       'the transverse component and 2 um for two solves. Require original near constraints '
                       'on each projected start and score proposed motion independently on static copies '
                       'even if that pose fails a near guard. No switching, selection, retries or command.',
                gates=before['gates']+' Additionally require all reference replays and original proposals '
                      'to agree and every hypothetical new start to meet original closed alignment and '
                      'clearance checks against the measured and independent local material front. '
                      'Distinguish exact topology alone from all functional requirements.')


def goal(mode,model,limits,plan,station,q,obs,settings):
    require(mode in MODES,'unknown mode')
    baseline = prior.project(model,limits,plan,station,q,obs,settings)
    if mode=='original':
        return baseline
    p = baseline['prefix']
    i = PROGRESS.index(p)
    R = geo.orthogonal(station['cam_R'])
    t = geo.array(station['cam_t'],(3,))
    frame = geo.orthogonal(obs['chart']['axes'])@R.T
    u,v = frame[:2]
    front = R@geo.array(obs['front_m'],(3,))+t
    far = R@geo.array(obs['chart']['far_m'],(3,))+t
    aim = R@geo.array(obs['landmark']['point_m'],(3,))+t
    a,f = settings[str(p)]
    c,s = np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))
    x,z = -c*u-s*v,c*v-s*u
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    cap = .001*plan['max_advance_mm'][i]
    pitch = float((far-front)@v)/(13-p)
    require(.0007<pitch<.0011 and line@v>.009,'invalid optical span')
    arm = .001*TARGETS[i]*f
    if mode in ('midspan','both'):
        arm = .5*((TARGETS[i]-.5)*pitch-.0001)
    shift = arm*float(line@u)/float(line@v)
    end = aim+shift*u
    start = model.pose(q)
    extra = {}
    if mode in ('restage','both'):
        available = cap-2.*geo.POSITION_M
        require(abs(shift)<available,'insufficient translation budget')
        back = np.sqrt(available**2-shift**2)
        stage_q = kinematics.solve(model,limits,q,aim-back*v,x,z)
        pose = model.pose(stage_q)
        extra = dict(stage_q=stage_q.tolist(),closed_mm=1000.*float(np.linalg.norm(pose[:,3]-start[:,3])),
                     initial=live.near.geometry(model,pose,front,u,v),
                     attitude=axes.alignment(model,pose,front,u,v))
        q,start = stage_q,pose
    else:
        delta = end-start[:,3]
        end = start[:,3]+delta*min(1.,(cap-geo.POSITION_M)/np.linalg.norm(delta))
    command = kinematics.solve(model,limits,q,end,x,z)
    pose = model.pose(command)
    length = float(np.linalg.norm(pose[:,3]-start[:,3]))
    require(.0002<=length<=cap and (pose[:,3]-start[:,3])@v>0.,'excess advance')
    return dict(extra,q=command.tolist(),prefix=p,measured=axes.alignment(model,pose,front,u,v),
                shift_mm=1000.*shift,travel_mm=1000.*length)


def predict():
    plan = design()
    data = read(prior.OUT/'predictions.json')
    cfg = reach.constants()
    station = read(STATION)['station']
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    output = {}
    for name,rows in data.items():
        folder = RAW/name
        log = read(folder/'run.json')
        items = output[name] = []
        for row in rows:
            q = reach.joint(folder,log,row['key'],row['image'])
            obs = row['call']['result']
            require(obs['digest']==row['digest'] and not row['call']['late'],'unavailable observation')
            item = dict(key=row['key'],digest=row['digest'],modes={})
            items.append(item)
            for mode in MODES:
                start = images.perf_counter_ns()
                try:
                    result = dict(proposal=goal(mode,*cfg,station,q,obs,plan['settings']))
                except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:
                    result = dict(refusal=str(exc))
                if mode=='original':
                    require(row.get('proposal')==result.get('proposal'),'unmatched control')
                item['modes'][mode] = dict(result,ms=row['call']['ms']+(images.perf_counter_ns()-start)*1.e-6)
    require(design()==plan,'setup changed')
    emit(OUT/'predictions.json',output)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('lock',sha(OUT/'lock.json'),flush=True)


def score_pose(result,model,frame,xyz,edges,target,origin,runtime):
    out = dict(ms=result['ms'],refusal=result.get('refusal'),passed=False)
    if 'proposal' not in result:
        return out
    proposal = result['proposal']
    pose = model.pose(geo.array(proposal['q'],(6,)))
    u,v = frame[:2]
    p = PROGRESS[TARGETS.index(target)]
    front = xyz[p,11:13].mean(0)
    alignment = axes.alignment(model,pose,front,u,v)
    fixture = kinematics.directions(model,pose,u,v)
    predicted = native.sweep(runtime,model,pose,xyz,edges)
    exact = native.exact(predicted,target)
    room = min(live.near.clearance(model,pose,point,v) for point in xyz[target,11:13])-.3
    losses = sorted((min(int(a),int(b)),max(int(a),int(b))) for a,b,enabled in predicted.reshape(-1,3)
                    if not enabled)
    off = native.initial.audit.off_centre(predicted)
    oriented = alignment['admissible'] and proposal['measured']['admissible'] and fixture['tool']
    start_ok = True
    if 'stage_q' in proposal:
        initial = model.pose(geo.array(proposal['stage_q'],(6,)))
        true = live.near.geometry(model,initial,origin,u,v)
        visible = proposal['initial']
        start_ok = (true['ok'] and visible['ok'] and proposal['attitude']['admissible']
                    and axes.alignment(model,initial,origin,u,v)['admissible'])
        out.update(physical_start=true,visible_start=visible,closed_mm=proposal['closed_mm'])
    passed = (start_ok and oriented and proposal['prefix']==p and .0<=result['ms']<=200.
              and room>0. and exact and not off)
    return dict(out,passed=bool(passed),start_ok=bool(start_ok),oriented=bool(oriented),exact=exact,
                room_mm=room,off_centre=len(off),losses=losses,travel_mm=proposal['travel_mm'],
                shift_mm=proposal['shift_mm'])


def summarize(data):
    require(list(data)==CASES and all([x['target'] for x in cases]==list(TARGETS) for cases in data.values()),
            'missing strokes')
    rows = [x for slot in data.values() for x in slot]
    require(all(list(x['modes'])==list(MODES) for x in rows),'missing variant')
    def stats(items):
        valid = [x for x in items if 'exact' in x]
        return dict(solved=len(valid),exact=sum(x['exact'] for x in valid),
                    start=sum(x['start_ok'] for x in valid),oriented=sum(x['oriented'] for x in valid),
                    off_centre=sum(x['off_centre']>0 for x in valid),passed=sum(x['passed'] for x in valid),
                    min_room_mm=min((x['room_mm'] for x in valid),default=None))
    scores = {}
    for mode in MODES:
        group = [x['modes'][mode] for x in rows]
        scores[mode] = dict(total=stats(group),by_target={str(t):stats(group[i::4]) for i,t in enumerate(TARGETS)})
    controls = sum(x['replayed'] for x in rows)
    matched = sum(x['matched'] for x in rows)
    return dict(comparison=scores,replayed=controls,matched=matched,online=False,authority=False,new_families=0,
                eligible=[k for k,s in scores.items() if s['total']['passed']==controls==matched==32])


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and lock['start']==sha(OUT/'start.json')
            and read(OUT/'start.json')==design() and sha(OUT/'predictions.json')==lock['predictions'],
            'unbound predictions')
    source = read(TRIPLET/'start.json')
    reports = read(HOME/'scores.json')
    data = read(OUT/'predictions.json')
    model,_,_ = reach.constants()
    runtime = native.initial.LuaRuntime()
    results = {}
    for name,items in data.items():
        folder = RAW/name
        require(all(sha(folder/key)==value for key,value in source['receipts'][name].items())
                and sha(folder/'support.npz')==read(folder/'result.json')['support_sha256'],'changed record')
        with np.load(folder/'support.npz',allow_pickle=False) as f:
            u,v = f['u'],f['v']
            frame = geo.orthogonal([u,v,np.cross(u,v)])
        log = read(folder/'run.json')
        frames = source['frames'][name]
        rows = results[name] = []
        for i,item in enumerate(items):
            keys = prior.keys(i)
            require(item['key']==keys[0] and item['digest']==optics.fingerprint(
                    prior.paired.load(folder,keys[0],frames[keys[0]])),'different image')
            before,current,post = [images.old.legacy.labels(folder,log,k,frames[k]['sha256'])[-1] for k in keys]
            xyz,edges = current['nodes'],current['edges']
            origin = before['nodes'][PROGRESS[i],11:13].mean(0)
            require(native.exact(edges,PROGRESS[i]) and np.array_equal(edges,before['edges']),'wrong order')
            with chdir(OUT):
                baseline = native.sweep(runtime,model,model.pose(current['q']),xyz,edges)
                modes = {k:score_pose(r,model,frame,xyz,edges,TARGETS[i],origin,runtime)
                         for k,r in item['modes'].items()}
            control = reports[name][i]
            matched = all(modes['original'][k]==control[k] for k in ('exact','off_centre','room_mm','travel_mm'))
            rows.append(dict(target=TARGETS[i],matched=matched,modes=modes,
                             replayed=bool(np.array_equal(baseline,post['edges'].ravel()))))
        print(name,'graded',flush=True)
    stats = summarize(results)
    emit(OUT/'scores.json',results)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print({k:r['total'] for k,r in stats['comparison'].items()},stats['eligible'],flush=True)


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
