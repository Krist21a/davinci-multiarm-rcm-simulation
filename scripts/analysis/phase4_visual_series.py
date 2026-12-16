"""Image-only stroke proposals on four independent pre-stroke snapshots per P1 trajectory."""
import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

import phase4_triplet_read as images
from phase4_triplet_read import ROOT,RAW,rig,read,sha,emit,require,archive,paired,optics
import phase4_stationary_once as reader
import phase4_near_center as kinematics
import phase4_bisector as axes
import phase3_sequence_sweep as native
from phase4_near_center import geo,reach,live

ID = 'phase4_visual_series_v1'
OUT = live.DATA/ID
TRIPLET = live.HOME/rig.ID
PHASE3 = ROOT/'config/task/phase3_closed_loop_v1.json'
STATION = live.HOME/live.ID/'registration.json'
PROGRESS = (0,3,5,7)
TARGETS = (3,5,7,9)
CASES = rig.NAMES
CONTROL = 'b2b8a79fd70f831b2d468d85bef66d4359bdf753a069a1a67fccdc36653dbedf'


def design():
    report = read(TRIPLET/'summary.json')
    require(sha(TRIPLET/'summary.json')==CONTROL and report['identical']==8
            and report['lock']==sha(TRIPLET/'lock.json') and report['scores']==sha(TRIPLET/'scores.json')
            and read(TRIPLET/'lock.json')['start']==sha(TRIPLET/'start.json')
            and sha(STATION)==read(STATION.parent/'audit/summary.json')['start']
            and read(STATION.parent/'audit/summary.json')['passed'],'unverified development source')
    model,_,_ = reach.constants()
    pivot = model.blade_local()[0][0]
    settings = {'0':[float(.5*np.degrees(np.arctan2(pivot[0],-pivot[2]))),.5]}
    files = [Path(__file__),Path(native.__file__),Path(native.initial.__file__),native.initial.TISSUE,
             Path(axes.__file__),Path(axes.optical.__file__),Path(reader.__file__),Path(reader.original.__file__),
             Path(reader.original.closed.__file__),reader.original.closed.FIT,Path(kinematics.__file__),
             Path(reach.__file__),Path(geo.tool_pose.__file__),Path(images.__file__),Path(images.old.legacy.__file__),
             ROOT/'scripts/analysis/phase3_series_alignment.py',ROOT/'scripts/analysis/phase3_midpoint.py',
             ROOT/'scripts/tests/test_lua_safety.py',ROOT/'scripts/task/seam_damage_v2.py',PHASE3,
             STATION,reach.CAL,reach.DESIGN,TRIPLET/'start.json',TRIPLET/'summary.json',TRIPLET/'lock.json',
             *[Path(m.__file__) for m in reader.DATUM]]
    for key,ref in read(PHASE3)['screens'].items():
        p = ROOT/ref['summary']
        require(sha(p)==ref['sha256'],'changed registered angle')
        settings[key] = read(p)['selected']
        files.append(p)
    require(list(map(int,settings))==list(PROGRESS),'incomplete settings')
    return dict(id=ID,parent=CONTROL,slots=CASES,targets=list(TARGETS),settings=settings,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                scope='Post-hoc evaluation on known unprinted P1 triplets. All four current closed check '
                      'images per slot, independent snapshots, no new mechanical families. No history of '
                      'commanded targets, future joints, simulator positions or structural labels in a solve. '
                      'The archived starting points were mechanically staged. The original wide READ failed. '
                      'This test cannot issue a command and cannot certify a closure or the endpoint.',
                design='Frozen isolated closed WORK observer, current camera image and calibrated fixed '
                       'station. Take progress only from the current landmark. Recenter its calibrated '
                       'diagonal by the pre-existing Phase 3 angle and fraction of the material span. '
                       'Translate from current FK to the camera target with the full Euclidean norm capped '
                       'at the appropriate travel minus 1 um. No fits, search, retries or substitute '
                       'estimates. Preserve refusals. Lock all 32 results before reading physical labels.',
                gates='Require 32/32 native Lua replays to reproduce original subsequent connectivity. '
                      'Require each proposal to solve within 200 ms including isolated read and IK, output '
                      'the correct prefix and exact central topology, no collateral or partial overrun, '
                      'positive physical reserve at the protected station after 0.3 mm radius, and pass '
                      'the existing three 5 degree optical direction and 1.5 mm lateral checks on the '
                      'measured chart and against the independent frame. Report the historical mechanical '
                      'fixture cosine separately. No closed-loop, open-image or optical row clearance claim.',
                online=False,authority=False,new_families=0)


def project(model,limits,plan,station,q,obs,settings):
    require(obs.get('bound') is True and obs.get('mode')=='measured' and obs.get('jaw')=='closed'
            and obs.get('landmark') and obs.get('chart'),'no material or tool')
    mark,chart = obs['landmark'],obs['chart']
    p = mark['prefix']
    require(type(p) is int and p in PROGRESS and mark['cross_checked'] is False
            and geo.in_limits(q,limits,3.),'unsupported landmark')
    R = geo.orthogonal(station['cam_R'])
    t = geo.array(station['cam_t'],(3,))
    frame = geo.orthogonal(chart['axes'])@R.T
    u,v = frame[:2]
    start = model.pose(q)[:,3]
    tip = R@geo.array(obs['tip_m'],(3,))+t
    front = R@geo.array(obs['front_m'],(3,))+t
    aim = R@geo.array(mark['point_m'],(3,))+t
    require(np.allclose(aim-tip,R@geo.array(mark['displacement_m'],(3,)),atol=1.e-9,rtol=0.)
            and np.linalg.norm(tip-start)<=.0004,'optical binding error')
    i = PROGRESS.index(p)
    a,f = settings[str(p)]
    c,s = np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))
    x,z = -c*u-s*v,c*v-s*u
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    require(line@v>.009,'backward blade')
    shift = .001*TARGETS[i]*f*float(line@u)/float(line@v)
    delta = aim+shift*u-start
    cap = .001*plan['max_advance_mm'][i]
    require(delta@v>=.0002,'nonforward stroke')
    delta *= min(1.,(cap-geo.POSITION_M)/np.linalg.norm(delta))
    command = kinematics.solve(model,limits,q,start+delta,x,z)
    end = model.pose(command)
    length = float(np.linalg.norm(end[:,3]-start))
    require(.0002<=length<=cap and (end[:,3]-start)@v>0.,'invalid projected travel')
    fit = axes.alignment(model,end,front,u,v)
    return dict(q=command.tolist(),prefix=p,measured=fit,shift_mm=1000.*shift,travel_mm=1000.*length)


def keys(i):
    return f'aux/{3*i:03d}_work',f'{2*i+2:03d}_work',f'aux/{3*i+1:03d}_work'


def predict():
    plan = design()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    cfg = reach.constants()
    station = read(STATION)['station']
    source = read(TRIPLET/'start.json')
    data,seen = {},set()
    with reader.channel(*archive.constants()) as camera:
        for name in CASES:
            folder = RAW/name
            require(sha(folder/'run.json')==source['receipts'][name]['run.json'],'changed run')
            log = read(folder/'run.json')
            rows = data[name] = []
            for i in range(4):
                key = keys(i)[0]
                meta = source['frames'][name][key]
                require(all(np.allclose(meta[k],station[k],rtol=0.,atol=1.e-6) for k in station),
                        'camera calibration mismatch')
                pixels = paired.load(folder,key,meta)
                token = optics.fingerprint(pixels)
                require(token not in seen,'duplicate exposure')
                seen.add(token)
                q = reach.joint(folder,log,key,meta['sha256'])
                camera.reset()
                item = dict(key=key,digest=token,image=meta['sha256'])
                rows.append(item)
                clock = images.perf_counter_ns()
                call = camera.read(pixels)
                item['call'] = call
                try:
                    require(not call['late'] and call['result']['digest']==token,'unverified pixels')
                    item['proposal'] = project(*cfg,station,q,call['result'],plan['settings'])
                except (ValueError,KeyError,TypeError,np.linalg.LinAlgError) as exc:
                    item['refusal'] = str(exc)
                item['ms'] = (images.perf_counter_ns()-clock)*1.e-6
            print(name,'recorded',len(rows),flush=True)
    require(plan==design() and len(seen)==32,'acquisition changed')
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('lock',sha(OUT/'lock.json'),flush=True)


def grade(row,i,folder,log,frames,frame,model,runtime):
    before,opened,after = keys(i)
    source = frames[before]
    require(row['key']==before and row['image']==source['sha256']
            and source['stamp']<frames[opened]['stamp']<frames[after]['stamp']
            and row['digest']==optics.fingerprint(paired.load(folder,before,source)),'mixed observations')
    labels = [images.old.legacy.labels(folder,log,k,frames[k]['sha256']) for k in (before,opened,after)]
    require([x[0] for x in labels]==['closed','open','closed'],'aperture order changed')
    initial,current,post = [x[-1] for x in labels]
    edges,xyz = current['edges'],current['nodes']
    require(np.array_equal(initial['edges'],edges) and native.exact(edges,PROGRESS[i]),'bad starting topology')
    replay = native.sweep(runtime,model,model.pose(current['q']),xyz,edges)
    target = TARGETS[i]
    out = dict(target=target,key=before,ms=row['ms'],replayed=bool(np.array_equal(replay,post['edges'].ravel())),
               control_exact=native.exact(replay,target),refusal=row.get('refusal'),passed=False)
    if 'proposal' not in row:
        return out
    plan = row['proposal']
    pose = model.pose(geo.array(plan['q'],(6,)))
    u,v = frame[:2]
    front = xyz[PROGRESS[i],11:13].mean(0)
    physical = axes.alignment(model,pose,front,u,v)
    fixture = kinematics.directions(model,pose,u,v)
    predicted = native.sweep(runtime,model,pose,xyz,edges)
    exact = native.exact(predicted,target)
    room = min(live.near.clearance(model,pose,point,v) for point in xyz[target,11:13])-.3
    missed = len(native.initial.audit.off_centre(predicted))
    good = (out['replayed'] and 0.<=row['ms']<=200. and plan['prefix']==PROGRESS[i] and room>0.
            and plan['measured']['admissible'] and physical['admissible'] and fixture['tool']
            and not missed and exact)
    return dict(out,prefix=plan['prefix'],measured=plan['measured'],physical=physical,fixture=fixture,
                room_mm=room,exact=exact,off_centre=missed,travel_mm=plan['travel_mm'],
                shift_mm=plan['shift_mm'],passed=bool(good))


def summarize(grades):
    require(list(grades)==CASES and all([r['target'] for r in seq]==list(TARGETS) for seq in grades.values()),
            'incomplete series')
    def group(rows):
        valid = [r for r in rows if 'exact' in r]
        return dict(cases=len(rows),solved=len(valid),controls=sum(r['replayed'] for r in rows),
                    original_exact=sum(r['control_exact'] for r in rows),
                    maximum_ms=max(r['ms'] for r in rows),timely=sum(0<=r['ms']<=200. for r in rows),
                    exact=sum(r['exact'] for r in valid),off_centre=sum(bool(r['off_centre']) for r in valid),
                    measured=sum(r['measured']['admissible'] for r in valid),
                    physical=sum(r['physical']['admissible'] for r in valid),
                    mechanical_fixture=sum(r['fixture']['blade'] for r in valid),
                    clearance=sum(r['room_mm']>0 for r in valid),
                    min_room_mm=min((r['room_mm'] for r in valid),default=None),
                    passed=sum(r['passed'] for r in rows))
    all_rows = group([r for seq in grades.values() for r in seq])
    return dict(stations={str(p):group([s[i] for s in grades.values()]) for i,p in enumerate(TARGETS)},
                total=all_rows,passed=all_rows['passed']==all_rows['controls']==32,online=False,
                authority=False,new_families=0)


def score(pin):
    lock = read(OUT/'lock.json')
    require(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==design()
            and lock['start']==sha(OUT/'start.json') and lock['predictions']==sha(OUT/'predictions.json'),
            'unbound estimates')
    source = read(TRIPLET/'start.json')
    data = read(OUT/'predictions.json')
    model,_,_ = reach.constants()
    runtime = native.initial.LuaRuntime()
    results = {}
    for name,items in data.items():
        folder = RAW/name
        require(all(sha(folder/key)==value for key,value in source['receipts'][name].items())
                and sha(folder/'support.npz')==read(folder/'result.json')['support_sha256'],
                'changed source fixture')
        with np.load(folder/'support.npz',allow_pickle=False) as f:
            u,v = f['u'],f['v']
            frame = geo.orthogonal([u,v,np.cross(u,v)])
        log = read(folder/'run.json')
        with chdir(OUT):
            results[name] = [grade(item,i,folder,log,source['frames'][name],frame,model,runtime)
                             for i,item in enumerate(items)]
    report = summarize(results)
    emit(OUT/'scores.json',results)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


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
