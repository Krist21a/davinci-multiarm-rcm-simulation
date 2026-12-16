"""Independent static comparisons at autonomous closed stops. No motion API or fallback."""
import argparse
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_arrival_work as prior
from phase4_arrival_work import (ROOT,experiment,SLOTS,CLOSE,GROUPS,projection,read,sha,emit,require,
                                geo,reach,native,audit,archive,pixels)
import phase4_near_landmark as eye

ID = 'phase4_arrival_surface_v1'
OUT = experiment.DATA/ID
HOME = experiment.HOME/prior.ID
MODES = ('relative','station')


def design():
    spec = prior.design()
    result = read(HOME/'summary.json')
    require(sha(HOME/'summary.json')=='224bdf54c6fc3b49844d1d2a10d4c2110702c386e967b876d163a94b0dd26e3b'
            and result['lock']==sha(HOME/'lock.json') and result['scores']==sha(HOME/'scores.json')
            and read(HOME/'start.json')==spec and sha(HOME/'start.json')==read(HOME/'lock.json')['start']
            and all(r['measured']==0 for r in result['groups'].values()),'unverified refusals')
    station = read(experiment.HOME/experiment.ID/'registration.json')['station']
    require(all(read(t.HOME/t.ID/'registration.json')['station']==station for t in GROUPS.values())
            and spec['rotation']==station['cam_R'],'not a fixed station')
    paths = [Path(__file__),eye.surface.GEOMETRY,*[HOME/f for f in ('start.json','lock.json','scores.json',
             'summary.json')],*[Path(m.__file__) for m in (eye,eye.near,eye.near.previous,eye.surface,
             eye.sensor,eye.surface.previous,eye.near.previous.contour,eye.near.previous.contour.original)]]
    spec['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(spec,id=ID,station=station,modes=list(MODES),parent=result['lock'],
                method='Post-hoc test after both groups refused the old blade fit. Use the independent '
                       'pre-existing near tip, continuous entrance contour, chord agreement and measured '
                       'zero prefix on the same native shutter. Retain the calibrated local skin estimate. '
                       'Lock two separate projections for every frame. Relative uses visual target minus '
                       'visual tip. Station uses the fixed camera calibration for the same observed target '
                       'and encoder pose as origin. Both require near checks for visual and encoder tips '
                       'and their mutual agreement. No per-shot transform, calibration update, switch or '
                       'fallback. Each mode and group separately requires every original gate. Static '
                       'uncut hypothesis only. Original 16 refusals stand, no replacement of online gates.')


def anchored(mode,obs,pose,station,model):
    """Map the optical chart into the planning frame while retaining the vision measurement."""
    require(mode in MODES and obs['uncut_hypothesis'] is True and obs['jaw']=='closed'
            and obs['mode']=='measured' and obs['bound'] is True,'unsupported measurement')
    mark = obs['landmark']
    require(type(mark['prefix']) is int and mark['prefix']==0 and mark['cross_checked'] is False,
            'not an entry hypothesis')
    R = geo.orthogonal(station['cam_R'])
    t = geo.array(station['cam_t'],(3,))
    tip = geo.array(obs['tip_m'],(3,))
    front = geo.array(obs['front_m'],(3,))
    point = geo.array(mark['point_m'],(3,))
    require(np.linalg.norm(tip+geo.array(mark['displacement_m'],(3,))-point)<1.e-9,'unbound target')
    u,v,_ = geo.orthogonal(obs['chart']['axes'])@R.T
    optical = pose.copy()
    optical[:,3] = R@tip+t
    require(np.linalg.norm(optical[:,3]-pose[:,3])<=.0004 and all(
            experiment.prior.near.geometry(model,x,R@front+t,u,v)['ok'] for x in (optical,pose)),
            'inconsistent closed position')
    if mode=='relative':
        return obs
    # Equivalent to adding R*target+t-FK to the current FK. Do not change the reader output.
    origin = R.T@(pose[:,3]-t)
    return dict(obs,tip_m=origin.tolist(),landmark=dict(mark,displacement_m=(point-origin).tolist()))


def solve(call,token,mode,config,q,spec):
    obs = call['result']
    require(obs['digest']==token and not call['late'] and 0.<=call['ms']<=200. and obs['bound'],
            'no current measurement')
    chart = anchored(mode,obs,config[0].pose(q),spec['station'],config[0])
    return projection.plan(*config,q,spec['rotation'],chart,spec['settings'])


def predict():
    spec = design()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    config = reach.constants()
    data,seen = {},set()
    with eye.channel(archive.constants()) as camera:
        for group,trial in GROUPS.items():
            cases = data[group] = {}
            for slot in SLOTS:
                folder = trial.OUT/slot
                log = read(folder/'run.json')
                shots = cases[slot] = {}
                for key in CLOSE:
                    entry = log['observations'][key]
                    raw = pixels(folder,key,log)
                    token = entry['digest']
                    require(token not in seen and entry['consumed'],'repeated or unverified stop')
                    seen.add(token)
                    q = geo.array(entry['q'],(6,))
                    camera.reset()
                    call = camera.read(raw)
                    modes = {}
                    shots[key] = dict(digest=token,call=call,modes=modes)
                    for mode in MODES:
                        row = modes[mode] = {}
                        start = perf_counter_ns()
                        try:
                            row['proposal'] = solve(call,token,mode,config,q,spec)
                        except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:
                            row['refusal'] = str(exc)
                        row['ms'] = call['ms']+(perf_counter_ns()-start)*1.e-6
    require(len(seen)==16 and design()==spec,'changed sources')
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('lock',sha(OUT/'lock.json'),flush=True)


def summarize(grades):
    require(list(grades)==list(MODES),'missing method')
    stats = {mode:prior.summarize(grades[mode]) for mode in MODES}
    digests = [[r['digest'] for cases in v.values() for shots in cases.values() for r in shots.values()]
               for v in grades.values()]
    require(digests[0]==digests[1] and len(set(digests[0]))==16,'unpaired inputs')
    return dict(comparison=stats,online=False,authority=False,new_families=0)


def score(pin):
    spec = design()
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==spec
            and sha(OUT/'start.json')==lock['start'] and sha(OUT/'predictions.json')==lock['predictions'],
            'unbound forecasts')
    data = read(OUT/'predictions.json')
    model,_,_ = reach.constants()
    runtime = native.initial.LuaRuntime()
    grades = {mode:{} for mode in MODES}
    with patch.object(prior,'OUT',OUT),patch.object(prior,'explain',lambda a:[]):
        for group,trial in GROUPS.items():
            batch = read(trial.OUT/'registration.json')
            for mode in MODES:
                grades[mode][group] = {}
            for slot in SLOTS:
                folder = trial.OUT/slot
                log = read(folder/'run.json')
                _,nodes,frame = audit.parent.mechanics(folder,log,read(folder/'result.json'),batch)
                for mode in MODES:
                    shots = grades[mode][group][slot] = {}
                    for key,record in data[group][slot].items():
                        row = dict(record['modes'][mode],call=record['call'],digest=record['digest'])
                        shots[key] = prior.grade(folder,key,row,log,frame,nodes,model,runtime,batch['station'])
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
