"""Measure first-stroke transfer on autonomous 1 mm stops. No simulator or motion calls."""
import argparse
from contextlib import chdir
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_visual_projection as projection
from phase4_visual_projection import (ROOT,read,sha,emit,require,geo,reach,native,earlier,optics)
import phase4_bisector_audit as audit
from phase4_bisector_audit import SLOTS,CLOSE,archive
import run_phase4_bisector as experiment
import phase4_stationary_window as eye

ID = 'phase4_arrival_work_v1'
OUT = experiment.DATA/ID
PARENT = experiment.HOME/projection.ID
GROUPS = dict(planar=experiment.prior,bisector=experiment)
PINS = dict(planar='f50e377f7c890bddf7ad65122a1402fc5deeb03d4d314fec3bf44797216a56e7',
            bisector='88ce343ae9f0cd84502d4ff561ef9a3f29726664c0201206b2d69e1536bbfc28')


def design():
    report = read(PARENT/'summary.json')
    source = read(PARENT/'start.json')
    require(sha(PARENT/'summary.json')=='172f5e9d39192de95b9ede5feff659cfa7edf8cc5a348967548adc76a2a5ab91'
            and report['passed'] and report['lock']==sha(PARENT/'lock.json')
            and read(PARENT/'lock.json')['start']==sha(PARENT/'start.json')
            and report['scores']==sha(PARENT/'scores.json'),'unverified geometry screen')
    paths = [Path(__file__),*[PARENT/f for f in ('start.json','lock.json','summary.json','scores.json')],
             *[Path(m.__file__) for m in (projection,audit,audit.parent,eye,eye.window,eye.work,
               eye.once.original.both,eye.once.original.both.sequence,eye.window.packet,archive)]]
    refs = {}
    for group,trial in GROUPS.items():
        home = trial.HOME/trial.ID
        data = read(home/'audit/summary.json')
        require(sha(home/'audit/summary.json')==PINS[group] and data['passed'] and not data['closures']
                and data['lock']==sha(home/'lock.json') and data['start']==sha(home/'registration.json')
                and data['scores']==sha(home/'audit/scores.json'),'unverified closed trial')
        paths.extend(home/f for f in ('registration.json','lock.json','audit/summary.json','audit/scores.json'))
        batch = audit.verify(trial,data['lock'])
        require(batch['station']['cam_R']==source['rotations']['fixed'],'changed camera')
        refs[group] = data['lock']
    pins = dict(source['sources'])
    pins.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    require(all(sha(ROOT/k)==v for k,v in pins.items()),'changed reader or projection')
    return dict(id=ID,slots=SLOTS,shots=list(CLOSE),references=refs,sources=pins,
                settings=source['settings'],rotation=source['rotations']['fixed'],
                method='Compare both autonomous approach groups independently, with different orientation '
                       'and noise. All 8 snapshots per group, no new families, no selection. Use unchanged '
                       'isolated WORK on native central rays only. One read and one constrained projection '
                       'per exposure. No target, progress, future state, support or scoring input to either '
                       'reader or solver. Lock before scoring, including failures. A post-lock optical '
                       'trace may explain a refusal only, never replace a measurement.',
                gates='Per group require 8/8 unchanged held-pose controls and 8/8 complete proposals. '
                      'Require measured closed blade, prefix 0, tip within 0.40 mm, read plus solve within '
                      '200 ms excluding exposure and disk. Apply the original projected start, direction, '
                      'travel and reserve limits. No static damage at projected start, exactly six central '
                      'losses at end on the matching stationary sheet. No open frame or movement test.',
                authority=False,online=False,new_families=0)


def pixels(folder,key,log):
    path = folder/(key+'.npz')
    require(sha(path)==log['captures'][key]['sha256'],'changed exposure')
    with np.load(path,allow_pickle=False) as data,patch.dict(eye.window.packet.VIEWS,work=eye.window.VIEW):
        require(data.files==['rgb','depth','valid'],'unexpected data')
        arrays = eye.window.packet.packet('work',tuple(data[k] for k in data.files))
    require(optics.fingerprint(arrays)==log['observations'][key]['digest'],'changed pixels')
    for a in arrays:
        a.flags.writeable = False
    return arrays


def propose(call,token,config,q,spec):
    obs = call['result']
    require(obs['digest']==token and not call['late'] and 0.<=call['ms']<=200.,'late or mixed input')
    require(obs['bound'] and obs.get('mode')=='measured' and obs.get('jaw')=='closed',
            'no closed measurement')
    return projection.plan(*config,q,spec['rotation'],obs,spec['settings'])


def predict():
    spec = design()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    config = reach.constants()
    results,seen = {},set()
    with eye.channel(archive.constants()) as camera:
        for group,trial in GROUPS.items():
            cases = results[group] = {}
            for slot in SLOTS:
                folder = trial.OUT/slot
                log = read(folder/'run.json')
                shots = cases[slot] = {}
                for key in CLOSE:
                    entry = log['observations'][key]
                    raw = pixels(folder,key,log)
                    token = entry['digest']
                    require(token not in seen and entry['consumed'],'duplicate or rejected stop')
                    seen.add(token)
                    q = geo.array(entry['q'],(6,))
                    camera.reset()
                    start = perf_counter_ns()
                    call = camera.read(raw)
                    row = shots[key] = dict(call=call,digest=token)
                    try:
                        row['proposal'] = propose(call,token,config,q,spec)
                    except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:
                        row['refusal'] = str(exc)
                    row['ms'] = (perf_counter_ns()-start)*1.e-6
    require(len(seen)==16 and design()==spec,'changed inputs')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('lock',sha(OUT/'lock.json'),flush=True)


def explain(arrays):
    """Only a source location after refusal. Discard any replayed measurement."""
    with eye.once.original.install():
        try:
            eye.measure(eye.work.observe,arrays,archive.constants())
        except (ValueError,KeyError,TypeError,IndexError,ArithmeticError,np.linalg.LinAlgError) as exc:
            trace = exc.__traceback__
            stack = []
            while trace:
                f = trace.tb_frame.f_code
                if f.co_name not in ('require','check'):
                    stack.append([Path(f.co_filename).name,f.co_name,trace.tb_lineno])
                trace = trace.tb_next
            return stack[-3:]
    return []


def summarize(results):
    require(list(results)==list(GROUPS),'missing approach group')
    groups = {}
    for group,cases in results.items():
        require(list(cases)==SLOTS and all(list(s)==list(CLOSE) for s in cases.values()),'missing shot')
        rows = [r for pair in cases.values() for r in pair.values()]
        require(len({r['digest'] for r in rows})==8,'duplicate shot')
        grades = [r for r in rows if 'exact' in r]
        groups[group] = dict(shots=len(rows),held_intact=sum(r['held_intact'] for r in rows),
                             measured=sum(r['measured'] for r in rows),solved=len(grades),
                             exact=sum(r['exact'] for r in grades),off_centre=sum(r['off_centre']>0 for r in grades),
                             start=sum(r['start_ok'] and r['stage_intact'] for r in grades),
                             max_tip_mm=max((r['tip_mm'] for r in rows if r['tip_mm'] is not None),default=None),
                             max_ms=max(r['ms'] for r in rows),passed=sum(r['passed'] for r in rows))
    return dict(groups=groups,passed=all(s['passed']==s['held_intact']==8 for s in groups.values()),
                online=False,authority=False,new_families=0)


def grade(folder,key,row,log,frame,nodes,model,runtime,station):
    raw = pixels(folder,key,log)
    capture = log['observations'][key]
    actual = geo.array(log['scoring_sidecars'][key]['tcp'],(3,4))
    require(log['scoring_sidecars'][key]['stamp']==capture['stamp'] and row['digest']==capture['digest']
            and capture['steps']==dict(near=160,verify=161)[key],'swapped label')
    xyz = nodes[capture['steps']-1]
    edges = np.asarray(read(folder/'uncut.json')).ravel()
    require(native.exact(edges,0),'already cut')
    obs = row['call']['result']
    valid = bool(obs['bound'] and obs.get('mode')=='measured' and obs['jaw']=='closed')
    tip_mm = None
    if valid:
        tip = geo.orthogonal(station['cam_R'])@geo.array(obs['tip_m'],(3,))+geo.array(station['cam_t'],(3,))
        tip_mm = float(1000.*np.linalg.norm(tip-actual[:,3]))
    with chdir(OUT):
        intact = bool(np.array_equal(native.sweep(runtime,model,actual,xyz,edges),edges))
        measured = earlier.score_pose(row,model,frame,xyz,edges,3,xyz[0,11:13].mean(0),runtime)
        if 'proposal' in row:
            start = model.pose(geo.array(row['proposal']['stage_q'],(6,)))
            measured['stage_intact'] = bool(np.array_equal(native.sweep(runtime,model,start,xyz,edges),edges))
    good = bool(valid and intact and tip_mm<=.40 and measured['passed'] and measured['stage_intact'])
    return dict(measured,measured=valid,tip_mm=tip_mm,held_intact=intact,digest=row['digest'],
                mode=obs.get('mode'),diagnostic=explain(raw) if not obs['bound'] else [],passed=good)


def score(pin):
    spec = design()
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and lock['start']==sha(OUT/'start.json')
            and lock['predictions']==sha(OUT/'predictions.json') and read(OUT/'start.json')==spec,
            'changed predictions')
    data = read(OUT/'predictions.json')
    model,_,_ = reach.constants()
    runtime = native.initial.LuaRuntime()
    grades = {}
    for group,trial in GROUPS.items():
        batch = read(trial.OUT/'registration.json')
        cases = grades[group] = {}
        for slot in SLOTS:
            folder = trial.OUT/slot
            log = read(folder/'run.json')
            _,nodes,frame = audit.parent.mechanics(folder,log,read(folder/'result.json'),batch)
            cases[slot] = {key:grade(folder,key,row,log,frame,nodes,model,runtime,batch['station'])
                           for key,row in data[group][slot].items()}
    report = summarize(grades)
    emit(OUT/'scores.json',grades)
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
