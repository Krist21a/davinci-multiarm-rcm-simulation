"""Paired image-only reread of all stationary openings. No simulator interface."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_station_open as previous
from run_phase4_station_open import ROOT,HOME,DATA,SLOTS,check,read,emit,sha,gate,grade
import phase4_first_advance as path
import phase4_open_surface_entry as eye

ID = 'phase4_open_surface_entry_v1'
OUT,PRIOR = DATA/ID,HOME/previous.ID
PIN = 'c4205f520f71b60b08ed50e5f0d657f04e94615efa9f83b76cd30fd74f157e30'


def plan():
    batch = previous.registration()
    info = read(PRIOR/'audit/summary.json')
    check(sha(PRIOR/'audit/summary.json')==PIN and info['stationary_passed'] and info['verified']==4
          and not info['passed'] and info['physical']==sha(PRIOR/'lock.json')
          and info['scores']==sha(PRIOR/'audit/scores.json') and info['lock']==sha(PRIOR/'audit/lock.json')
          and read(PRIOR/'audit/lock.json')['predictions']==sha(previous.OUT/'audit/predictions.json')
          and read(PRIOR/'registration.json')==batch,'unverified parent')
    files = [Path(__file__),Path(path.__file__),Path(eye.__file__)]
    for key in ('registration','lock','audit/summary','audit/scores','audit/lock','audit/start'):
        f = PRIOR/(key+'.json')
        check(sha(f)==sha(previous.OUT/(key+'.json')),'changed parent')
        files.append(f)
    sources = batch['acquisition_sources']
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'unverified sources')
    return dict(id=ID,sources=sources,physical=info['physical'],slots=SLOTS,parent=PIN,
        scope='Known frames only. One isolated reread per slot. No movement or new eligibility.',
        method='Keep original stationary tip exactly. Recover fresh bilateral front and local uncut '
               'surface from the same shutter. Require original committed reference and first-stage '
               'alignment. Prior position can veto only. Cap IK travel by Q5 and both axial distances, '
               'reserve 2 um of IK error, shorten by <=0.15 mm, require positive analytic margin at '
               'the estimated next intact line after 0.30 mm. No substitution, tuning or retry.',
        criteria='4/4 unchanged blade observations <0.05 mm, isolated reader <=200 ms, target '
                 'change <=0.05 mm, projected length 0.2..3 mm, native static exact three, '
                 'positive room, aligned, intact. No time credit for online decisions or camera visits.')


def predict(protocol):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',protocol)
    lock = read(PRIOR/'lock.json')
    bundle = {}
    with (patch.dict(grade.host.packet.VIEWS,work=grade.window.VIEW),
          eye.channel(grade.archive.constants()) as camera):
        for name in SLOTS:
            camera.reset()
            arrays = grade.frame(previous.OUT/name,'open',lock[name+'/open.npz'])
            bundle[name] = camera.read(arrays)
    check(plan()==protocol,'changed during replay')
    emit(OUT/'predictions.json',bundle)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def score(protocol,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==protocol
          and read(OUT/'lock.json')=={k:sha(OUT/(k+'.json')) for k in ('start','predictions')},'unsealed')
    batch = read(PRIOR/'registration.json')
    lock = read(PRIOR/'lock.json')
    calls = read(OUT/'predictions.json')
    check(list(calls)==SLOTS,'missing frame')
    model,limits,_ = grade.reach.constants()
    bind = gate.bind
    runtime = grade.stage.native.LuaRuntime()
    scores = {}
    for name,call in calls.items():
        folder = previous.OUT/name
        for f in ('run.json','uncut.json','support.npz','open.npz'):
            check(sha(folder/f)==lock[name+'/'+f],'changed sidecar')
        log = read(folder/'run.json')
        obs = call['result']
        row = dict(log['open'],call=call)
        old = log['open']['call']['result']
        same = {k:v for k,v in obs.items() if k not in ('entrance','failed_at')}==old
        last = log['observations']['settled']
        ticket = gate.proposal(log['pair'],log['observations'],last['stamp'],last['q'])
        verdict = scores[name] = dict(same=same,ms=call['ms'],failed_at=obs.get('failed_at'),passed=False)
        veto = bind.host.Veto(*bind.host.parameters())
        bind.checked(veto,log['pair'])
        try:
            previous.require_station(obs)
            proposal = path.propose(row,last,ticket,batch['station'],model,limits,veto)
        except (ValueError,bind.fsm.Stop) as exc:
            verdict.update(refusal=str(exc))
            print(name,verdict)
            continue
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            xyz = z['nodes'][gate.AT_OPEN-1]
            frame = grade.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        tcp = log['open_sidecar']['tcp']
        error = path.distance(np.asarray(tcp)[:,3],proposal['tip'])
        static = grade.stage.original.projection(runtime,folder,'settled',dict(row,decision=proposal),
                                                 model,tcp,frame,xyz)
        verdict.update(proposal=proposal,static=static,tip_mm=error,
                       passed=same and error<.05 and static['passed'] and 0.<call['ms']<=200.)
        print(name,verdict['passed'],proposal['change_mm'],proposal['projection']['travel_mm'],
              proposal['margin_mm'],static['room_mm'],static['exact_three'])
    successes = sum(x['passed'] for x in scores.values())
    report = dict(slots=len(scores),unchanged=sum(s['same'] for s in scores.values()),
                  verified=successes,passed=successes==4,new_families=0,authority=False)
    check(plan()==protocol and sha(OUT/'lock.json')==pin,'changed during scoring')
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--score')
    args = parser.parse_args()
    protocol = plan()
    if args.score:
        score(protocol,args.score)
    else:
        predict(protocol)
