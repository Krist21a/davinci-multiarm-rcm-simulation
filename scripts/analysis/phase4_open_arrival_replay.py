"""Isolated reread of the stationary and advanced shutters before checking first-bite feasibility."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_first_advance_v2 as previous
from run_phase4_first_advance_v2 import ROOT,DATA,HOME,SLOTS,read,sha,emit,check,grade
import phase4_open_arrival as eye
import phase4_first_bite as bite

ID = 'phase4_open_arrival_v1'
OUT,PRIOR = DATA/ID,HOME/previous.ID
PIN = 'd1b0c7e9480eac4de57ae5599a60eb64f2b01c5f67f774875a36ca6c2e0d18af'


def plan():
    batch = previous.registration()
    study = read(PRIOR/'audit/summary.json')
    check(batch==read(PRIOR/'registration.json') and sha(PRIOR/'audit/summary.json')==PIN
          and study['advance_passed'] and not study['passed'] and not study['cut_authority']
          and study['advanced']==study['arrived']==study['exact']==4
          and study['physical']==sha(PRIOR/'lock.json') and study['lock']==sha(PRIOR/'audit/lock.json')
          and study['scores']==sha(PRIOR/'audit/scores.json') and read(PRIOR/'audit/lock.json')['predictions']
          ==sha(previous.OUT/'audit/predictions.json'),'changed advance evidence')
    files = [Path(__file__),Path(bite.__file__),Path(eye.__file__),HOME/'phase4_first_advance_visibility_v1.json']
    for key in ('registration','lock','audit/start','audit/summary','audit/scores','audit/lock'):
        f = PRIOR/(key+'.json')
        check(sha(f)==sha(previous.OUT/(key+'.json')),'stale record')
        files.append(f)
    sources = batch['acquisition_sources']
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    return dict(id=ID,slots=SLOTS,sources=sources,parent=PIN,physical=study['physical'],
        method='Exploratory after 3 wall rejections. On the same four pairs use optical edge-to-tip distance '
               '8..10 mm only to select the arrival reader. Fit two disjoint sets of exposed columns on '
               'both sides and an adjacent visible tangent. Reject any ambiguous, discontinuous or unverified '
               'metal shadow. Keep the original approach unchanged and the original real UNCUT reference. '
               'No index, mechanical labels or past measurements in the isolated worker.',
        gates='All four before images unchanged, 4/4 arrival charts, all individual rereads <=200 ms, '
              'identical tip measurement <0.05 mm actual error and current front <=0.40 mm. Require '
              'target change <0.05 mm, both image and FK residual <=0.15 mm, original alignment and Q5 '
              'room, positive forward and analytic margins, native static exact three with room >0. '
              'Reject stale stamp, serial, digest, axis and repeat use. No command or new acceptance credit.')


def predict(protocol):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',protocol)
    pins = read(PRIOR/'lock.json')
    predictions = {}
    with patch.dict(grade.host.packet.VIEWS,work=grade.window.VIEW),eye.channel(grade.archive.constants()) as cam:
        for n in SLOTS:
            cam.reset()
            predictions[n] = {}
            for tag in ('open','advanced'):
                arrays = grade.frame(previous.OUT/n,tag,pins[n+'/'+tag+'.npz'])
                predictions[n][tag] = cam.read(arrays)
    check(plan()==protocol,'changed during read')
    emit(OUT/'predictions.json',predictions)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def negatives(row):
    q = np.asarray(row['q'])
    args = [row,row['stamp'],row['steps'],row['shutter']['serial'],row['shutter']['sensor'],q,row['jaws']]
    def refuse(p,values):
        try:
            p.spend(*values)
        except ValueError:
            return
        raise ValueError('authorized a changed command')
    p = bite.Permit(row)
    p.spend(*args)
    refuse(p,args)
    for i,changed in [(1,row['stamp']+.05),(3,9),(0,dict(row,digest='a'*64)),(5,q+1.e-7)]:
        p = bite.Permit(row)
        bad = list(args)
        bad[i] = changed
        refuse(p,bad)
        refuse(p,args)
    return 9


def score(protocol,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==protocol and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')},'changed predictions')
    pins = read(PRIOR/'lock.json')
    bundle = read(OUT/'predictions.json')
    batch = read(PRIOR/'registration.json')
    model,_,_ = grade.reach.constants()
    runtime = grade.stage.native.LuaRuntime()
    check(list(bundle)==SLOTS,'missing exposure')
    grades = {}
    for n,calls in bundle.items():
        folder = previous.OUT/n
        for name in ('run.json','result.json','support.npz','uncut.json','open.npz','advanced.npz'):
            check(sha(folder/name)==pins[n+'/'+name],'changed evidence')
        log,r = read(folder/'run.json'),read(folder/'result.json')
        opened = log['open']
        row = dict(log['advanced'],call=calls['advanced'])
        obs = row['call']['result']
        ticket = log['opening']['ticket']
        prior = log['advanced']['call']['result']
        same = calls['open']['result']==opened['call']['result']
        unchanged = all(obs.get(k)==prior[k] for k in prior if k not in ('entrance','failed_at'))
        timely = all(not a['late'] and 0.<a['ms']<=200. for a in calls.values())
        result = grades[n] = dict(unchanged=same,tool=unchanged,timely=timely,failed_at=obs.get('failed_at'),
            passed=False,negative=0,reader_ms=[v['ms'] for v in calls.values()])
        try:
            decision = bite.evaluate(previous.arrival,row,opened,batch['station'],model,
                                     ticket['review']+ticket['exposures'])
        except (ValueError,bite.bind.fsm.Stop) as exc:
            result['reason'] = str(exc)
            print(n,result)
            continue
        # Replay the one-use binding as a negative control only. No live interlock here.
        example = dict(row,decision=decision)
        result['negative'] = negatives(example)
        physical = grade.stroke(folder,log,r,runtime)
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            origin = z['nodes'][194,0,11:13].mean(0)
        actual = np.asarray(log['advanced_sidecar']['tcp'])[:,3]
        tip = bite.distance(actual,decision['tip'])
        front = bite.distance(origin,decision['front_m'])
        passed = same and unchanged and timely and tip<.05 and front<=.40 and physical['passed']
        result.update(passed=passed,tip_mm=tip,front_mm=front,decision=decision,static=physical['actual'],
                      room_mm=physical['room_mm'],surface=obs['entrance'])
        print(n,passed,front,tip,decision['change_mm'],decision['checks']['image']['gap_mm'])
    total = sum(g['passed'] for g in grades.values())
    summary = dict(slots=len(grades),passed=total==4,verified=total,unchanged=sum(g['unchanged'] for g in grades.values()),
                   negative=sum(g['negative'] for g in grades.values()),qualification=False,
                   new_families=0,cut_authority=False)
    check(plan()==protocol and sha(OUT/'lock.json')==pin,'changed during scoring')
    emit(OUT/'scores.json',grades)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--score')
    args = parser.parse_args()
    protocol = plan()
    if args.score:
        score(protocol,args.score)
    else:
        predict(protocol)
