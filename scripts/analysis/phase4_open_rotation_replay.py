"""Offline transfer of the calibrated instrument profile to the optical bisector orientation."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_first_open as live
from run_phase4_first_open import ROOT,HOME,DATA,SLOTS,check,sha,read,emit,first,grade
import phase4_open_window_replay as old
from phase4_open_window_replay import archive,window,host
import phase4_open_rotation as eye

ID = 'phase4_open_rotation_v1'
OUT = DATA/ID
PRIOR = HOME/live.ID
PARENT = '8a660db678252ad14cbf2007a1b39674b1c755fdfd5b67aeeb583a7b88b5de76'


def plan():
    info = read(PRIOR/'audit/summary.json')
    old_plan = old.plan()
    check(sha(PRIOR/'audit/summary.json')==PARENT and info['opened']==info['replayed']==4
          and info['verified']==0 and not info['passed'] and info['physical']==sha(PRIOR/'lock.json')
          and info['scores']==sha(PRIOR/'audit/scores.json') and info['lock']==sha(PRIOR/'audit/lock.json')
          and old_plan==read(live.OPTICS/'start.json') and sha(old.OUT/'predictions.json')==
          read(live.OPTICS/'lock.json')['predictions'] and
          read(PRIOR/'lock.json')['registration.json']==sha(PRIOR/'registration.json'),
          'uncorroborated history')
    files = [PRIOR/k for k in ('registration.json','lock.json','audit/start.json','audit/lock.json',
                                'audit/scores.json','audit/summary.json')]
    check(all(sha(f)==sha(live.OUT/f.relative_to(PRIOR)) for f in files),'changed evidence')
    pivot = first.reach.constants()[0].blade_local()[0][0]
    check(abs(.5*np.arctan2(pivot[0],-pivot[2])-eye.HALF)<1.e-12,'different hinge angle')
    sources = read(PRIOR/'registration.json')['acquisition_sources']
    files.extend([Path(__file__),Path(eye.__file__)])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'source drift')
    slots = dict(old_plan['slots'])
    slots.update({'held_'+n:['open'] for n in SLOTS})
    return dict(id=ID,angle_rad=eye.HALF,slots=slots,sources=sources,
                protocol='Known-image diagnosis. Four stationary open shots after the original check '
                'failed, plus all 158 previously measured exposures. No refit or live trial. Pixel-only '
                'worker. Compare original and rigidly rotated metric silhouette from the same calibrated '
                'instrument. Rotation is half the tool pivot angle about the measured optical normal. '
                'Do not accept ambiguity. Same support, 0.25 mm update bound, 0.60 px silhouette, '
                '0.22 mm row residual and rim checks. Each shot reset independently. Lock before scoring. '
                'Require 162 jaw matches, zero reported tips on 126 closed images, identical original '
                'measurements on all 32 advanced openings, four unique successful stationary estimates, '
                'coarse <=0.40 mm and refined <0.05 mm vs TCP on all opens. Require all <=200 ms and '
                '486 rejected duplicate, invalid-depth and post-failure controls. No qualification or '
                'motion. Prior failures retained.')


def load(n,key):
    if n.startswith('held_'):
        folder = live.OUT/n[5:]
        pin = read(PRIOR/'lock.json')[n[5:]+'/open.npz']
        with patch.dict(grade.host.packet.VIEWS,work=window.VIEW):
            return grade.frame(folder,key,pin),pin
    arrays,pin = old.load(n,key)
    return (arrays if n.startswith('live_') else window.crop(arrays)),pin


def predict(protocol):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',protocol)
    rows = {}
    with eye.channel(archive.constants()) as reader:
        for n,keys in protocol['slots'].items():
            records = rows[n] = {}
            for key in keys:
                reader.reset()
                arrays,pin = load(n,key)
                call = reader.read(arrays)
                records[key] = dict(sha256=pin,call=call)
                records[key]['negatives'] = old.negatives(reader,arrays) if call['result']['bound'] else 0
    emit(OUT/'predictions.json',rows)
    check(plan()==protocol,'changed while reading')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def truth(n,key,pin):
    if not n.startswith('held_'):
        return old.truth(n,key,pin)
    path = live.OUT/n[5:]/'run.json'
    check(sha(path)==read(PRIOR/'lock.json')[n[5:]+'/run.json'],'altered score binding')
    log = read(path)
    row,side = log['open'],log['open_sidecar']
    check(key=='open' and row['stamp']==side['stamp'] and row['sha256']==pin
          and np.allclose(row['jaws'],.5,rtol=0.,atol=1.e-6) and not log['closures'],'wrong held jaw')
    R,t = live.sensor.validate_camera(log['station_audit'])
    return 'open',R.T@(np.asarray(side['tcp'])[:,3]-t)


def summary(rows):
    held = [r for r in rows if r['held']]
    earlier = [r for r in rows if not r['held'] and r['jaw']=='open']
    closed = [r for r in rows if r['jaw']=='closed']
    check((len(rows),len(held),len(earlier),len(closed))==(162,4,32,126)
          and [r['slot'][5:] for r in held]==SLOTS,'missing exposure')
    n = sum(r['correct'] for r in rows)
    leaks = sum(not r['withheld'] for r in closed)
    matches = sum(r['identical'] and r['accurate'] and r['mode']=='original' for r in earlier)
    measured = [r for r in held if r['mode']=='bisector' and r['observed']]
    within = sum(r['accurate'] for r in measured)
    controls = sum(r['negatives'] for r in rows)
    ms = max(r['ms'] for r in rows)
    return dict(calls=len(rows),jaw_matches=n,closed_leaks=leaks,unchanged=matches,held=len(measured),
                within=within,controls=controls,max_ms=ms,
                max_held_mm=max((r['tip_mm'] for r in measured),default=None),
                passed=n==162 and not leaks and matches==32 and within==4 and controls==486 and ms<=200.,
                offline=True,qualification=False,authority=False,new_families=0)


def score(protocol,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==protocol and read(OUT/'lock.json')==
          dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')),'changed predictions')
    rows = read(OUT/'predictions.json')
    check(list(rows)==list(protocol['slots']),'wrong slots')
    previous = read(old.OUT/'predictions.json')
    grades = []
    for n,records in rows.items():
        check(list(records)==protocol['slots'][n],'wrong sequence')
        for key,item in records.items():
            arrays,digest = load(n,key)
            jaw,tcp = truth(n,key,digest)
            call = item['call']
            obs = call['result']
            check(item['sha256']==digest and obs['digest']==host.optics.fingerprint(arrays)
                  and 0.<call['ms'] and call['late']==(call['ms']>200.)
                  and item['negatives']==(3 if obs['bound'] else 0),'unverified opening')
            held = n.startswith('held_')
            record = dict(slot=n,key=key,held=held,jaw=jaw,correct=obs['bound'] and obs['jaw']==jaw,
                          negatives=item['negatives'],ms=call['ms'],observed=bool(obs.get('observed')),
                          withheld=not obs.get('observed') and all(obs.get(k) is None for k in
                                                               ('tip_m','rough_m','edge_m')))
            if jaw=='open':
                reports = obs.get('profiles',{})
                valid = [k for k,v in reports.items() if v['valid']]
                mode = valid[0] if len(valid)==1 else None
                check(not record['observed'] or mode is not None,'ambiguous estimate')
                coarse = archive.distance(obs['rough_m'],tcp) if obs.get('rough_m') is not None else None
                tip = archive.distance(obs['tip_m'],tcp) if record['observed'] else None
                same = not held and {k:v for k,v in obs.items() if k!='profiles'}==previous[n][key]['call']['result']
                record.update(identical=same,mode=mode,profiles=reports,coarse_mm=coarse,tip_mm=tip,
                              accurate=tip is not None and coarse is not None and tip<.05 and coarse<=.40)
                if held:
                    print(n,mode,coarse,tip,reports,flush=True)
            grades.append(record)
    report = summary(grades)
    check(sha(OUT/'lock.json')==pin and plan()==protocol,'changed during grading')
    emit(OUT/'scores.json',grades)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--score')
    mode.add_argument('--check',action='store_true')
    args = parser.parse_args()
    protocol = plan()
    if args.check:
        print('verified',ID,len(protocol['sources']))
    elif args.score:
        score(protocol,args.score)
    else:
        predict(protocol)
