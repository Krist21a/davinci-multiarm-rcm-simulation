"""Fresh, stationary-only P1 opening with calibrated visibility at both blade orientations."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_first_open as prior
from run_phase4_first_open import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,
                                   entry,sensor,camera,sync,lens,at,receipt,KINDS,gate,grade)
import phase4_open_station_replay as validation
import phase4_open_station as optical

ID = 'phase4_station_open_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '14372c5eedafefe1fffd8a81c364f179b2aa1d4251bcd1cc8c104be8581212a0'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
PRIOR = HOME/prior.ID
TRANSFER = validation.CAL.parent/'transfer'
ORIGINAL = gate.inspect


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    prev = read(PRIOR/'audit/summary.json')
    transfer = read(TRANSFER/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149920 and cfg['n']==4
          and batch==read(PRIOR/'registration.json') and cfg['slots']==SLOTS
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base','previous'))
          and cfg['previous']==sha(PRIOR/'audit/summary.json') and prev['opened']==prev['commits']==4
          and not prev['passed'] and not prev['verified'] and prev['physical']==sha(PRIOR/'lock.json')
          and prev['scores']==sha(PRIOR/'audit/scores.json') and prev['lock']==sha(PRIOR/'audit/lock.json')
          and cfg['rotation']==validation.calibration.PIN and cfg['fit']==validation.PIN
          and cfg['transfer']==sha(TRANSFER/'summary.json') and transfer['passed']
          and transfer['within']==3 and transfer['unchanged']==32 and transfer['calls']==193
          and not transfer['authority'] and cfg['profile']==optical.PIN and optical.calibration().shape==(23,4)
          and transfer['scores']==sha(TRANSFER/'scores.json') and transfer['lock']==sha(TRANSFER/'lock.json')
          and read(TRANSFER/'lock.json')['start']==sha(TRANSFER/'start.json')
          and read(TRANSFER/'lock.json')['predictions']==sha(validation.OUT/'predictions.json'),
          'unverified opening or calibration')
    trial = validation.plan()
    check(trial==read(TRANSFER/'start.json') and validation.TRAIN not in trial['slots'],'changed transfer')
    files = [SPEC,Path(__file__)]
    for folder,raw,keys in [(PRIOR,prior.OUT,('registration','lock','audit/start','audit/lock','audit/scores','audit/summary')),
                             (TRANSFER,validation.OUT,('start','lock','scores','summary'))]:
        for k in keys:
            path = folder/(k+'.json')
            check(sha(path)==sha(raw/(k+'.json')),'stale archive')
            files.append(path)
    sources = batch['acquisition_sources']
    sources.update(trial['sources'])
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed camera route')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping noise')
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


def require_station(result):
    reports = result.get('profiles',{})
    check(set(reports)=={'original','station'} and reports['original']['valid'] is False
          and reports['station']['valid'] is True,'not a unique stationary profile')
    stats = reports['station']
    check(1<=len(stats['updates_mm'])<=6 and all(0.<=x<=.25 for x in stats['updates_mm'])
          and len(stats['rms'])==3 and all(0.<=x<y for x,y in zip(stats['rms'],(.60,.60,.22),strict=True)),
          'unverified stationary fit')


def inspect(row,*args):
    output = ORIGINAL(row,*args)
    require_station(row['call']['result'])
    return output


def worker(port,jobs):
    with (patch.multiple(prior,optical=optical,OUT=OUT,LUA=LUA),patch.object(gate,'inspect',inspect)):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA):
        return prior.seal()


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        with patch.object(grade,'optical',optical):
            grade.predict(exp,args.predict)
    elif args.score:
        with patch.object(gate,'inspect',inspect):
            grade.score(exp,args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
