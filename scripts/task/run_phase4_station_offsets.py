"""Prespecified local ECM offsets around the two measured development stations."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_hold_stations as sweep
from run_phase4_hold_stations import ROOT,HOME,DATA,read,sha,emit,check,pilot,registry,SLOTS,worker
import phase4_hold_stations as audit

ID = 'phase4_station_offsets_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'observer'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '4f7e4b87d088dffb4c4f1d1f0fe7a2649f7aeb1057ea0eef136110b2ccaf2c23'
OLD = HOME/sweep.ID


def registration():
    cfg = read(SPEC)
    baseline = sweep.registration()
    prev = baseline['sweep']
    report = read(OLD/'observer/summary.json')
    start = read(OLD/'observer/start.json')
    paths = [OLD/k for k in ('registration.json','lock.json')]
    paths += [OLD/'observer'/(k+'.json') for k in ('start','lock','summary','physical','scores')]
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==4 and cfg['seed_base']==4149820
          and all(cfg[k]==v for k,v in prev.items() if k not in ('id','seed_base','poses'))
          and read(OLD/'registration.json')==baseline and start['plan']==prev
          and sha(OLD/'registration.json')==start['registration'] and sha(OLD/'lock.json')==start['lock']
          and cfg['comparison']==sha(OLD/'observer/summary.json') and not report['passed'] and report['physical']
          and report['lock']==sha(OLD/'observer/lock.json')
          and read(OLD/'observer/lock.json')['start']==sha(OLD/'observer/start.json')
          and report['scores']==sha(OLD/'observer/scores.json')
          and report['mechanics']==sha(OLD/'observer/physical.json')
          and all(sha(sweep.OUT/p.relative_to(OLD))==sha(p) for p in paths),'unverified first sweep')
    groups = report['stations']
    check([i for i,g in enumerate(groups) if g['near']]==[14] and groups[14]['near']==13
          and [i for i,g in enumerate(groups) if g['paired']==3]==[5] and report['best_pair']==3
          and cfg['poses'][0]==prev['poses'][0] and cfg['poses'][1]==prev['poses'][14]
          and cfg['poses'][9]==prev['poses'][5] and len(set(map(tuple,cfg['poses'])))==len(cfg['poses'])==16,
          'changed comparison centers')
    seeds,spans,_,_ = registry.inventory()
    span = (cfg['seed_base'],cfg['seed_base']+len(SLOTS))
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    check(all(sha(ROOT/k)==v for k,v in start['sources'].items()),'changed reader or scorer')
    baseline.update(stage=ID,sweep=cfg)
    baseline['acquisition_sources'].update(start['sources'])
    paths.extend([SPEC,Path(__file__)])
    baseline['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return baseline


def seal():
    with patch.object(sweep,'OUT',OUT):
        return sweep.seal()


def observe(pin,score):
    # Only file roots and the registration change. Retain both exact old scoring functions.
    with (patch.multiple(audit.sensor,OUT=OUT,REPORT=REPORT,rig=sys.modules[__name__]),
          patch.multiple(audit,OUT=OUT,REPORT=REPORT,rig=sys.modules[__name__]),
          patch.object(audit.physical,'OUT',OUT)):
        if score:
            audit.score(pin)
        else:
            audit.sensor.predict(pin)


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.predict or args.score:
        check(args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE and args.workers==1,'wrong batch')
        observe(args.predict or args.score,args.score is not None)
        raise SystemExit(0)
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE
          and not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>14<<30,'use fresh F directories')
    batch = registration()
    if args.check:
        print('verified',ID,len(batch['sweep']['poses']),flush=True)
    else:
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed setup')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
