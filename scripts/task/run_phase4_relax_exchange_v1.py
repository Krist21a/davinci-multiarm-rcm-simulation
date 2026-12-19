"""Paired development trials with the parked bilateral fixture exchanged across mounts."""
from dataclasses import replace
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_split_recovery_v1 as parent_run
from run_phase4_repeat_paired_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,review6,WORKER,confirmation,
    bridge,independent,route,evaluation,optics)
import phase4_split_recovery as field

import phase4_relax_exchange_audit as comparison

ID = 'phase4_relax_exchange_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '990f760f457194e1efa7dbb66a1c7f0c5af8a1a5d1091f6ebf6fb17f487c76c1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
BASE = bridge.conditions


def conditions(batch):
    old = BASE(batch)
    if batch['stage']!=ID:
        return old
    cfg = batch['binding']['exchange']
    check(cfg==read(SPEC) and sha(SPEC)==PIN and list(old)==list(SLOTS)
          and cfg['scenarios']==['relax_large','nominal']*2,'incorrect contrast')
    jobs = {}
    for (name,v),kind in zip(old.items(),cfg['scenarios'],strict=True):
        check(v.probe==name and v.guide_band_m==batch['probes'][name]['band']
              and v.scenario!=kind,'not an exchange')
        jobs[name] = replace(v,scenario=kind,slot='exchange_'+v.slot)
        check(bridge.fixture.recipe(jobs[name])==(bridge.fixture.RAMP if kind=='relax_large' else ()),
              'unregistered stimulus')
    return jobs


def registration():
    batch = parent_run.registration()
    cfg = read(SPEC)
    p = HOME/parent_run.ID
    j = HOME/comparison.jaw.ID
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==parent_run.ID and cfg['n']==4
          and not cfg['qualification'] and not cfg['independent_trials'] and cfg['origin']==353
          and batch==read(p/'registration.json') and cfg['physical']==sha(p/'lock.json')==
          sha(parent_run.OUT/'lock.json') and read(p/'lock.json')['registration.json']==sha(p/'registration.json')
          and read(j/'start.json')==comparison.jaw.plan(),'changed comparison')
    paths = [SPEC,Path(__file__),Path(parent_run.__file__),Path(comparison.__file__),
             p/'registration.json',p/'lock.json',j/'start.json']
    paths.extend(ROOT/k for k in read(j/'start.json')['inputs'])
    for k,q in [('recovery',p/'recovery'),('views',p/'views'),('jaw',j)]:
        s = read(q/'summary.json')
        check(sha(q/'summary.json')==cfg[k] and sha(q/'scores.json')==s['scores']
              and sha(q/'lock.json')==s['lock'] and (k=='jaw' or s['physical']==cfg['physical']),
              'different parent evidence')
        paths.extend(q/(x+'.json') for x in ('summary','scores','lock'))
    sources = batch['acquisition_sources']
    for f in paths:
        key,h = f.relative_to(ROOT).as_posix(),sha(f)
        check(sources.setdefault(key,h)==h,'different dependency')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,exchange=cfg))
    check(list(conditions(batch))==list(SLOTS) and all(sha(ROOT/k)==v for k,v in sources.items()),
          'changed inputs or schedule')
    return batch


def worker(port,jobs):
    with (patch.multiple(bridge,Trial=field.Trial,conditions=conditions,optics=optics),
          route.development()):
        return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    exp = sys.modules[__name__]
    if args.observe or args.compare:
        if args.observe:
            comparison.predict(exp,args.observe)
        else:
            comparison.compare(exp,args.compare)
        return
    if args.predict or args.score:
        check(registration()==read(OUT/'registration.json'),'different acquisition')
        with (optics(),route.development(),patch.object(evaluation.prior.v9,'inputs',evaluation.prior.historical),
              patch.object(bridge,'conditions',conditions)):
            check(registration()==read(OUT/'registration.json') and bridge.transverse.optical is route.optical,
                  'different reconstruction or optical channel')
            if args.predict:
                independent.predict(exp,args.predict)
            else:
                comparison.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    root = preload.OUT
    check(sha(root/'lock.json')==sha(HOME/preload.ID/'lock.json')
          and read(root/'lock.json')==preload.exp.seal()
          and sha(root/'summary.json')==read(parent_run.paired.SPEC)['preload'],'different live preload histories')
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=field.install):
            RESIDENT.installation(args,batch)
    else:
        dest = DATA/(ID+'_install')
        proof = read(dest/'check.json')
        check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
              and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
              'unverified installation')
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed registration')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    parser.description = __doc__
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    mode.add_argument('--observe')
    mode.add_argument('--compare')
    run(parser.parse_args())
