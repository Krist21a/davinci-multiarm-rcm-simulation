"""Four fresh markerless simulations with monitored relaxation, support recovery and guarded re-entry."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_relax_probe_v10 as base
from run_phase4_relax_probe_v10 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,review6,WORKER,confirmation)

import run_phase4_relax_probe_v11 as last
import phase4_recovery_reentry as restart
import phase4_paired_surface as surface
import phase4_support_resume as bridge
import phase4_support_resume_audit as independent

ID = 'phase4_support_resume_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'bbd70d8445017a2f6a8ce4f4aaf88d0f1dc4f2036ade4a61c9d373626ea9d6d3'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def inputs():
    cfg = read(SPEC)
    batch = base.inputs()
    old = batch['binding']['relax_protocol']
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==base.ID and
          cfg['seed_base']==read(last.SPEC)['seed_base']+4 and batch==read(HOME/base.ID/'registration.json')
          and all(cfg[k]==old[k] for k in ('n','slots','fixture','execution','routing','preload','baseline'))
          and live.script()==visual.live.script(),'changed integrated trial')
    paths = [SPEC,Path(__file__)]
    paths.extend(Path(m.__file__) for m in (base,last,bridge,independent,independent.timing,
        independent.resume,independent.placement,independent.independent,bridge.transverse,bridge.lens,
        visual.live,visual.placement,visual.heading,visual.wall,visual.adaptive))
    for m,key in ((base,'previous'),(last,'v11')):
        p = HOME/m.ID
        q = p/'recovery'
        s = read(q/'summary.json')
        check(sha(q/'summary.json')==cfg[key] and s['physical']==sha(p/'lock.json')
              and s['scores']==sha(q/'scores.json') and s['lock']==sha(q/'lock.json')
              and sha(p/'registration.json')==read(p/'lock.json')['registration.json']
              and s['safe']==s['exact_five']==4 and s['confirmed_controls']==2 and not s['incorrect_requests']
              and s['confirmed_active']==int(m is base) and not s['qualification'],'different baseline')
        paths.extend([p/'registration.json',p/'lock.json',q/'scores.json',q/'summary.json',q/'lock.json'])
    for m,key in ((restart,'reentry'),(surface,'surface')):
        p = HOME/m.ID
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==cfg[key] and read(p/'start.json')==m.plan()
              and read(p/'lock.json')['start']==sha(p/'start.json')
              and s==dict(m.summarize(read(p/'scores.json')),scores=sha(p/'scores.json'),lock=sha(p/'lock.json'))
              and not s['authority'] and not s['qualification'],'unverified optical evidence')
        if m is restart:
            check(s['supported_after_recovery']==7 and not s['pairs']['return']['unsupported'],
                  'changed plan feasibility')
        else:
            check(not s['eligible'],'unexpected measurement change')
        paths.extend(p/(k+'.json') for k in ('start','lock','summary','scores'))
        paths.extend(ROOT/k for k in m.plan()['sources'])
    sources = batch['acquisition_sources']
    for f in paths:
        k,v = f.relative_to(ROOT).as_posix(),sha(f)
        check(sources.get(k,v)==v,'changed shared dependency')
        sources[k] = v
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],relax_protocol=cfg))
    check(list(bridge.conditions(batch))==list(SLOTS),'different conditions')
    return batch


def registration():
    batch = inputs()
    check(parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and all(
          sha(ROOT/k)==v for k,v in batch['acquisition_sources'].items()),'changed sources or seeds')
    return batch


def worker(port,jobs):
    return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        exp = sys.modules[__name__]
        check(registration()==read(OUT/'registration.json'),'different acquisition')
        with bridge.optics():
            if args.predict:
                independent.predict(exp,args.predict)
            else:
                independent.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    root = preload.OUT
    check(sha(root/'lock.json')==sha(HOME/preload.ID/'lock.json')
          and read(root/'lock.json')==preload.exp.seal()
          and sha(root/'summary.json')==read(SPEC)['preload'],'different live preload histories')
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=bridge.lens.install):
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
    run(parser.parse_args())
