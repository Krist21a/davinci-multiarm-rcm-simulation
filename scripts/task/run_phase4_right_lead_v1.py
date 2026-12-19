"""Paired right-leading substeps under the frozen dual-confirmation controller."""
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

import run_phase4_relax_exchange_v1 as previous
import run_phase4_dual_confirmation_v2 as control
import phase4_right_lead as lead
import phase4_dual_confirmation_v2 as dual

ID = 'phase4_right_lead_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'ddfc9782f37dc3199417f7644230d0910df2402c437187c47001456d3b29078e'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def conditions(batch):
    if batch['stage']!=ID:
        return control.conditions(batch)
    check(batch['binding']['dual_confirmation']==read(SPEC) and sha(SPEC)==PIN,'changed right-lead plan')
    return control.conditions(dict(batch,stage=control.ID,binding=dict(
        batch['binding'],id=control.ID,dual_confirmation=read(control.SPEC))))


def registration():
    cfg = read(SPEC)
    baseline = read(control.SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==control.ID and cfg['controls']==[control.ID]*4
          and all(cfg[k]==baseline[k] for k in ('n','radii','calibration','scenarios','origin','uncertainty'))
          and cfg['maximum_increment_m']==lead.INCREMENT and cfg['lead']==[.75,.5,.25]
          and not cfg['qualification'] and not cfg['independent_trials'],'changed intervention')
    folder = HOME/control.ID
    check(sha(folder/'lock.json')==cfg['physical']==sha(control.OUT/'lock.json')
          and read(folder/'lock.json')==control.seal(),'unverified paired controls')
    for name,pin in cfg['parents'].items():
        check(sha(HOME/name/'summary.json')==pin==sha(DATA/name/'summary.json'),'changed prior comparison')
    for name,pin in zip(('recovery','dual'),cfg['scores'],strict=True):
        check(sha(folder/name/'summary.json')==pin==sha(control.OUT/name/'summary.json')
              and sha(folder/name/'scores.json')==read(folder/name/'summary.json')['scores']
              ==sha(control.OUT/name/'scores.json'),'changed control scores')
    batch = control.registration()
    check(batch==read(folder/'registration.json')==read(control.OUT/'registration.json'),'changed controls')
    sources = batch['acquisition_sources']
    for path in (SPEC,Path(__file__),Path(control.__file__),Path(lead.__file__),
                 Path(lead.drive.__file__),Path(lead.smooth.__file__)):
        key,digest = path.relative_to(ROOT).as_posix(),sha(path)
        check(sources.setdefault(key,digest)==digest,'source conflict')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,dual_confirmation=cfg))
    check(list(conditions(batch))==list(SLOTS),'wrong paired trials')
    return batch


def worker(port,jobs):
    with (patch.multiple(bridge,Trial=dual.Trial,Ramp=lead.Ramp,conditions=conditions,optics=optics),
          route.development()):
        return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.host in ('127.0.0.1','localhost') and args.port==24780 and args.workers==1
          and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    exp = sys.modules[__name__]
    if args.observe or args.compare or args.predict or args.score:
        import phase4_right_lead_audit as comparison
        check(registration()==read(OUT/'registration.json'),'different acquisition')
        with (optics(),route.development(),patch.object(evaluation.prior.v9,'inputs',evaluation.prior.historical),
              patch.object(bridge,'conditions',conditions)):
            check(registration()==read(OUT/'registration.json') and bridge.transverse.optical is route.optical,
                  'different reconstruction or optical channel')
            if args.predict:
                independent.predict(exp,args.predict)
            elif args.observe:
                comparison.predict(exp,args.observe)
            elif args.score:
                comparison.score(exp,args.score)
            else:
                comparison.compare(exp,args.compare)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    root = preload.OUT
    check(sha(root/'lock.json')==sha(HOME/preload.ID/'lock.json')
          and read(root/'lock.json')==preload.exp.seal()
          and sha(root/'summary.json')==read(parent_run.paired.SPEC)['preload'],'different live preload histories')
    if args.check:
        check(not (DATA/(ID+'_install')).exists(),'existing installation')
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
