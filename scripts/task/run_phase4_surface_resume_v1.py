"""Test native surface confirmation on both stationary placements before opening."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_open_registered_v1 as control
from run_phase4_open_registered_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,review6,WORKER,confirmation,
    bridge,independent,route,evaluation,optics as original_optics,field,parent_run,previous,dual,replay,study)
import phase4_right_reserve as reserve

import run_phase4_right_reserve_v3 as prior
import phase4_signed_reserve as candidate
from contextlib import contextmanager
import run_phase4_signed_reserve_v1 as reference
import phase4_surface_resume as surface

ID = 'phase4_surface_resume_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '7457c5a2c3aa2236d7f35336366a19d03a77e13201feec98d19b5f624fe891ea'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def conditions(batch):
    if batch['stage']!=ID:
        return control.conditions(batch)
    check(batch['binding']['dual_confirmation']==read(SPEC) and sha(SPEC)==PIN,'changed paired plan')
    return control.conditions(dict(batch,stage=control.ID,binding=dict(
        batch['binding'],id=control.ID,dual_confirmation=read(control.SPEC))))


def registration():
    cfg = read(SPEC)
    batch = reference.registration()
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['paired_transfer']==reference.ID and
          all(cfg[k]==v for k,v in read(reference.SPEC).items() if k!='id')
          and batch==read(reference.OUT/'registration.json')==read(HOME/reference.ID/'registration.json')
          and read(reference.OUT/'lock.json')==reference.seal()
          and sha(reference.OUT/'lock.json')==sha(HOME/reference.ID/'lock.json'),'changed control')
    inputs = []
    for name,pin in ((reference.ID+'/dual',cfg['transfer_pin']),(cfg['stage_screen'],cfg['screen_pin'])):
        p = HOME/name/'summary.json'
        check(sha(p)==pin==sha(DATA/name/'summary.json') and read(p)['scores']==sha(HOME/name/'scores.json')
              ==sha(DATA/name/'scores.json'),'different controls or eligibility')
        inputs.append(p)
    check(not read(inputs[0])['third'] and read(inputs[0])['restarted']==2 and read(inputs[1])['passed']
          and not read(inputs[1])['authority'] and not read(inputs[1])['false'],'incomplete contrast')
    sources = batch['acquisition_sources']
    for path in (SPEC,Path(__file__),Path(reference.__file__),Path(surface.__file__),
                 Path(surface.witness.__file__),Path(surface.surface.__file__),
                 Path(surface.surface.tracking.__file__),Path(surface.surface.tracking.local.__file__),
                 *inputs):
        key,digest = path.relative_to(ROOT).as_posix(),sha(path)
        check(sources.setdefault(key,digest)==digest,'conflicting program')
    for name,value in read(HOME/cfg['stage_screen']/'start.json')['inputs'].items():
        check(sha(ROOT/name)==value,'different screen implementation')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,dual_confirmation=cfg))
    check(list(conditions(batch))==list(SLOTS),'incorrect scenarios')
    return batch


@contextmanager
def optics():
    with original_optics(),surface.optics():
        yield


def worker(port,jobs):
    with (patch.multiple(bridge,Trial=surface.Trial,conditions=conditions,optics=optics),
          patch.object(reserve,'Ramp',prior.Ramp),reserve.development(),route.development(),candidate.development()):
        check(bridge.Ramp is prior.Ramp and read(OUT/'registration.json')['stage']==ID,'wrong worker binding')
        return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.host in ('127.0.0.1','localhost') and args.port==24780 and args.workers==1
          and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    exp = sys.modules[__name__]
    if args.observe or args.compare or args.predict or args.score:
        if not args.predict:
            import phase4_surface_resume_audit as comparison
        check(registration()==read(OUT/'registration.json'),'different acquisition')
        with (optics(),route.development(),candidate.development(),patch.object(evaluation.prior.v9,'inputs',evaluation.prior.historical),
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
