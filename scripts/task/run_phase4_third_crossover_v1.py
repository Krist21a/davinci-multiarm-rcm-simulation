"""Third-park paired crossover with simultaneous HD and wide images."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_visual_resume_v16 as previous
from run_phase4_visual_resume_v16 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    control,adaptive,heading,live,wall,stage,MODE)
import phase4_third_fixture as fixture
import run_phase4_third_fixture_v3 as reference
import phase4_third_crossover as crossover
from run_phase4_third_fixture_v3 import hd,adjacent

ID = 'phase4_third_crossover_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '4e2dddccc1d495f2dd812ad931bd1d383dee599538bbd3428868a536645cde40'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'fixture'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==reference.ID and cfg['n']==len(SLOTS)==4
          and cfg['orders']==list(crossover.ORDERS)==list(reversed(fixture.ORDERS))
          and cfg['start']==fixture.START and cfg['end']==fixture.END and cfg['step_m']==fixture.STEP
          and cfg['updates']*cfg['interval']==fixture.END-fixture.START
          and not (cfg['authority'] or cfg['qualification'] or cfg['independent_trials']),'wrong crossover')
    batch = reference.registration()
    p = HOME/reference.ID
    s = read(p/'fixture/summary.json')
    check(batch==read(p/'registration.json')==read(reference.OUT/'registration.json') and
          sha(p/'fixture/summary.json')==sha(reference.REPORT/'summary.json')==cfg['summary'] and
          sha(p/'fixture/scores.json')==s['scores'] and s['fixture_passed'] and s['paired']==4 and
          sha(p/'lock.json')==sha(reference.OUT/'lock.json')==s['physical']==cfg['physical'],
          'changed paired controls')
    sources = batch['acquisition_sources']
    paths = [Path(__file__),SPEC,p/'registration.json',p/'lock.json',p/'fixture/summary.json',p/'fixture/scores.json']
    for module in (reference,crossover,crossover.field,crossover.field.base,crossover.camera,crossover.camera.packet):
        paths.append(Path(module.__file__))
    for path in paths:
        key,digest = path.relative_to(ROOT).as_posix(),sha(path)
        check(sources.setdefault(key,digest)==digest,'changed source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,third_crossover=cfg))
    return batch


def worker(port,jobs):
    check(OUT==DATA/ID and OUT!=reference.OUT and OUT!=previous.OUT and LUA.parent==OUT and not LUA.exists(),'not a fresh shutter')
    with (patch.object(fixture,'ORDERS',crossover.ORDERS),patch.object(fixture.lens,'Trial',crossover.Trial),
          patch.object(fixture.base,'World',fixture.World),control.development(),
          previous.terminal.development(),previous.placement.development(),
          heading.development(),wall.development(),stage.development(),adaptive.development()):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong paths')
    if args.predict or args.score:
        import phase4_third_crossover_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=crossover.install):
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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    run(parser.parse_args())
