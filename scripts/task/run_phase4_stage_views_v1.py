"""Matched closed third approach. No third cut, restoration or release."""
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
import phase4_stage_contact_screen as study
import phase4_stage_views as probe
import phase4_third_crossover as crossover
from run_phase4_third_fixture_v3 import hd,adjacent

ID = 'phase4_stage_views_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'a045ff725bef3f910af8a46977383459a01fee10147a8c25ff1722cf4ac3ae6b'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'fixture'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and cfg['n']==len(SLOTS)==4
          and cfg['orders']==list(probe.ORDERS) and cfg['outward_signs']==[list(x) for x in probe.SIGNS]
          and cfg['start']==probe.START and cfg['end']==probe.END and cfg['step_m']==probe.STEP
          and cfg['updates']*cfg['interval']==probe.END-probe.START and cfg['exposures']==list(probe.TICKS)
          and not (cfg['authority'] or cfg['qualification'] or cfg['independent_trials']),'wrong calibration')
    batch = previous.registration()
    p = HOME/previous.ID
    s = read(p/'resume/summary.json')
    check(batch==read(p/'registration.json')==read(previous.OUT/'registration.json')
          and sha(p/'resume/summary.json')==cfg['previous'] and sha(p/'resume/scores.json')==s['scores']
          and sha(p/'lock.json')==sha(previous.OUT/'lock.json')==s['physical'] and s['verified']==4
          and live.conditions(batch)==dict(zip(SLOTS,live.SCENARIOS,strict=True)),'changed paired controls')
    paths = [Path(__file__),SPEC,p/'registration.json',p/'lock.json',p/'resume/summary.json',p/'resume/scores.json']
    for label,name in [('screen',study.ID),('stationary',study.STUDY),
                       ('local','phase4_stationary_support_v1'),('dual',study.LIVE+'/dual')]:
        folder = HOME/name
        check(sha(folder/'summary.json')==cfg[label] and
              sha(folder/'scores.json')==read(folder/'summary.json')['scores'],'changed prior')
        paths.extend(folder/x for x in ('summary.json','scores.json','start.json'))
    check(read(HOME/study.ID/'start.json')==study.plan() and
          read(HOME/study.ID/'summary.json')['profiles']['translate_right']['complete']==6
          and read(HOME/study.LIVE/'dual/start.json')['config']['radii']==cfg['radii'],
          'changed screen or optical intervals')
    for module in (previous,probe,study,fixture,fixture.drive,crossover,crossover.field,crossover.field.base,
                   crossover.camera,crossover.camera.packet,hd,adjacent):
        paths.append(Path(module.__file__))
    sources = batch['acquisition_sources']
    for path in paths:
        key,digest = path.relative_to(ROOT).as_posix(),sha(path)
        check(sources.setdefault(key,digest)==digest,'changed source')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed dependency')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,stage_views=cfg))
    return batch


def worker(port,jobs):
    check(OUT==DATA/ID and OUT!=previous.OUT and LUA.parent==OUT and not LUA.exists(),'not a fresh shutter')
    with (patch.object(fixture.lens,'Trial',probe.Trial),
          patch.object(fixture.base,'World',probe.World),control.development(),
          previous.terminal.development(),previous.placement.development(),
          heading.development(),wall.development(),stage.development(),adaptive.development()):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong paths')
    if args.predict or args.score:
        import phase4_stage_views_audit as audit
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
