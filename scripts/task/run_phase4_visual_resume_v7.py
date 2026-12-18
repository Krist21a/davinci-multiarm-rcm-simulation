"""Recover the calibrated view after the second stroke, then reobserve and finish the cut."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_visual_resume_v6 as previous
import phase4_return_wall as wall
import phase4_second_live as stage
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_resume_surface as live

ID = 'phase4_visual_resume_v7'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '1e0f487640c1af63669dcf7aec4575ccff0c9639ced312c9c9d231de6608132c'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241152 and len(SLOTS)==cfg['n']==4
          and cfg['inherit']==previous.ID,'changed protocol')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          sha(HOME/previous.ID/'resume/summary.json')==cfg['previous']
          and sha256(live.script()).hexdigest()==batch['shutter'],'different preceding trial')
    sources = batch['acquisition_sources']
    summary = HOME/previous.ID/'resume/summary.json'
    info = read(summary)
    check(info['physical']==sha(HOME/previous.ID/'lock.json')
          and info['lock']==sha(HOME/previous.ID/'resume/lock.json')
          and info['scores']==sha(HOME/previous.ID/'resume/scores.json')
          and info['slots']==4 and info['resumed']==3 and not info['qualification']
          and cfg['contour']==batch['binding']['resume_protocol']['contour']
          and cfg['scenarios']==list(live.SCENARIOS),'unbound camera exercise')
    prior = batch['binding']['resume_protocol']
    check(all(cfg[k]==prior[k] for k in ('surface','method','span','control','fixture','assessment',
              'wall','lens','terminal','scenarios','retired_v5')),'changed control')
    group = HOME/'phase4_second_surface_v1'
    study = read(group/'summary.json')
    start = read(group/'start.json')
    fit = read(group/'fit.json')
    check(sha(group/'summary.json')==cfg['second'] and study['passed'] and not study['authority']
          and study['chosen']==cfg['registration']==stage.METHOD+'_dual'
          and study['stats'][study['chosen']]['both']==33 and study['stats'][study['chosen']]['ready']==34
          and study['scores']==sha(group/'scores.json') and sha(group/'lock.json')==study['lock']
          and read(group/'lock.json')['start']==sha(group/'start.json')
          and sha(group/'fit.json')==cfg['second_fit'] and fit['staged']==stage.FIT
          and fit['near']['metal']==stage.METAL,'changed placement or calibration')
    check(all(sha(ROOT/k)==v for k,v in start['sources'].items()),'unverified optics')
    sources.update(start['sources'])
    for p in (SPEC,Path(__file__),Path(stage.__file__),Path(stage.sensor.__file__),summary,
              group/'summary.json',group/'start.json',group/'lock.json',group/'scores.json',group/'fit.json'):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],resume_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed field cases')
    return batch


def worker(port,jobs):
    with wall.development(),stage.development():
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_resume_audit as audit
        exp = sys.modules[__name__]
        with live.development(),wall.development(),stage.development():
            if args.predict:
                audit.predict(exp,args.predict)
            else:
                with patch.object(live.span.baseline,'near',live.near):
                    audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=live.install):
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
