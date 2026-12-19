"""Bounded vision-directed return after a verified third cut, without reopening the cutter."""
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

import run_phase4_third_crossover_v1 as original_cross
import phase4_return_feedback as feedback

ID = 'phase4_return_feedback_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'f14c3abb9e0226e7b9bb29d33e69820dabb7d881725a1d3a5851de595b0eb25d'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'fixture'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==original_cross.ID
          and cfg['orders']==list(fixture.ORDERS) and cfg['n']==len(SLOTS)==4
          and (cfg['start'],cfg['middle'],cfg['end'])==(fixture.START,fixture.START+6,fixture.END)
          and cfg['step_m']==fixture.STEP and cfg['updates']==6 and cfg['interval']==2
          and not (cfg['qualification'] or cfg['independent_trials'] or cfg['cut_authority'] or cfg['release']),
          'changed return protocol')
    batch = original_cross.registration()
    p = HOME/original_cross.ID
    check(batch==read(p/'registration.json')==read(original_cross.OUT/'registration.json') and
          sha(p/'fixture/summary.json')==cfg['summary']==sha(original_cross.REPORT/'summary.json') and
          sha(p/'lock.json')==cfg['physical']==sha(original_cross.OUT/'lock.json'),'changed crossover')
    paths = [Path(__file__),SPEC,p/'registration.json',p/'lock.json',p/'fixture/summary.json']
    for k,study in (('transfer','phase4_return_transfer_v1'),('response','phase4_return_response_v1')):
        s = HOME/study
        check(sha(s/'summary.json')==cfg[k]==sha(DATA/study/'summary.json')
              and read(s/'summary.json')['scores']==sha(s/'scores.json'),'unbound response')
        paths.extend([s/'start.json',s/'summary.json',s/'scores.json'])
    limits = read(HOME/'phase4_return_transfer_v1/start.json')['upper']
    eye = feedback.eye
    check(eye.UPPER==(limits['proximal'],limits['change']),'changed optical envelopes')
    for module in (original_cross,feedback,eye,eye.aperture,eye.aperture.direct,eye.peaks,eye.peaks.shaft,
                   eye.peaks.change,sys.modules[eye.project.__module__],sys.modules[eye.fingerprint.__module__]):
        paths.append(Path(module.__file__))
    sources = batch['acquisition_sources']
    for path in paths:
        key,digest = path.relative_to(ROOT).as_posix(),sha(path)
        check(sources.setdefault(key,digest)==digest,'changed source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,return_feedback=cfg))
    return batch


def worker(port,jobs):
    check(OUT==DATA/ID and OUT!=reference.OUT and OUT!=previous.OUT and LUA.parent==OUT and not LUA.exists(),'not a fresh shutter')
    with (patch.object(fixture.lens,'Trial',feedback.Trial),
          patch.object(fixture.base,'World',fixture.World),control.development(),
          previous.terminal.development(),previous.placement.development(),
          heading.development(),wall.development(),stage.development(),adaptive.development()):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong paths')
    if args.predict or args.score:
        import phase4_return_feedback_audit as audit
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
