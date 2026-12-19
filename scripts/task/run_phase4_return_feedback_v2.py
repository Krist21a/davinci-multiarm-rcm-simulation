"""Paired test of natural lip corroboration and fixed-field sampling, with the original interlocks."""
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

import run_phase4_return_feedback_v1 as paired
import phase4_return_reader_v2 as reader

ID = 'phase4_return_feedback_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'cde2bfd9e9b89331809a007b2b215fada79ec6e7e600c36290bd8740a45da72e'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'fixture'


ORIGINAL = feedback.optical


def optical(loaded,xyz,frames):
    with patch.object(feedback,'eye',reader):
        return ORIGINAL(loaded,xyz,frames)


def registration():
    cfg = read(SPEC)
    original = read(paired.SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==paired.ID and all(
          cfg[k]==original[k] for k in original if k not in ('id','inherit','physical','summary','design')),
          'different motion schedule')
    batch = paired.registration()
    p = HOME/paired.ID
    q = HOME/'phase4_return_corroboration_v1'
    shadow = read(q/'summary.json')
    check(batch==read(p/'registration.json')==read(paired.OUT/'registration.json') and
          sha(p/'fixture/summary.json')==cfg['summary']==sha(paired.REPORT/'summary.json') and
          sha(p/'lock.json')==cfg['physical']==sha(paired.OUT/'lock.json') and
          read(p/'lock.json')==paired.seal() and sha(q/'summary.json')==cfg['corroboration']
          ==sha(DATA/q.name/'summary.json') and sha(q/'scores.json')==shadow['scores']
          and all(v['dense_new']['exact']==4 and v['dense_new']['wrong']==0 for v in shadow['tests'].values())
          and read(q/'start.json')['parents'][paired.ID]==cfg['summary'],'unverified paired screen')
    paths = [Path(__file__),SPEC,Path(reader.__file__),Path(paired.__file__),Path(reader.support.__file__),
             p/'registration.json',p/'lock.json',p/'fixture/summary.json',q/'summary.json',q/'start.json',q/'scores.json']
    sources = batch['acquisition_sources']
    for path in paths:
        key,h = path.relative_to(ROOT).as_posix(),sha(path)
        check(sources.setdefault(key,h)==h,'changed input')
    for key,h in read(q/'start.json')['inputs'].items():
        check(sha(ROOT/key)==h==sources.setdefault(key,h),'changed comparison')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,return_feedback=cfg))
    return batch


def worker(port,jobs):
    check(OUT==DATA/ID and OUT!=reference.OUT and OUT!=previous.OUT and LUA.parent==OUT and not LUA.exists(),'not a fresh shutter')
    with (patch.object(feedback,'optical',optical),patch.object(fixture.lens,'Trial',feedback.Trial),
          patch.object(fixture.base,'World',fixture.World),control.development(),
          previous.terminal.development(),previous.placement.development(),
          heading.development(),wall.development(),stage.development(),adaptive.development()):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong paths')
    if args.predict or args.score:
        import phase4_return_feedback_audit_v2 as audit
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
