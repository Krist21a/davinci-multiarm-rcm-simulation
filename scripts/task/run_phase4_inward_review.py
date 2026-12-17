"""Prospective simulation of geometry-only rasterization on the first wide reference ray."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_paired_optics as previous
import phase4_entry_raster as candidate
from run_phase4_paired_optics import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,MODE,CLOCKS,grade,camera,entry,receipt,post_receipt,clocks,ranges,script,statistics,
    World,Reader,RESIDENT,timing)

ID = 'phase4_inward_review_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'a040ad4a5c9e5b67f8ce4eefd5df5dcf1837042078e73218a062cd232f02b4cb'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/previous.ID
REPLAY = HOME/candidate.ID
WIDE = previous.WIDE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241024 and cfg['n']==len(SLOTS)==4
          and cfg['inherit']==previous.ID and cfg['inward_parent_protocol']==sha(previous.SPEC),
          'different inward proposal')
    explicit = ranges.check_registration(SPEC)
    # Rebuild the original installation at --check. On every subsequent invocation verify the
    # exact parent raw lock, optical lock, complete source inventory and the installed registration.
    parent = read(BASE/'audit/summary.json')
    prior = read(BASE/'audit/scores.json')[SLOTS[3]]
    batch = read(BASE/'registration.json')
    check(cfg['inward_parent_score']==sha(BASE/'audit/summary.json')
          and parent['physical']==sha(BASE/'lock.json') and read(BASE/'lock.json')==previous.seal()
          and parent['scores']==sha(BASE/'audit/scores.json') and parent['lock']==sha(BASE/'audit/lock.json')
          and read(BASE/'audit/lock.json')==dict(start=sha(BASE/'audit/start.json'),
                                                predictions=sha(previous.REPORT/'predictions.json'))
          and parent['verified_bites']==parent['second_verified']==3 and not parent['passed']
          and parent['pipeline']['timely']==0 and prior['binding']['reason']=='no_aperture'
          and not prior['opening'] and not prior['bite'] and batch['explicit_ranges']==explicit
          and read(BASE/'audit/start.json')['sources']==batch['acquisition_sources'],'changed parent record')
    proof = read(REPLAY/'summary.json')
    start = read(REPLAY/'start.json')
    check(sha(REPLAY/'summary.json')==cfg['entry_raster'] and start==candidate.registration()
          and proof['passed'] and not (proof['authority'] or proof['qualification'] or proof['new_families'])
          and proof['accepted']==96 and proof['joint']==44 and proof['false_intact']==[0,0]
          and proof['different']==[previous.ID+'/'+SLOTS[3]]
          and read(REPLAY/'lock.json')==dict(start=sha(REPLAY/'start.json'),
                                             predictions=sha(candidate.OUT/'predictions.json'))
          and proof==dict(candidate.summary(read(REPLAY/'scores.json')),lock=sha(REPLAY/'lock.json'),
                          scores=sha(REPLAY/'scores.json')),'changed development evidence')
    files = [SPEC,Path(__file__),previous.SPEC,Path(previous.__file__),candidate.WORKER,Path(candidate.__file__)]
    for folder,names in ((BASE,('registration','outcomes','lock','audit/start','audit/lock','audit/scores','audit/summary')),
                         (REPLAY,('start','lock','scores','summary'))):
        for name in names:
            p = folder/(name+'.json')
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'different archived evidence')
            files.append(p)
    sources = batch['acquisition_sources']
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed parent source')
    sources.update(start['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed candidate source')
    batch.update(stage=ID,binding=dict(batch['binding'],**cfg),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def channel():
    with patch.object(WIDE.ALIGNED.candidate,'WORKER',candidate.WORKER):
        return WIDE.ALIGNED.candidate.channel()


def worker(port,jobs):
    with patch.multiple(previous,OUT=OUT,LUA=LUA,channel=channel):
        return previous.worker(port,jobs)


def seal():
    with patch.multiple(previous,OUT=OUT,LUA=LUA):
        return previous.seal()


def predict(exp,pin):
    with patch.object(previous,'channel',channel):
        previous.predict(exp,pin)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        predict(exp,args.predict)
    elif args.score:
        with patch.multiple(grade,timing=timing,statistics=statistics):
            grade.score(exp,args.score)
            print('seal',sha(REPORT/'summary.json'),flush=True)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            check(previous.registration()==read(BASE/'registration.json'),'different parent installation')
            with patch.object(RESIDENT,'ID',ID):
                RESIDENT.installation(args,batch)
        else:
            dest = DATA/(ID+'_install')
            proof = read(dest/'check.json')
            check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
                  and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
                  'installation mismatch')
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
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
