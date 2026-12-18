"""Evaluate a preselected full-length third fit on four new markerless trajectories."""
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_visual_resume_v14 as previous
import audit_phase4_visual_resume_v14 as independent
import phase4_third_placement as placement
import phase4_third_joint as study
import phase4_placement_audit as fitted
from run_phase4_visual_resume_v14 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    control,adaptive,heading,live,wall,stage,MODE)

ID = 'phase4_visual_resume_v15'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'a9ba09c94a44b786512327a775fbe2b3f799f352019baa8c2f05761e0b1d2464'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241184 and len(SLOTS)==cfg['n']==4
          and cfg['inherit']==previous.ID,'changed protocol')
    # The historical dry checks expect unwrapped channels even inside a live replay.
    with independent.registration_scope():
        batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          sha256(live.script()).hexdigest()==batch['shutter'],'different preceding trial')
    sources = batch['acquisition_sources']
    summary = HOME/previous.ID/'resume/summary.json'
    old = read(summary)
    check(sha(summary)==cfg['previous'] and old['verified']==3 and old['active_references']==4
          and old['physical']==sha(HOME/previous.ID/'lock.json') and not old['qualification']
          and old['lock']==sha(HOME/previous.ID/'resume/lock.json')
          and old['scores']==sha(HOME/previous.ID/'resume/scores.json'),'unbound V14 scores')
    prior = batch['binding']['resume_protocol']
    check(all(cfg[k]==prior[k] for k in prior if k not in ('id','inherit','seed_base','previous'))
          and cfg['seed_base']==prior['seed_base']+prior['n'],'changed predecessor')
    group = HOME/study.ID
    frozen = read(group/'summary.json')
    check(sha(group/'summary.json')==cfg['third_joint_fit'] and read(group/'start.json')==study.plan()
          and read(group/'lock.json')==study.lock(study.OUT)
          and frozen==dict(study.summarize(read(group/'scores.json')),lock=sha(group/'lock.json'),
                           scores=sha(group/'scores.json')) and frozen['selected']==placement.MODE==cfg['placement_method']
          and frozen['available']==43 and frozen['eligible']==[placement.MODE] and
          not frozen['authority'] and not frozen['qualification'],'unverified placement study')
    sources.update(study.plan()['sources'])
    for key in ('start','lock','scores','summary'):
        p = group/(key+'.json')
        check(sha(p)==sha(study.OUT/p.name),'changed replay')
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    for p in (SPEC,Path(__file__),summary,Path(previous.__file__),Path(independent.__file__),
              Path(placement.__file__),Path(fitted.__file__)):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],resume_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed conditions')
    return batch


def worker(port,jobs):
    with (control.development(),placement.development(),
          heading.development(),wall.development(),stage.development(),adaptive.development()):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_cross_audit as audit
        exp = sys.modules[__name__]
        with (control.development(),placement.development(),
              heading.development(),live.development(),wall.development(),stage.development(),adaptive.development()):
            if args.predict:
                audit.predict(exp,args.predict)
            else:
                with patch.object(live.span.baseline,'near',adaptive.near):
                    fitted.score(exp,args.score)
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
