"""Four fresh P1 first-stroke trials with the archived local optical tile calibration."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_resident_review as prior
from run_phase4_resident_review import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,MODE,CLOCKS,grade,camera,entry,receipt,post_receipt,clocks,ranges,script,statistics,timing,
    World,Reader)
import phase4_reference_canonical as candidate

ID = 'phase4_canonical_review_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '2440a9a439b74c1a85f434020f113b0bc5c646bcca591d7ab430f9dcdfc1ebdb'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
ALIGNED = prior.JOINT.prior
BASE = HOME/prior.ID
REPLAY = HOME/candidate.ID


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241008 and len(SLOTS)==cfg['n']==4,
          'changed optical protocol')
    explicit = ranges.check_registration(SPEC)
    batch = prior.registration()
    original = read(BASE/'audit/summary.json')
    report = read(REPLAY/'summary.json')
    check(read(BASE/'registration.json')==batch and explicit==batch['explicit_ranges']
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base'))
          and sha(BASE/'audit/summary.json')==cfg['resident_report'] and original['verified_bites']==3
          and original['physical']==sha(BASE/'lock.json') and original['scores']==sha(BASE/'audit/scores.json')
          and not original['passed'],'different previous simulation')
    check(sha(REPLAY/'summary.json')==cfg['calibration_report'] and report['passed']
          and report['lock']==sha(REPLAY/'lock.json') and report['scores']==sha(REPLAY/'scores.json')
          and report['accepted']==64 and report['joint']==30 and not report['false_progress']
          and report==dict(candidate.describe(read(REPLAY/'scores.json')),lock=report['lock'],scores=report['scores'])
          and read(REPLAY/'lock.json')==dict(start=sha(REPLAY/'start.json'),
                      predictions=sha(candidate.OUT/'predictions.json')),'changed calibration')
    plan = read(REPLAY/'start.json')
    check(all(sha(ROOT/k)==v for k,v in plan['sources'].items()) and
          plan['sources'][candidate.WORKER.relative_to(ROOT).as_posix()]==sha(candidate.WORKER),
          'changed optical reader')
    files = [Path(__file__),SPEC,Path(prior.__file__),Path(candidate.__file__),candidate.WORKER]
    for folder,names in ((BASE,('registration','outcomes','lock','audit/start','audit/lock','audit/scores','audit/summary')),
                         (REPLAY,('start','lock','scores','summary'))):
        for key in names:
            p = folder/(key+'.json')
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'changed source record')
            files.append(p)
    batch['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def channel():
    with patch.object(ALIGNED.candidate,'WORKER',candidate.WORKER):
        return ALIGNED.candidate.channel()


def worker(port,jobs):
    with (patch.multiple(prior,OUT=OUT,LUA=LUA),patch.object(ALIGNED,'CHANNEL',channel())):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA):
        return prior.seal()


def predict(exp,pin):
    with patch.object(ALIGNED,'CHANNEL',channel()):
        prior.predict(exp,pin)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        predict(exp,args.predict)
    elif args.score:
        with patch.multiple(grade,timing=timing,statistics=statistics):
            grade.score(exp,args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            with patch.object(prior,'ID',ID):
                prior.installation(args,batch)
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
