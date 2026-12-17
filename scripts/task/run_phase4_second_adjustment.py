"""Four fresh streams through one guarded closed micro-adjustment. No second opening."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_second_approach as base
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_adjustment_session as live
import phase4_second_guarded as study

ID = 'phase4_second_adjustment_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '28cbdca22cf03c91bff9c8682f38cac817b7cd4bde36d40eeeefc6f16de11259'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
BASE = HOME/base.ID
MODE = 'second_adjustment_closed'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4 and cfg['inherit']==base.ID
          and cfg['seed_base']==4241032,'different adjustment study')
    batch = base.registration()
    check(parent.ranges.check_registration(SPEC)==batch['explicit_ranges']
          and read(BASE/'registration.json')==batch and read(BASE/'lock.json')==base.seal()
          and cfg['acquisition']==sha(BASE/'lock.json') and cfg['review']==sha(BASE/'continuation/summary.json')
          and sha256(live.SHUTTER()).hexdigest()==batch['shutter'],'unverified approach')
    prev = HOME/study.ID
    result = read(prev/'summary.json')
    check(sha(prev/'summary.json')==cfg['preflight'] and result['accepted']==result['verified']==1
          and result['false_acceptance']==0 and result['all_projections']['exact']==4
          and read(prev/'lock.json')==study.lock(study.OUT)
          and result==dict(study.summarize(read(prev/'scores.json')),scores=sha(prev/'scores.json'),
                           lock=sha(prev/'lock.json')),'different preflight')
    sources = batch['acquisition_sources']
    files = [Path(__file__),SPEC,base.SPEC,Path(base.__file__),Path(live.__file__),Path(base.live.__file__)]
    for key in ('registration','lock','outcomes','audit/start','audit/lock','continuation/start',
                'continuation/lock','continuation/scores','continuation/summary'):
        files.append(BASE/(key+'.json'))
    for unit in (study,study.baseline,study.baseline.plane,study.baseline.plane.previous,study.prior,study.prior.old):
        root = HOME/unit.ID
        files.extend(root/(key+'.json') for key in ('start','lock','summary','scores'))
        files.extend(ROOT/f for f in read(root/'start.json')['files'])
        check(all(sha(ROOT/f)==v for f,v in read(root/'start.json')['files'].items()),'changed geometry')
    for p in set(files):
        if p.is_relative_to(HOME):
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'different external record')
        key = p.relative_to(ROOT).as_posix()
        check(key not in sources or sources[key]==sha(p),'different inherited file')
    for p in sorted(set(files)):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    settings = read(HOME/study.prior.ID/'start.json')['settings']
    batch.update(stage=ID,binding=dict(batch['binding'],settings=settings,**cfg),
                 shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_second_adjustment_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        check(study.registration()==read(HOME/study.ID/'start.json'),'changed geometry')
        with patch.multiple(RESIDENT,ID=ID,script=live.script):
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
