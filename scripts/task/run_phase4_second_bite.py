"""Collect a fresh four-condition markerless first and second stroke with visual return."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_second_adjustment_v2 as previous
import run_phase4_second_approach as base
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_second_bite_session as live
import phase4_functional_paths as study

ID = 'phase4_second_bite_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '57f2bd65499a860cf85300568739806b66a4745faea30f27d29a9df90f1a9d26'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4 and cfg['seed_base']==4241040
          and cfg['inherit']==previous.ID,'changed second stroke protocol')
    folder = HOME/previous.ID
    batch = previous.registration()
    check(read(folder/'registration.json')==batch and cfg['prior']==sha(folder/'continuation/summary.json')
          and read(folder/'continuation/summary.json')['verified_bites']==4
          and cfg['projection']==study.PIN==sha(study.SOURCE/'summary.json')
          and parent.ranges.check_registration(SPEC)==batch['explicit_ranges'],'wrong optical evidence')
    folder = HOME/study.ID
    report = read(folder/'summary.json')
    check(cfg['motion']==sha(folder/'summary.json') and report['corroborated']==3 and report['unsupported']==0
          and report['approaches']==8 and not report['online'] and report==dict(
              study.summarize(read(folder/'scores.json')),scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json'))
          and study.registration()==read(folder/'start.json') and
          study.approach_audit.replay.lock(study.OUT)==read(folder/'lock.json'),'unbound preflight')
    sources = batch['acquisition_sources']
    for f in (SPEC,Path(__file__),Path(live.__file__),Path(live.control.__file__),
              Path(live.control.policy.__file__),Path(study.__file__),Path(study.previous.__file__)):
        sources[f.relative_to(ROOT).as_posix()] = sha(f)
    for parent_dir in (folder,study.SOURCE):
        for name in ('start','lock','scores','summary'):
            path = parent_dir/(name+'.json')
            sources[path.relative_to(ROOT).as_posix()] = sha(path)
    check(batch['binding']['review']==[0.,4.5,.088] and batch['binding']['settings']['3']==[4.75,.25]
          and batch['shutter']==sha256(live.prior.script()).hexdigest(),'unexpected camera or controls')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],second_bite_protocol=cfg))
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_second_bite_audit as audit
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
