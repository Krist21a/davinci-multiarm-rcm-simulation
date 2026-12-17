"""Collect a fresh four-condition markerless first and second stroke with visual return."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_second_bite as previous
import run_phase4_second_approach as base
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_second_bite_tracking as live
import phase4_hold_bridge as study

ID = 'phase4_second_bite_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'f4275e319fa3d8178a2569f24c1a268c7cfa19ea312eb6af0d1b31bb20c4c132'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4 and cfg['seed_base']==4241044
          and cfg['inherit']==previous.ID and cfg['prior']==study.PIN and
          all(cfg[k]==read(previous.SPEC)[k] for k in ('design','observation','assessment','projection','motion')),
          'changed second stroke protocol')
    batch = previous.registration()
    check(read(HOME/previous.ID/'registration.json')==batch and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          batch['shutter']==sha256(live.script()).hexdigest(),'changed acquisition')
    folder = HOME/study.ID
    report = read(folder/'summary.json')
    check(sha(folder/'summary.json')==cfg['bridge'] and report['verified']==report['missing_depth']==4
          and report['false_acceptance']==0 and report==dict(study.summarize(read(folder/'scores.json')),
          scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json'))
          and read(folder/'start.json')==study.registration() and read(folder/'lock.json')==study.lock(study.OUT),
          'unverified recovery or missing control')
    sources = batch['acquisition_sources']
    for f in (SPEC,Path(__file__),Path(live.__file__),Path(study.__file__),Path(live.bridge.__file__),
              HOME/previous.ID/'continuation/summary.json',HOME/previous.ID/'continuation/scores.json',
              *(folder/(k+'.json') for k in ('start','lock','scores','summary'))):
        sources[f.relative_to(ROOT).as_posix()] = sha(f)
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],second_bite_protocol=cfg))
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_second_bite_tracking_audit as audit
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
