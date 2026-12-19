"""Prospective cut-bank sensing on new alternating paired returns."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_side_crossover_v1 as previous
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import run_phase4_support_crossover_v1 as parent_run
import phase4_bank_challenge as live
import phase4_shaft_crossover as observer
import phase4_bank_transfer_audit as study
import phase4_support_crossover_audit as prior_audit

ID = 'phase4_bank_challenge_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '62988e9f65a783851446e698fbef06fcbc40408b4f4986def7cad22ce9b60dd7'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==parent_run.ID and cfg['n']==4 and
          cfg['orders']==[list(o) for o in live.ORDERS] and cfg['ticks']==list(live.TICKS)
          and cfg['hd_ticks']==list(live.HD_TICKS) and cfg['step_m']==live.STEP
          and cfg['primary']==study.PRIMARY,'changed challenge')
    batch = parent_run.registration()
    check(batch==read(HOME/parent_run.ID/'registration.json') and
          sha256(live.script()).hexdigest()==batch['shutter'] and batch['closed_stage']['seed_base']==4241116
          and list(batch['cases'])==list(SLOTS),'different paired fixture')
    base = HOME/parent_run.ID/'field'
    p = HOME/study.ID
    report = read(p/'summary.json')
    check(sha(base/'summary.json')==cfg['previous'] and read(base/'summary.json')['verified']==4
          and sha(p/'summary.json')==cfg['transfer'] and report['parent']==cfg['reader']
          and report['scores']==sha(p/'scores.json') and report['lock']==sha(p/'lock.json')
          and read(p/'start.json')==study.plan() and report['overall']['n']==61 and
          report['overall']['scores'][study.PRIMARY]['correct']==61,'different reader')
    sources = batch['acquisition_sources']
    modules = (live,parent_run,prior_audit,study,study.previous,live.eye,live.eye.prior,
               live.eye.aperture,live.eye.aperture.direct,live.eye.local)
    paths = [SPEC,Path(__file__),*(Path(m.__file__) for m in modules),base/'summary.json',p/'summary.json']
    for analysis in (study.previous,study.previous.previous):
        paths.extend(ROOT/key for key in read(HOME/analysis.ID/'start.json')['inputs'])
    for path in paths:
        k = path.relative_to(ROOT).as_posix()
        check(sources.get(k,sha(path))==sha(path),'changed input')
        sources[k] = sha(path)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed acquisition source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_bank_challenge_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            audit.predict(exp,args.predict)
        else:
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
