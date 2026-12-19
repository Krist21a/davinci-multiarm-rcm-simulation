"""Evaluate a locked preselected left-hand return with original optics and contact stops."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_bank_stress_v1 as parent_run
from run_phase4_bank_stress_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    previous,observer)
import phase4_peak_return as live
import phase4_bank_stress_audit as prior_audit
import phase4_contact_taper as study

ID = 'phase4_peak_return_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '6ca2d52f54bc98c2e90de527aac830ee99756a256a4948e91324a5502e6fdfa6'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==parent_run.ID and cfg['n']==4
          and cfg['orders']==[list(o) for o in live.ORDERS] and cfg['ticks']==list(live.TICKS)
          and cfg['hd_ticks']==list(live.HD_TICKS) and cfg['step_m']==live.STEP
          and cfg['primary']==live.fusion.PRIMARY and cfg['width']==live.fusion.WIDTH,'changed protocol')
    batch = parent_run.registration()
    check(batch==read(HOME/parent_run.ID/'registration.json') and
          sha256(live.script()).hexdigest()==batch['shutter'] and batch['closed_stage']['seed_base']==4241116
          and list(batch['cases'])==list(SLOTS),'different paired fixture')
    base = HOME/parent_run.ID/'field'
    p = HOME/study.ID
    report = read(p/'summary.json')
    earlier = read(base/'summary.json')
    check(sha(base/'summary.json')==cfg['previous'] and earlier['verified']==3
          and earlier['physical']==sha(parent_run.OUT/'lock.json')==sha(base.parent/'lock.json')
          and earlier['stress_scorer']==sha(Path(prior_audit.__file__))
          and earlier['scores']==sha(base/'scores.json') and sha(p/'summary.json')==cfg['exploration']
          and report['scores']==sha(p/'scores.json') and report['lock']==sha(p/'lock.json')
          and cfg['limit_m']==live.LIMIT and not cfg['qualification'] and read(p/'start.json')==study.plan()
          and report==dict(study.summarize(read(p/'scores.json')),scores=report['scores'],lock=report['lock'])
          and report['selected']=='paired' and tuple(study.ORDER['paired'])==live.ORDER[:6],
          'unverified parent study')
    sources = batch['acquisition_sources']
    modules = (live,parent_run,prior_audit,study,live.fusion,live.stage,live.prior,study.cadence,live.baseline)
    for path in (SPEC,Path(__file__),*(Path(m.__file__) for m in modules),base/'summary.json',p/'summary.json'):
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
        import phase4_peak_return_audit as audit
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
