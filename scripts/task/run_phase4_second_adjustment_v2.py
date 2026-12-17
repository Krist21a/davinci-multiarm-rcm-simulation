"""Four fresh streams through one guarded closed micro-adjustment. No second opening."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_second_adjustment as failed
import run_phase4_second_approach as base
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_adjustment_session as live
import phase4_second_guarded as study

ID = 'phase4_second_adjustment_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '2ba53b024b3943020c7312923e3ef301fec619443d709005eb4480dbde7c99b1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
BASE = HOME/base.ID
MODE = 'second_adjustment_closed'


def binding(original,cfg,settings):
    check('review' not in cfg and 'camera' not in cfg and 'settings' not in original
          and 'adjustment_protocol' not in original and original['review']==list(bind.host.fsm.REVIEW)
          and original['slots']==SLOTS and settings['3']==[4.75,.25],
          'changed camera, slots or motion geometry')
    result = dict(original,id=ID,seed_base=cfg['seed_base'],settings=settings,adjustment_protocol=cfg)
    check(all(result[k]==v for k,v in original.items() if k not in ('id','seed_base'))
          and result['review']==[0.,4.5,.088],'inherited control fields changed')
    return result


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4 and cfg['inherit']==base.ID
          and cfg['seed_base']==4241036 and cfg['original_setup_sha256']==sha(failed.SPEC)==failed.PIN,
          'changed revision')
    original = read(BASE/'registration.json')
    batch = failed.registration()
    check(parent.ranges.check_registration(SPEC)==original['explicit_ranges']
          and cfg['acquisition']==sha(BASE/'lock.json')
          and cfg['approach_report_sha256']==sha(BASE/'continuation/summary.json')
          and cfg['preflight']==sha(HOME/study.ID/'summary.json')
          and batch['binding']['review']==cfg['approach_report_sha256']
          and all(read(failed.SPEC)[k]==cfg[k] for k in ('purpose','observation','assessment')),
          'changed ancestry or failure mode')
    settings = read(HOME/study.prior.ID/'start.json')['settings']
    updated = binding(original['binding'],cfg,settings)
    batch.update(stage=ID,binding=updated,
                 closed_stage=dict(original['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    for f in (SPEC,Path(__file__)):
        batch['acquisition_sources'][f.relative_to(ROOT).as_posix()] = sha(f)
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
