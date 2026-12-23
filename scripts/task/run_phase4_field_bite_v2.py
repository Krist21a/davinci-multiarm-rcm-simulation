"""Repeat the registered third stroke after correcting the four-frame arrival dispatcher."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_bite_v1 as failed
import phase4_field_bite_retry as transfer
from run_phase4_field_bite_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    previous,candidate,paired,live,task,MODE)

ID = 'phase4_field_bite_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'cfc52b7cf1b29923164a68e1d581e0b7555e5970a2a921abe0c585123b0060b8'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    batch = failed.registration()
    cfg = read(SPEC)
    prior = HOME/failed.ID
    report = prior/'field/summary.json'
    result = read(report)
    check(sha(SPEC)==PIN and cfg==dict(read(failed.SPEC),id=ID,retry=sha(report),change=cfg['change'])
          and batch==read(prior/'registration.json') and result['dispatch']==3 and result['optical']==1
          and result['third']==0 and result['exact_two']==result['safe']==4 and not result['off_axis']
          and sha(prior/'lock.json')==result['physical'] and sha(prior/'field/scores.json')==result['scores']
          and sha(prior/'remote/lock.json')==result['remote'] and sha(prior/'field/lock.json')==result['lock'],
          'changed development baseline')
    sources = batch['acquisition_sources']
    for f in [SPEC,Path(__file__),Path(transfer.__file__),report,prior/'lock.json',prior/'field/scores.json']:
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'unbound source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS) and transfer.World is failed.transfer.World
          and transfer.Trial.third is failed.transfer.Trial.third,'different motion protocol')
    return batch


def worker(port,jobs):
    check(candidate.pool.prior is optical,'unexpected arrival reader')
    with (patch.object(paired,'Trial',transfer.Trial),patch.object(live,'World',transfer.World),
          patch.object(candidate.pool,'channel',candidate.channel)):
        return paired.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.port==24780 and args.host=='127.0.0.1' and args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_field_bite_retry_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            with patch.object(candidate.pool,'channel',candidate.channel):
                audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        previous.previous.previous.nested_probe()
        print('shutter dispatch',transfer.verify_dispatch(),flush=True)
        failed.check_selection()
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
