"""Prospective crossover of three optical progress methods in the paired unmarked simulation."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_side_return_v1 as previous
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_side_crossover as live
import phase4_shaft_crossover as observer
import phase4_return_fraction_screen as study
import phase4_side_return_audit as prior_audit

ID = 'phase4_side_crossover_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '063061f642fa6dc61ddc191c3e5ee31736b800f1be64faaf8018ff94f74a3e2d'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and len(SLOTS)==cfg['n']==4 and cfg['inherit']==previous.ID
          and cfg['orders']==[list(t) for t in live.ORDERS] and cfg['ticks']==list(live.TICKS)
          and cfg['step_m']==live.STEP,'changed fixture')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          sha256(live.script()).hexdigest()==batch['shutter'] and batch['closed_stage']['seed_base']==4241116
          and tuple(batch['binding']['camera'])==live.HOME and list(batch['cases'])==list(SLOTS),
          'different paired baseline')
    summary = HOME/previous.ID/'field/summary.json'
    record = read(summary)
    check(sha(summary)==cfg['previous'] and record['verified']==4 and record['lock']==cfg['vision']
          and record['physical']==sha(summary.parent.parent/'lock.json')==sha(previous.OUT/'lock.json')
          and record['scores']==sha(summary.parent/'scores.json'),'changed original fixture')
    base = HOME/study.ID
    result = read(base/'summary.json')
    check(sha(base/'summary.json')==cfg['study'] and result['post_hoc']
          and not record['causal']['retained'] and record['causal']['states']['partial']==2
          and result['scores']==sha(base/'scores.json') and result['lock']==sha(base/'lock.json')
          and read(base/'start.json')==study.plan() and result==dict(study.summarize(read(base/'scores.json')),
              scores=result['scores'],lock=result['lock'])
          and all(a[0]!=b[0] for a,b in zip(live.ORDERS,previous.live.ORDERS,strict=True)),
          'missing comparison or unchanged active arm')
    sources = batch['acquisition_sources']
    for p in (SPEC,Path(__file__),Path(live.__file__),Path(observer.__file__),Path(observer.progress.__file__),
              Path(study.__file__),Path(prior_audit.__file__),summary,base/'summary.json'):
        k = p.relative_to(ROOT).as_posix()
        check(sources.get(k,sha(p))==sha(p),'changed paired file')
        sources[k] = sha(p)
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
        import phase4_side_crossover_audit as audit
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
