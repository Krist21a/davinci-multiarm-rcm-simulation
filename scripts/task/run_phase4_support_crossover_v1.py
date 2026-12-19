"""Pair unchanged unilateral motion with native HD support and wide return observations."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_side_crossover_v1 as previous
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_support_crossover as live
import phase4_shaft_crossover as observer
import phase4_side_span as study
import phase4_side_crossover_audit as prior_audit

ID = 'phase4_support_crossover_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '83785532ea0e03b3b2e033ae9dd4b7e6e1ccf327c8b1e9b7c977aee0262d95a3'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and len(SLOTS)==cfg['n']==4 and cfg['inherit']==previous.ID
          and cfg['orders']==[list(t) for t in live.ORDERS] and cfg['ticks']==list(live.TICKS)
          and cfg['hd_ticks']==list(live.HD_TICKS) and cfg['step_m']==live.STEP,'changed fixture')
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
    check(sha(base/'summary.json')==cfg['span'] and result['overall']['disagreement']==9
          and record['causal']['appearance']['retained'] and record['reproduced']==12
          and result['scores']==sha(base/'scores.json') and result['protocol']==sha(base/'start.json')
          and read(base/'start.json')==study.plan() and result==dict(study.summarize(read(base/'scores.json')),
              scores=result['scores'],protocol=result['protocol'],parents={m.ID:sha(HOME/m.ID/'field/summary.json')
              for m in study.MODULES}),'incorrect material evidence')
    sources = batch['acquisition_sources']
    modules = (live,observer,study,prior_audit,live.route,live.route.optical,live.route.optical.reader,
               live.bridge,live.bridge.lens,live.bridge.optical)
    for p in (SPEC,Path(__file__),*(Path(m.__file__) for m in modules),summary,base/'summary.json'):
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
        import phase4_support_crossover_audit as audit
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
