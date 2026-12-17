"""Use visual agreement to continue from closed returns to verified withdrawal in disposable P1 simulations."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_visual_chain_v3 as previous
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_chain_visible as live
import phase4_visible_rim_replay as study

ID = 'phase4_visual_chain_v4'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '1117a4a04b5c23ae9e8fdb2b4ae5255e401d1cd092558ae4f270112b013c2315'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241064 and len(SLOTS)==cfg['n']==4
          and cfg['inherit']==previous.ID,'changed protocol')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          sha(HOME/previous.ID/'chain/summary.json')==cfg['previous']==study.previous.PINS[-1]
          and sha256(live.session.script()).hexdigest()==batch['shutter'],'different preceding trial')
    sources = batch['acquisition_sources']
    path = HOME/study.ID
    start = read(path/'start.json')
    report = read(path/'summary.json')
    check(start==study.registration() and sha(path/'summary.json')==cfg['visible']
          and report['lock']==sha(path/'lock.json') and report['scores']==sha(path/'scores.json')
          and report['passed'] and report['verified']==2 and report['negative']==4
          and sha(study.BASE/'summary.json')==cfg['centering']==study.PIN
          and read(study.BASE/'summary.json')['chosen']=='registered'
          and study.previous.registration()==read(study.BASE/'start.json'),
          'unverified visible rim or centring')
    sources.update(start['sources'])
    sources.update(study.previous.registration()['sources'])
    for name in ('start','lock','scores','summary'):
        source = study.BASE/(name+'.json')
        sources[source.relative_to(ROOT).as_posix()] = sha(source)
    for p in (SPEC,Path(__file__),Path(live.__file__),Path(live.chain.__file__),
              HOME/previous.ID/'chain/summary.json',HOME/previous.ID/'chain/scores.json',
              *(path/(key+'.json') for key in ('start','lock','scores','summary'))):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],visible_protocol=cfg))
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_chain_visible_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        check(study.registration()==read(HOME/study.ID/'start.json'),'changed visible rim or centring')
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
