"""Markerless progress review at the second closed return in a dedicated stepped simulation."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_second_bite_v2 as previous
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_progress_session as live
import phase4_stationary_review_replay as study
import phase4_next_approach as geometry

ID = 'phase4_progress_review_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'de49618af09bf20293653fcb8bfd30d8cc34b3644103487b8491a68cca90c362'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241048 and len(SLOTS)==cfg['n']==4
          and cfg['inherit']==previous.ID,'changed protocol')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          sha(HOME/previous.ID/'continuation/summary.json')==cfg['previous']==geometry.PIN
          and sha256(live.tracked.script()).hexdigest()==batch['shutter'],'different preceding trial')
    sources = batch['acquisition_sources']
    for proof,key in ((study,'clock'),(geometry,'geometry')):
        path = HOME/proof.ID
        start = read(path/'start.json')
        check(start==proof.registration() and sha(path/'summary.json')==cfg[key]
              and read(path/'lock.json')==proof.lock(proof.OUT)
              and read(path/'summary.json')==dict(proof.summarize(read(path/'scores.json')),
                  lock=sha(path/'lock.json'),scores=sha(path/'scores.json')),'unverified development replay')
        sources.update(start['sources'])
        for name in ('start','lock','scores','summary'):
            p = path/(name+'.json')
            sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(read(HOME/geometry.ID/'summary.json')['corroborated']==2
          and read(HOME/study.ID/'summary.json')['negatives']==120,'missing controls')
    for path in (SPEC,Path(__file__),Path(live.__file__),Path(live.progress.__file__),
                 HOME/previous.ID/'continuation/summary.json',HOME/previous.ID/'continuation/scores.json'):
        sources[path.relative_to(ROOT).as_posix()] = sha(path)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],progress_protocol=cfg))
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_progress_audit as audit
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
