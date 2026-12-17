"""Full first-cut experiment with one bounded optical surface estimate on the intact reference."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_route_review as previous
import phase4_surface_reference as optics
from run_phase4_route_review import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,MODE,CLOCKS,grade,camera,entry,receipt,post_receipt,clocks,ranges,script,statistics,
    World,Reader,RESIDENT,timing)

ID = 'phase4_surface_review_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '9fa3fe33a1e6a17f9ef1957896202c1f758ca5441416a709278eab11d9a06e4b'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/previous.ID
REPLAY = HOME/optics.ID
WIDE = previous.previous


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241016 and cfg['n']==len(SLOTS)==4
          and cfg['inherit']==previous.ID and cfg['parent_protocol']==sha(previous.SPEC),
          'changed review plan')
    ranges_seen = ranges.check_registration(SPEC)
    baseline = read(BASE/'audit/summary.json')
    refusal = read(BASE/'audit/scores.json')[SLOTS[-1]]
    check(sha(BASE/'audit/summary.json')==cfg['parent_score'] and baseline['physical']==sha(BASE/'lock.json')
          and baseline['scores']==sha(BASE/'audit/scores.json') and baseline['lock']==sha(BASE/'audit/lock.json')
          and baseline['verified_bites']==baseline['second_verified']==3 and not baseline['passed']
          and baseline['pipeline']['timely']==0 and refusal['binding']['reason']=='no_aperture'
          and not refusal['opening'] and not refusal['bite'],'missing previous refusal')
    proof = read(REPLAY/'summary.json')
    spec = read(REPLAY/'start.json')
    check(sha(REPLAY/'summary.json')==cfg['surface_replay'] and proof['passed']
          and proof['lock']==sha(REPLAY/'lock.json') and proof['scores']==sha(REPLAY/'scores.json')
          and read(REPLAY/'lock.json')==dict(start=sha(REPLAY/'start.json'),
                                              predictions=sha(optics.OUT/'predictions.json'))
          and proof==dict(optics.summary(read(REPLAY/'scores.json')),lock=proof['lock'],scores=proof['scores'])
          and spec==optics.registration(),'unbound development replay')
    batch = previous.registration()
    check(batch==read(BASE/'registration.json') and batch['explicit_ranges']==ranges_seen,
          'changed registered fixture')
    files = [Path(__file__),SPEC,Path(previous.__file__),previous.SPEC,Path(optics.__file__),optics.WORKER]
    for folder,names in ((BASE,('registration','outcomes','lock','audit/start','audit/lock','audit/scores','audit/summary')),
                         (REPLAY,('start','lock','scores','summary'))):
        for key in names:
            p = folder/(key+'.json')
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'changed prior record')
            files.append(p)
    sources = batch['acquisition_sources']
    sources.update(spec['sources'])
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed sources')
    batch.update(stage=ID,binding=dict(batch['binding'],**cfg),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def channel():
    with patch.object(WIDE.ALIGNED.candidate,'WORKER',optics.WORKER):
        return WIDE.ALIGNED.candidate.channel()


def worker(port,jobs):
    with patch.multiple(previous,OUT=OUT,LUA=LUA),patch.object(WIDE,'channel',channel):
        return previous.worker(port,jobs)


def seal():
    with patch.multiple(previous,OUT=OUT,LUA=LUA):
        return previous.seal()


def predict(exp,pin):
    with patch.object(WIDE,'channel',channel):
        previous.predict(exp,pin)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        predict(exp,args.predict)
    elif args.score:
        with patch.multiple(grade,timing=timing,statistics=statistics):
            grade.score(exp,args.score)
            print('seal',sha(REPORT/'summary.json'),flush=True)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            with patch.object(RESIDENT,'ID',ID):
                RESIDENT.installation(args,batch)
        else:
            dest = DATA/(ID+'_install')
            proof = read(dest/'check.json')
            check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
                  and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
                  'installation mismatch')
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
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
