"""One guarded closed approach to the second slit target in fresh markerless P1 sessions."""
from pathlib import Path
import sys
from hashlib import sha256
import shutil
from unittest.mock import patch

import run_phase4_inward_review as parent
from run_phase4_inward_review import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS)
import phase4_second_session as live
import phase4_second_path as route
import phase4_function_clock as timing_proof
import phase4_hold_recent as recent

ID = 'phase4_second_approach_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '378a4f343d6fa9259e8631ee52abcec40cf35cdfa7c52b280780ff49a4c2a17d'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
BASE = HOME/parent.ID
MODE = 'second_approach_closed'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4 and cfg['inherit']==parent.ID,
          'changed continuation protocol')
    batch = read(BASE/'registration.json')
    sources = batch['acquisition_sources']
    explicit = parent.ranges.check_registration(SPEC)
    proof = read(BASE/'audit/summary.json')
    check(cfg['parent_score']==sha(BASE/'audit/summary.json') and read(BASE/'lock.json')==parent.seal()
          and proof['physical']==sha(BASE/'lock.json') and proof['scores']==sha(BASE/'audit/scores.json')
          and proof['lock']==sha(BASE/'audit/lock.json') and proof['verified_bites']==2
          and read(BASE/'audit/lock.json')==dict(start=sha(BASE/'audit/start.json'),
                                                predictions=sha(parent.REPORT/'predictions.json'))
          and read(BASE/'audit/start.json')['sources']==sources and batch['explicit_ranges']==explicit
          and sha256(live.SHUTTER()).hexdigest()==batch['shutter'],'changed first stroke basis')
    files = [Path(__file__),Path(parent.__file__),SPEC,parent.SPEC,Path(live.__file__),Path(live.path.__file__),
             Path(live.eyes.__file__),Path(live.clock.__file__),live.hold.WORKER,
             Path(live.hold.__file__),Path(live.source.__file__),Path(live.hold.prior.__file__)]
    for key in ('registration','outcomes','lock','audit/start','audit/lock','audit/scores','audit/summary'):
        files.append(BASE/(key+'.json'))
    for module,key in ((route,'path'),(live.hold,'tracking'),(timing_proof,'timing')):
        folder = HOME/module.ID
        startup = read(folder/'start.json')
        check(sha(folder/'summary.json')==cfg[key] and read(folder/'summary.json')['scores']==sha(folder/'scores.json'),
              'different development source')
        sources.update(startup['files'])
        files += [folder/(k+'.json') for k in ('start','summary','scores')]
    profile = HOME/'phase4_hold_visible_v2/profile.json'
    check(sha(profile)=='e5239bb3785a7ce30acaaa9e48fdcdf07994f0867d122d02b3ae8ddf8a01c601','changed contour model')
    files += [profile,ROOT/'scripts/vision/phase4_hold_contour_fit.py',
              ROOT/'scripts/learn/phase4_hold_local_worker.py',ROOT/'scripts/learn/phase4_hold_flow.py',
              ROOT/'scripts/learn/phase4_hold_contour_worker.py',ROOT/'scripts/learn/phase4_hold_measured_worker.py']
    for p in files:
        if p.is_relative_to(HOME):
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'changed external evidence')
        key = p.relative_to(ROOT).as_posix()
        check(key not in sources or sources[key]==sha(p),'different inherited source')
        sources[key] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source inventory')
    batch.update(stage=ID,binding=dict(batch['binding'],**cfg),shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_second_approach_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        check(parent.registration()==read(BASE/'registration.json')
              and route.registration()==read(HOME/route.ID/'start.json')
              and recent.registration()==read(HOME/recent.ID/'start.json'),'different installation')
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
