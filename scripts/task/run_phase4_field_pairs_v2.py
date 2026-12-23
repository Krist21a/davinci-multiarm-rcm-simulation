"""Paired first-bite mixed-column test in the original four field simulations."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_pairs_v1 as previous
import phase4_masked_arrival as candidate
import phase4_field_pairs as paired
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_field_step_lazy as live

ID = 'phase4_field_pairs_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'c32bfee4a83ca9038e11fd97ccb44797fd1b81ac8c73baf2f2a3e0f193fe08aa'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    old = HOME/previous.ID
    prior = read(previous.SPEC)
    q = HOME/'phase4_entry_occlusion_worker_v1'
    report = read(q/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID
          and cfg['previous']==sha(old/'field/summary.json')
          and cfg['seed_source']==sha(previous.SPEC)==previous.PIN and 'seed_base' not in cfg
          and all(cfg[k]==v for k,v in prior.items() if k not in ('id','inherit','previous','acquisition','seed_base'))
          and sha(old/'lock.json')==read(old/'field/summary.json')['physical']
          and sha(old/'field/scores.json')==read(old/'field/summary.json')['scores']
          and sha(q/'summary.json')==cfg['worker'] and report['passed'] and report['pairs']==468
          and not report['errors'] and not report['authority'] and sha(q/'scores.json')==report['scores']
          and sha(q/'lock.json')==report['lock'] and sha(q/'start.json')==read(q/'lock.json')['start']
          and read(q/'lock.json')['predictions']==report['scores'],'unverified single-pass comparison')
    batch = previous.registration()
    check(batch==read(old/'registration.json') and batch['closed_stage']['seed_base']==prior['seed_base']
          and parent.ranges.check_registration(previous.SPEC)==batch['explicit_ranges']
          and sha256(live.script()).hexdigest()==batch['shutter'],'changed field design')
    sources = batch['acquisition_sources']
    for f in (SPEC,Path(__file__),Path(candidate.__file__),Path(sys.modules['phase4_entry_occlusion'].__file__),
              old/'field/summary.json',old/'lock.json',q/'start.json',q/'summary.json',
              ROOT/'scripts/analysis/phase4_field_pairs_comparison.py',
              ROOT/'scripts/analysis/phase4_field_pair_vision.py',ROOT/'scripts/analysis/phase4_field_restart.py',
              ROOT/'scripts/vision/phase4_pair_landmarks.py'):
        sources[f.relative_to(ROOT).as_posix()] = sha(f)
    for k,h in read(q/'start.json')['inputs'].items():
        check(sources.setdefault(k,h)==h,'conflicting worker')
    check(all(sha(ROOT/k)==h for k,h in sources.items()),'changed registered sources')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed population')
    return batch


def worker(port,jobs):
    check(candidate.pool.prior is optical,'wrong arrival worker')
    with patch.object(candidate.pool,'channel',candidate.channel):
        return paired.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.port==24780 and args.host=='127.0.0.1' and args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_field_step_paused_audit as audit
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
