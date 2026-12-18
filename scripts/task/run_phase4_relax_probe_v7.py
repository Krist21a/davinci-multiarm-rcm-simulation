"""Closed second-return rehearsal with zero-motion calibration and two in-band confirmations."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_relax_probe_v6 as previous
from run_phase4_relax_probe_v6 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,Trial)
import phase4_visibility_rehearsal_score as review6
import phase4_hold_scale_challenge as scale
import phase4_recovery_confirmation as confirmation

flow = scale.prior
WORKER = ROOT/'scripts/learn/phase4_hold_calibrated_worker.py'
HISTORICAL_HD = audit.live.hold.WORKER
HISTORICAL_WIDE = visual.terminal.WORKER

ID = 'phase4_relax_probe_v7'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '5840824f8bbd027ffae011d864d1e925c2954ba4169ea481222dc9f8eac117af'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def inputs():
    cfg = read(SPEC)
    # Reconstruct V6 under its historical imports even during optical replay.
    with (patch.object(visual.terminal,'WORKER',HISTORICAL_WIDE),
          patch.object(audit.live.hold,'WORKER',HISTORICAL_HD)):
        batch = previous.inputs()
    prior = batch['binding']['relax_protocol']
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID
          and cfg['seed_base']==prior['seed_base']+4 and batch==read(HOME/previous.ID/'registration.json')
          and all(cfg[k]==v for k,v in prior.items()
                  if k not in ('id','inherit','previous','change','seed_base')),'changed paired plan')
    old = HOME/previous.ID/'recovery'
    report = read(old/'summary.json')
    check(sha(old/'summary.json')==cfg['previous'] and report['safe']==4 and not report['passed']
          and sha(old/'scores.json')==report['scores'] and sha(old/'lock.json')==report['lock']
          and sha(old.parent/'lock.json')==report['physical'],'unbound V6')
    paths = [Path(__file__),SPEC,Path(previous.__file__),Path(confirmation.__file__),WORKER,flow.WORKER,
             HISTORICAL_HD,Path(review6.__file__),Path(review6.replay.__file__),Path(audit.optical.__file__),
             old.parent/'registration.json',old.parent/'lock.json',old/'summary.json',old/'scores.json',
             old/'lock.json']
    for module,key in ((flow,'flow'),(scale,'stretch')):
        p = HOME/module.ID
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==cfg[key] and read(p/'start.json')==module.plan()
              and sha(p/'start.json')==read(p/'lock.json')['start']
              and s==dict(module.summarize(read(p/'scores.json')),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
              and not s['authority'] and not s['qualification'],'unbound HD experiment')
        if module is flow:
            check(s['paired']['calibrated']['agree']==s['paired']['n']==271 and not s['paired']['lost'],
                  'unexpected stationary regression')
        else:
            check(s['total']['calibrated']==dict(correct=16,abstain=48),'different deformation controls')
        paths.extend([Path(module.__file__),*(p/(k+'.json') for k in ('start','summary','lock','scores'))])
    sources = batch['acquisition_sources']
    for f in paths:
        k,v = f.relative_to(ROOT).as_posix(),sha(f)
        check(sources.get(k,v)==v,'changed registered file')
        sources[k] = v
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],relax_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'different trial order')
    return batch


def registration():
    batch = inputs()
    check(parent.ranges.check_registration(SPEC)==batch['explicit_ranges']
          and all(sha(ROOT/k)==v for k,v in batch['acquisition_sources'].items()),'changed sources or seeds')
    return batch


@contextmanager
def optics():
    with (previous.optics(),patch.object(audit.live.hold,'WORKER',WORKER),
          patch.object(audit.optical,'Recovery',confirmation.Recovery)):
        check(audit.session.optical.Recovery is confirmation.Recovery and audit.live.hold.WORKER==WORKER,
              'wrong support path')
        yield


def summarize(rows,batch):
    with patch.object(previous.refusal,'summarize',review6.stopped):
        report = previous.summarize(rows,batch)
    return dict(report,hd_reader=sha(WORKER),confirmation=sha(Path(confirmation.__file__)))


def worker(port,jobs):
    with (patch.object(policy,'correction',correction),optics(),action.paused.development(),
          action.clock.development(),patch.object(live,'Trial',Trial)):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        exp = sys.modules[__name__]
        with optics(),action.paused.development():
            check(registration()==read(OUT/'registration.json'),'different acquisition')
            if args.predict:
                audit.predict(exp,args.predict)
            else:
                with (action.clock.development(),patch.multiple(audit.chain,paired_decisions=previous.paired,
                      initial=review6.initial),patch.object(audit,'summarize',summarize)):
                    audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    root = preload.OUT
    check(sha(root/'lock.json')==sha(HOME/preload.ID/'lock.json')
          and read(root/'lock.json')==preload.exp.seal()
          and sha(root/'summary.json')==read(SPEC)['preload'],'different live preload histories')
    if args.check:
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
    parser.description = __doc__
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    run(parser.parse_args())
