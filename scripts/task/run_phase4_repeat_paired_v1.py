"""Matched V3 simulations with a single guarded stationary correspondence measurement."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_support_resume_v3 as previous
from run_phase4_support_resume_v3 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,review6,WORKER,confirmation,
    bridge,independent,route)
import phase4_repeat_paired_audit as evaluation
from phase4_repeat_paired_audit import screen

ID = 'phase4_repeat_paired_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'b361460fc083da13e50f008156724e6f9c5bfe7b1d882e2830734c8d39edbbe9'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def inputs():
    cfg = read(SPEC)
    batch = previous.inputs()
    template = read(previous.SPEC)
    p = HOME/previous.ID
    q = p/'recovery'
    s = read(q/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==cfg['paired_source']==previous.ID
          and batch==read(p/'registration.json') and cfg['preload']==template['preload']
          and cfg['n']==template['n']==4 and cfg['slots']==template['slots'] and not cfg['qualification']
          and not cfg['independent_trials'] and sha(q/'summary.json')==cfg['paired_score']==screen.PIN
          and s==dict(previous.evaluation.summarize(read(q/'scores.json'),batch),physical=sha(p/'lock.json'),
                      lock=sha(q/'lock.json'),scores=sha(q/'scores.json'),scorer=sha(Path(independent.__file__)),
                      timing=sha(Path(independent.timing.__file__))) and not s['verified'],'different comparison')
    h = HOME/screen.ID
    t = read(h/'summary.json')
    check(sha(h/'summary.json')==cfg['screen'] and read(h/'start.json')==screen.plan()
          and read(h/'lock.json')['start']==sha(h/'start.json')
          and t==dict(screen.summarize(read(h/'scores.json')),scores=sha(h/'scores.json'),lock=sha(h/'lock.json'))
          and t['eligible'] and t['total']['added']==1,'changed optical screen')
    paths = [SPEC,Path(__file__),Path(previous.__file__),Path(evaluation.__file__),p/'registration.json',
             p/'lock.json',q/'scores.json',q/'summary.json',q/'lock.json']
    paths.extend(h/(k+'.json') for k in ('start','lock','summary','scores'))
    paths.extend(ROOT/k for k in screen.plan()['sources'])
    sources = batch['acquisition_sources']
    for f in paths:
        k,v = f.relative_to(ROOT).as_posix(),sha(f)
        check(sources.get(k,v)==v,'changed source')
        sources[k] = v
    protocol = dict(template,id=ID,paired=cfg,purpose=cfg['purpose'],
                    change=template['change'].split('Four new P1 samples')[0].strip(),
                    correction=template['correction'].split('Four fresh P1')[0].strip())
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,relax_protocol=protocol))
    old = read(p/'registration.json')
    check(bridge.conditions(old)==bridge.conditions(batch) and old['closed_stage']==dict(batch['closed_stage'],
          id=previous.ID) and old['binding']==dict(batch['binding'],id=previous.ID,relax_protocol=template),
          'not matched to the V3 acquisition')
    return batch


@contextmanager
def optics():
    with previous.optics(),screen.optical.development():
        yield


def registration():
    batch = inputs()
    check(parent.ranges.check_registration(previous.SPEC)==batch['explicit_ranges'] and all(
          sha(ROOT/k)==v for k,v in batch['acquisition_sources'].items()),'changed sources or seeds')
    return batch


def worker(port,jobs):
    with route.development(),patch.object(bridge,'optics',optics):
        return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        exp = sys.modules[__name__]
        check(registration()==read(OUT/'registration.json'),'different acquisition')
        with optics(),route.development(),patch.object(evaluation.prior.v9,'inputs',evaluation.prior.historical):
            check(registration()==read(OUT/'registration.json') and bridge.transverse.optical is route.optical,
                  'different reconstruction or optical channel')
            if args.predict:
                independent.predict(exp,args.predict)
            else:
                evaluation.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    root = preload.OUT
    check(sha(root/'lock.json')==sha(HOME/preload.ID/'lock.json')
          and read(root/'lock.json')==preload.exp.seal()
          and sha(root/'summary.json')==read(SPEC)['preload'],'different live preload histories')
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=bridge.lens.install):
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
