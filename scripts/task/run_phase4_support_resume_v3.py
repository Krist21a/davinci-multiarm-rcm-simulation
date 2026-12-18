"""Fresh simulations with attested calibrated HD flow and original terminal wall sampling."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_support_resume_v2 as previous
from run_phase4_support_resume_v2 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,review6,WORKER,confirmation,
    bridge,independent,route)
import phase4_calibrated_resume_audit as evaluation
import phase4_combined_reader as integration
import run_phase4_inner_paired_v1 as matched

ID = 'phase4_support_resume_v3'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'cf5828a0aef022bdd7500596f1311c5eede15cef4fc581459481b654a3b18b72'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
ORIGINAL = bridge.optics


def inputs():
    cfg = read(SPEC)
    batch = previous.inputs()
    template = read(previous.SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID
          and all(cfg[k]==v for k,v in template.items() if k not in ('id','inherit','seed_base'))
          and cfg['seed_base']==template['seed_base']+4 and batch==read(HOME/previous.ID/'registration.json')
          and cfg['comparison']==integration.PIN,'changed calibration study')
    paths = [SPEC,Path(__file__),integration.optical.WORKER,Path(integration.__file__),
             Path(previous.__file__),Path(evaluation.__file__),Path(matched.__file__),matched.SPEC]
    for m,key,scorer in ((previous,'predecessor',evaluation.audit),(matched,'matched',evaluation.prior)):
        p = HOME/m.ID
        q = p/'recovery'
        s = read(q/'summary.json')
        check(sha(q/'summary.json')==cfg[key] and sha(p/'registration.json')==read(p/'lock.json')['registration.json']
              and s==dict(scorer.summarize(read(q/'scores.json'),read(p/'registration.json')),
                  physical=sha(p/'lock.json'),lock=sha(q/'lock.json'),scores=sha(q/'scores.json'),
                  scorer=sha(Path(independent.__file__)),timing=sha(Path(independent.timing.__file__)))
              and not s['qualification'] and not s['verified'],'different run')
        paths.extend([p/'registration.json',p/'lock.json',q/'scores.json',q/'summary.json',q/'lock.json',
                      Path(scorer.__file__),Path(evaluation.audit.replay.__file__)])
    p = HOME/integration.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==cfg['integration'] and read(p/'start.json')==integration.plan()
          and s==dict(integration.summarize(read(p/'scores.json')),start=sha(p/'start.json'),
                      scores=sha(p/'scores.json')) and s['exact'] and s['wall_candidates']>0,
          'unverified worker')
    paths.extend(p/(k+'.json') for k in ('start','summary','scores'))
    paths.extend(ROOT/k for k in integration.plan()['sources'])
    paths.extend(HOME/integration.study.ID/(k+'.json') for k in ('start','lock','scores','summary'))
    sources = batch['acquisition_sources']
    for f in paths:
        k,v = f.relative_to(ROOT).as_posix(),sha(f)
        check(sources.get(k,v)==v,'changed source')
        sources[k] = v
    seed = cfg['seed_base']
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=seed),
                 binding=dict(batch['binding'],id=ID,seed_base=seed,relax_protocol=cfg))
    check(list(bridge.conditions(batch))==list(SLOTS),'changed conditions')
    return batch


@contextmanager
def optics():
    with ORIGINAL(),evaluation.wall.development():
        yield


def registration():
    batch = inputs()
    check(parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and all(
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
