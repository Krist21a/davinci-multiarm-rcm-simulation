"""Matched full re-executions of all V1 noise streams, never counted as independent trials."""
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
import phase4_inner_paired_audit as evaluation

ID = 'phase4_inner_paired_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '11b71994f40260b6e2c31a47844fe2c2f45dd2a67b98fe61511e320e69a08ecd'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
source = previous.previous


def inputs():
    batch = previous.inputs()
    cfg = read(SPEC)
    template = read(previous.SPEC)
    orig = read(source.SPEC)
    p = HOME/previous.ID
    q = p/'recovery'
    s = read(q/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID
          and cfg['paired_source']==source.ID and cfg['paired_score']==template['first_run']
          and cfg['n']==orig['n']==template['n']==4 and cfg['slots']==orig['slots']==template['slots']
          and cfg['preload']==orig['preload']==template['preload'] and not cfg['independent_trials']
          and not cfg['qualification'] and batch==read(p/'registration.json')
          and sha(p/'registration.json')==read(p/'lock.json')['registration.json']
          and sha(q/'summary.json')==cfg['second_score'] and s['exposures']==0 and not s['verified']
          and s==dict(evaluation.audit.summarize(read(q/'scores.json'),batch),
              physical=sha(p/'lock.json'),lock=sha(q/'lock.json'),scores=sha(q/'scores.json'),
              scorer=sha(Path(independent.__file__)),timing=sha(Path(independent.timing.__file__))),
          'different paired sources')
    paths = [SPEC,Path(__file__),p/'lock.json',p/'registration.json',q/'summary.json',
             q/'scores.json',q/'lock.json']
    paths.extend(Path(m.__file__) for m in (previous,evaluation,evaluation.audit,evaluation.audit.replay))
    sources = batch['acquisition_sources']
    for f in paths:
        k,v = f.relative_to(ROOT).as_posix(),sha(f)
        check(sources.get(k,v)==v,'changed shared dependency')
        sources[k] = v
    seed = orig['seed_base']
    protocol = dict(template,id=ID,seed_base=seed,paired=cfg,purpose=cfg['purpose'],
                    change=template['change'].split('Four new P1 samples')[0].strip())
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=seed),
                 binding=dict(batch['binding'],id=ID,seed_base=seed,relax_protocol=protocol))
    old = read(HOME/source.ID/'registration.json')
    check(bridge.conditions(old)==bridge.conditions(batch)
          and old['closed_stage']==dict(batch['closed_stage'],id=source.ID)
          and old['binding']==dict(batch['binding'],id=source.ID,relax_protocol=orig),
          'not a paired replica')
    return batch


def registration():
    batch = inputs()
    check(parent.ranges.check_registration(source.SPEC)==batch['explicit_ranges'] and all(
          sha(ROOT/k)==v for k,v in batch['acquisition_sources'].items()),'changed sources or seeds')
    return batch


def worker(port,jobs):
    with route.development():
        return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        exp = sys.modules[__name__]
        check(registration()==read(OUT/'registration.json'),'different acquisition')
        with bridge.optics(),route.development(),patch.object(evaluation.v9,'inputs',evaluation.historical):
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
