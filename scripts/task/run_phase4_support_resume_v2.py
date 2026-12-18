"""Register four fresh full runs of the restricted direct inner measurement."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_support_resume_v1 as previous
from run_phase4_support_resume_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,review6,WORKER,confirmation,
    bridge,independent)

import phase4_native_inner_transfer as transfer
import phase4_inner_recovery as route
import phase4_inner_resume_audit as evaluation

ID = 'phase4_support_resume_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'ccc42d7b2e223c636fdc9c89630621726e372de403ac02169b12725e31f98348'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def inputs():
    batch = previous.inputs()
    cfg = read(SPEC)
    old = batch['binding']['relax_protocol']
    p = HOME/previous.ID
    q = p/'recovery'
    s = read(q/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID
          and cfg['seed_base']==old['seed_base']+4 and batch==read(p/'registration.json')
          and all(cfg[k]==v for k,v in old.items() if k not in ('id','inherit','seed_base'))
          and sha(p/'registration.json')==read(p/'lock.json')['registration.json']
          and sha(q/'summary.json')==cfg['first_run']==transfer.fixed.PIN
          and s==dict(evaluation.stopped.summarize(read(q/'scores.json'),batch),
              physical=sha(p/'lock.json'),lock=sha(q/'lock.json'),scores=sha(q/'scores.json'),
              scorer=sha(Path(independent.__file__)),timing=sha(Path(independent.timing.__file__))),
          'different original trial')
    paths = [SPEC,Path(__file__),p/'lock.json',p/'registration.json',q/'summary.json',
             q/'scores.json',q/'lock.json']
    paths.extend(Path(m.__file__) for m in (previous,evaluation,evaluation.stopped,route,route.optical,
         route.optical.native,route.original,route.reader,route.reader.local,transfer,transfer.fixed))
    for m,key in ((transfer.fixed,'native'),(transfer,'transfer')):
        p = HOME/m.ID
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==cfg[key] and read(p/'start.json')==m.plan()
              and read(p/'lock.json')['start']==sha(p/'start.json')
              and s==dict(m.summarize(read(p/'scores.json')),scores=sha(p/'scores.json'),lock=sha(p/'lock.json'))
              and not s['authority'] and not s['qualification'],'different native evaluation')
        if m is transfer:
            check(s['passed'] and s['positive']==8 and s['control']==4 and s['swaps']==24,'changed transfer')
        else:
            check(s['eligible'] and s['correct_retained']==19 and len(s['additional'])==1
                  and not s['wrong'] and not s['wrong_conflicts'],'changed fallback')
        paths.extend(p/(k+'.json') for k in ('start','lock','scores','summary'))
        paths.extend(ROOT/key for key in m.plan()['sources'])
    sources = batch['acquisition_sources']
    for f in paths:
        k,v = f.relative_to(ROOT).as_posix(),sha(f)
        check(sources.get(k,v)==v,'changed shared dependency')
        sources[k] = v
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],relax_protocol=cfg))
    check(list(bridge.conditions(batch))==list(SLOTS),'changed conditions')
    return batch


def registration():
    batch = inputs()
    check(parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and all(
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
        with bridge.optics(),route.development():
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
