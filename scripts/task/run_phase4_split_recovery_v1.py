"""Measure the original active support recovery from two simultaneous markerless views."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_repeat_paired_v1 as paired
from run_phase4_repeat_paired_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,review6,WORKER,confirmation,
    bridge,independent,route,evaluation,optics)
import phase4_split_recovery as field

ID = 'phase4_split_recovery_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '0e38e8eb888e1efb0e09da91df127a9b00f354c9cdd20c20f3e7c4ae4ba428b6'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    batch = paired.registration()
    p = HOME/paired.ID
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==paired.ID and cfg['n']==4
          and cfg['max_wide']==len(field.KEYS) and not cfg['independent_trials'] and not cfg['qualification']
          and batch==read(p/'registration.json') and sha(p/'lock.json')==sha(paired.OUT/'lock.json'),
          'changed matched control')
    paths = [SPEC,Path(__file__),p/'registration.json',p/'lock.json']
    for key,directory in [('baseline',p/'recovery'),('split',HOME/'phase4_split_view_v1/field'),
                          ('range',HOME/'phase4_shaft_range_v1'),('span',HOME/'phase4_split_span_v1')]:
        path = directory/'summary.json'
        check(sha(path)==cfg[key] and sha(directory/'scores.json')==read(path)['scores'],'changed '+key)
        paths.append(path)
    modules = (paired,evaluation,field,field.packet,field.packet.base,field.camera,field.camera.feedback)
    sources = batch['acquisition_sources']
    for f in paths+[Path(m.__file__) for m in modules]:
        k = f.relative_to(ROOT).as_posix()
        check(sources.setdefault(k,sha(f))==sha(f),'changed dependency')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed program')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,split_recovery=cfg))
    check(list(bridge.conditions(batch))==list(SLOTS),'changed perturbation')
    return batch


def worker(port,jobs):
    with patch.object(bridge,'Trial',field.Trial),route.development(),patch.object(bridge,'optics',optics):
        return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.views or args.compare:
        import phase4_split_recovery_audit as extra
        if args.views:
            extra.predict(sys.modules[__name__],args.views)
        else:
            extra.score(sys.modules[__name__],args.compare)
        return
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
          and sha(root/'summary.json')==read(paired.SPEC)['preload'],'different live preload histories')
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=field.install):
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
    mode.add_argument('--views')
    mode.add_argument('--compare')
    run(parser.parse_args())
