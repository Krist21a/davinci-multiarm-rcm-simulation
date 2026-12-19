"""Four matched active trials with an independent optical veto and a paired second confirmation."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_split_recovery_v1 as parent_run
from run_phase4_repeat_paired_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    policy,correction,span,border,live,MODE,preload,audit,action,visual,review6,WORKER,confirmation,
    bridge,independent,route,evaluation,optics)
import phase4_split_recovery as field

import run_phase4_relax_exchange_v1 as previous
import run_phase4_dual_confirmation_v1 as first_batch
import phase4_dual_confirmation_v2 as dual

ID = 'phase4_dual_confirmation_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'ab610a5240f5bdc2a43ca7b9c2af2fb9a4c9045604ad0141753d62127c9b871f'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def conditions(batch):
    if batch['stage']!=ID:
        return previous.conditions(batch)
    cfg = batch['binding']['dual_confirmation']
    check(cfg==read(SPEC) and sha(SPEC)==PIN and cfg['scenarios']==['relax_large']*4,'wrong conditions')
    variants = {previous.ID:previous.conditions(dict(batch,stage=previous.ID)),parent_run.ID:previous.BASE(batch)}
    chosen = {k:variants[parent][k] for k,parent in zip(SLOTS,cfg['controls'],strict=True)}
    check(all(v.probe==k and v.scenario=='relax_large' and bridge.fixture.recipe(v)==bridge.fixture.RAMP
              and v.guide_band_m==batch['probes'][k]['band'] for k,v in chosen.items()),'changed active control')
    return chosen


def registration():
    cfg = read(SPEC)
    original = read(first_batch.SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['repeat_of']==first_batch.ID and
          cfg==dict(original,id=ID,repeat_of=first_batch.ID,interruption=cfg['interruption'],
                    correction=cfg['correction']),'changed protocol on re-acquisition')
    batch = first_batch.registration()
    folder = HOME/first_batch.ID
    check(sha(folder/'interruption.json')==cfg['interruption']==sha(first_batch.OUT/'interruption.json')
          and read(folder/'registration.json')==batch and all(sha(folder/k)==read(folder/'interruption.json')['files'][k]
          for k in ('registration.json','outcomes.json')),'unverified interruption record')
    sources = batch['acquisition_sources']
    for path in (SPEC,Path(__file__),Path(dual.__file__),*(folder/k for k in
                 ('registration.json','interruption.json','outcomes.json'))):
        key,digest = path.relative_to(ROOT).as_posix(),sha(path)
        check(sources.setdefault(key,digest)==digest,'source conflict')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,dual_confirmation=cfg))
    check(list(conditions(batch))==list(SLOTS),'wrong paired trials')
    return batch


def worker(port,jobs):
    with (patch.multiple(bridge,Trial=dual.Trial,conditions=conditions,optics=optics),
          route.development()):
        return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    exp = sys.modules[__name__]
    if args.observe or args.compare or args.predict or args.score:
        import phase4_dual_confirmation_audit as comparison
        check(registration()==read(OUT/'registration.json'),'different acquisition')
        with (optics(),route.development(),patch.object(evaluation.prior.v9,'inputs',evaluation.prior.historical),
              patch.object(bridge,'conditions',conditions)):
            check(registration()==read(OUT/'registration.json') and bridge.transverse.optical is route.optical,
                  'different reconstruction or optical channel')
            if args.predict:
                independent.predict(exp,args.predict)
            elif args.observe:
                comparison.predict(exp,args.observe)
            elif args.score:
                comparison.score(exp,args.score)
            else:
                comparison.compare(exp,args.compare)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    root = preload.OUT
    check(sha(root/'lock.json')==sha(HOME/preload.ID/'lock.json')
          and read(root/'lock.json')==preload.exp.seal()
          and sha(root/'summary.json')==read(parent_run.paired.SPEC)['preload'],'different live preload histories')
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
    mode.add_argument('--observe')
    mode.add_argument('--compare')
    run(parser.parse_args())
