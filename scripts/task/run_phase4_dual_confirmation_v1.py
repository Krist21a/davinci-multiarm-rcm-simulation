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
import phase4_dual_confirmation as dual

ID = 'phase4_dual_confirmation_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '270c793fbd415686fc2b232a62651b46697c70b5f1affedf2b9d8c6e77cb95d9'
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
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and cfg['origin']==353 and
          not cfg['independent_trials'] and not cfg['qualification'] and len(SLOTS)==cfg['n']==4,'wrong protocol')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json'),'different initialization')
    paths = [SPEC,Path(__file__),Path(previous.__file__)]
    for exp,pin in zip((previous,parent_run),cfg['scores'],strict=True):
        f = HOME/exp.ID
        s = read(f/'recovery/summary.json')
        check(sha(f/'recovery/summary.json')==pin and sha(f/'recovery/scores.json')==s['scores']
              and sha(f/'lock.json')==s['physical']==sha(exp.OUT/'lock.json')
              and sha(f/'registration.json')==read(f/'lock.json')['registration.json'],'changed paired controls')
        paths.extend(f/k for k in ('registration.json','lock.json','recovery/summary.json','recovery/scores.json'))
    for batch_id,pin in (('phase4_global_change_v1',cfg['global_change']),
                         ('phase4_global_uncertainty_v1',cfg['uncertainty'])):
        folder = HOME/batch_id
        check(sha(folder/'summary.json')==pin and sha(folder/'scores.json')==read(folder/'summary.json')['scores'],
              'changed calibration study')
        paths.extend(folder/k for k in ('start.json','summary.json','scores.json'))
        paths.extend(ROOT/k for k in read(folder/'start.json')['inputs' if 'uncertainty' in batch_id else 'sources'])
    check(set(cfg['calibration']).isdisjoint(cfg['controls']),'used paired trials for calibration')
    training = read(HOME/'phase4_global_change_v1/scores.json')
    examples = [x for k in cfg['calibration'] for v in training[k].values() for x in v['frames']]
    check(len(examples)==77 and list(cfg['radii'])==list(dual.reader.interval.SOURCES) and
          all(r==max(abs(x['results'][m]['mm']-x['relative']['full']['mm']) for x in examples
                     if x['results'][m]['mm'] is not None) for m,r in cfg['radii'].items()),'uncalibrated intervals')
    paths.extend(Path(m.__file__) for m in (dual,dual.wide,dual.reader,dual.reader.change,dual.reader.interval))
    sources = batch['acquisition_sources']
    for path in paths:
        key,digest = path.relative_to(ROOT).as_posix(),sha(path)
        check(sources.setdefault(key,digest)==digest,'changed source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,dual_confirmation=cfg))
    check(list(conditions(batch))==list(SLOTS),'wrong active slots')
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
