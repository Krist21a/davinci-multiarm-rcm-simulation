"""Recover the calibrated view after the second stroke, then reobserve and finish the cut."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_visual_resume_v3 as previous
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_resume_surface as live

ID = 'phase4_visual_resume_v4'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'cfde783a68f7a06d8bd8b70f31e7342122588ed1098a150d9fb9a96c4da358ba'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4241140 and len(SLOTS)==cfg['n']==4
          and cfg['inherit']==previous.ID,'changed protocol')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          parent.ranges.check_registration(SPEC)==batch['explicit_ranges'] and
          sha(HOME/previous.ID/'resume/summary.json')==cfg['previous']
          and sha256(live.script()).hexdigest()==batch['shutter'],'different preceding trial')
    sources = batch['acquisition_sources']
    summary = HOME/previous.ID/'resume/summary.json'
    info = read(summary)
    check(info['physical']==sha(HOME/previous.ID/'lock.json')
          and info['lock']==sha(HOME/previous.ID/'resume/lock.json')
          and info['scores']==sha(HOME/previous.ID/'resume/scores.json')
          and info['slots']==4 and info['resumed']==3 and not info['qualification']
          and cfg['contour']==batch['binding']['resume_protocol']['contour']
          and cfg['scenarios']==list(live.SCENARIOS),'unbound camera exercise')
    group = HOME/'phase4_blade_span_v2'
    study = read(group/'summary.json')
    check(sha(group/'summary.json')==cfg['span'] and study['passed']
          and study['chosen']==cfg['method']==live.METHOD and study['applicable']==11
          and study['scores']==sha(group/'scores.json') and sha(group/'lock.json')==study['lock']
          and read(group/'lock.json')['start']==sha(group/'start.json'),'unverified final registration')
    folder = HOME/'phase4_current_surface_v5'
    result = read(folder/'summary.json')
    fit = read(folder/'fit.json')
    check(sha(folder/'summary.json')==cfg['surface'] and result['passed']
          and result['eligible_methods']==['surface'] and not result['authority']
          and result['scores']==sha(folder/'scores.json') and result['lock']==sha(folder/'lock.json')
          and read(folder/'lock.json')['start']==sha(folder/'start.json')
          and fit['metal']['bias_mm']==live.sensor.METAL_MM and fit['material']['bias_mm']==live.sensor.MATERIAL_MM
          and result['bias']['surface']==2 and all(not g['counts']['surface']['false_accepts']
              for g in result['groups'].values()),'unverified closed-stage measurement')
    for p in (SPEC,Path(__file__),Path(live.__file__),summary,Path(live.span.__file__),
              Path(live.sensor.__file__),Path(live.sensor.surface.__file__),Path(live.dual.__file__),
              Path(live.sensor.surface.planar.__file__),Path(live.dual.optical.__file__),
              folder/'summary.json',folder/'fit.json',folder/'start.json',folder/'scores.json',folder/'lock.json',
              ROOT/'scripts/analysis/phase4_dual_front_replay.py',
              Path(live.span.previous.__file__),group/'summary.json',group/'start.json',group/'lock.json',
              group/'scores.json',ROOT/'scripts/analysis/phase4_blade_bisector_replay.py',
              ROOT/'scripts/analysis/phase4_blade_span_replay.py'):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,shutter=sha256(live.script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 binding=dict(batch['binding'],id=ID,seed_base=cfg['seed_base'],resume_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed field cases')
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_resume_audit as audit
        exp = sys.modules[__name__]
        with live.development():
            if args.predict:
                audit.predict(exp,args.predict)
            else:
                with patch.object(live.span.baseline,'near',live.near):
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
