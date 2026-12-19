"""Paired ECM round trip driven by a single wide depth after two native strokes."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_probe_v3 as previous
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_parallax_trial as live
import phase4_ray_parallax as forecast

ID = 'phase4_parallax_paired_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'd447fbd8adcf28210f6382b1f12fc77f0fd65d25ca4161aae5039c6506432b23'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and len(SLOTS)==cfg['n']==4 and cfg['inherit']==previous.ID
          and cfg['scenarios']==['paired_parallax']*4,'changed protocol')
    batch = previous.registration()
    check(batch==read(HOME/previous.ID/'registration.json') and
          sha256(live.script()).hexdigest()==batch['shutter'] and batch['closed_stage']['seed_base']==4241116
          and tuple(batch['binding']['camera'])==live.HOME and list(batch['cases'])==list(SLOTS),
          'different paired baseline')
    summary = HOME/previous.ID/'field/summary.json'
    record = read(summary)
    check(sha(summary)==cfg['previous'] and record['verified']==4 and record['passed'] and
          record['physical']==sha(summary.parent.parent/'lock.json')==sha(previous.OUT/'lock.json')
          and record['scores']==sha(summary.parent/'scores.json'),'missing parent history')
    base = HOME/forecast.ID
    result = read(base/'summary.json')
    check(sha(base/'summary.json')==cfg['forecast'] and read(base/'start.json')==forecast.plan()
          and result==dict(forecast.summarize(read(base/'scores.json')),scores=sha(base/'scores.json'),
              lock=sha(base/'lock.json'),measurements=sha(base/'images_lock.json'))
          and result['directional_screen'],'missing parallax comparison')
    sources = batch['acquisition_sources']
    for p in (SPEC,Path(__file__),Path(live.__file__),Path(live.step.__file__),Path(live.optical.__file__),
              Path(forecast.__file__),Path(forecast.eye.__file__),Path(forecast.parent.__file__),
              Path(forecast.original.__file__),Path(forecast.parent.prior.__file__),forecast.parent.RIG,
              forecast.parent.PLAN,forecast.parent.PROTO,summary,base/'summary.json',
              ROOT/'scripts/analysis/phase4_parallax_audit.py'):
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed registered source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    return batch


def worker(port,jobs):
    return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_parallax_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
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
