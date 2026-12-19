"""Four paired post-third optical calibration exposures. No further cutting or release."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_visual_resume_v16 as previous
from run_phase4_visual_resume_v16 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent,
    control,adaptive,heading,live,wall,stage,MODE)
import phase4_third_fixture as fixture
import phase4_third_challenge as study
import phase4_inner_surface_audit as depth
import phase4_support_resume as auxiliary
import phase4_second_session as hd
import phase4_hold_adjacent as adjacent

ID = 'phase4_third_fixture_v3'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '6b8e152d88f69e9f7206266e7198b464a5ec2ab04e4acb4fc40749c40fb4de4a'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'fixture'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and cfg['n']==len(SLOTS)==4
          and cfg['orders']==list(fixture.ORDERS) and cfg['start']==fixture.START and cfg['end']==fixture.END
          and cfg['step_m']==fixture.STEP and cfg['updates']*cfg['interval']==study.N and
          not (cfg['authority'] or cfg['qualification'] or cfg['independent_trials']),'wrong protocol')
    startup = cfg['startup_only']
    aborted = DATA/startup['id']
    check(sha(aborted/'registration.json')==startup['registration'] and
          sha(DATA/(startup['id']+'_install')/'check.json')==startup['installation']
          and {p.relative_to(aborted).as_posix() for p in aborted.rglob('*') if p.is_file()}==
          {'registration.json',*(s+'/protocol.json' for s in SLOTS)}
          and sha(previous.LUA)==read(HOME/previous.ID/'lock.json')['combined.lua'],
          'different startup or shutter')
    failure = cfg['prepare_only']
    folder = DATA/failure['id']
    check(sha(folder/'registration.json')==failure['registration'] and
          sha(folder/'outcomes.json')==failure['outcomes'] and
          callable(fixture.World.command) and fixture.World.command is fixture.base.World.command,
          'changed preparation record or camera command')
    for name,pin in zip(SLOTS,failure['results'],strict=True):
        source = folder/name/'result.json'
        r = read(source)
        check(sha(source)==pin and r['outcome']=='infrastructure_error' and r['phase']=='prepare'
              and not r.get('monitor') and not r.get('moves'),'changed failed preparation')
    batch = previous.registration()
    p = HOME/previous.ID
    s = read(p/'resume/summary.json')
    check(batch==read(p/'registration.json') and sha(p/'resume/summary.json')==cfg['previous']
          and s['physical']==sha(p/'lock.json')==sha(previous.OUT/'lock.json') and s['verified']==4
          and batch['closed_stage']['seed_base']==read(previous.SPEC)['seed_base'] and list(batch['cases'])==list(SLOTS)
          and live.conditions(batch)==dict(zip(SLOTS,live.SCENARIOS,strict=True)),'changed parent')
    paths = [Path(__file__),SPEC,p/'registration.json',p/'lock.json',p/'resume/summary.json']
    for module in (previous,fixture,study,depth,depth.eye,auxiliary,hd,adjacent,fixture.drive):
        paths.append(Path(module.__file__))
    for k,module in (('mechanics',study),('depth',depth),('strip',depth.prior)):
        folder = HOME/module.ID
        summary = read(folder/'summary.json')
        setup = read(folder/'start.json')
        check(sha(folder/'summary.json')==cfg[k] and summary['scores']==sha(folder/'scores.json')
              and summary['lock']==sha(folder/'lock.json') and setup==module.plan()
              and sha(folder/'start.json')==read(folder/'lock.json')['start'],'changed design')
        if k=='mechanics':
            check(summary['eligible']==cfg['orders'][1:],'wrong calibration signs')
        paths.extend(folder/(key+'.json') for key in ('start','summary','scores','lock'))
        paths.extend(ROOT/file for file in setup['inputs'])
    sources = batch['acquisition_sources']
    for path in paths:
        key,digest = path.relative_to(ROOT).as_posix(),sha(path)
        check(sources.setdefault(key,digest)==digest,'different dependency')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,third_fixture=cfg))
    return batch


def worker(port,jobs):
    check(OUT==DATA/ID and OUT!=previous.OUT and LUA.parent==OUT and not LUA.exists(),'not a fresh shutter')
    with (patch.object(fixture.lens,'Trial',fixture.Trial),
          patch.object(fixture.base,'World',fixture.World),control.development(),
          previous.terminal.development(),previous.placement.development(),
          heading.development(),wall.development(),stage.development(),adaptive.development()):
        return live.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong paths')
    if args.predict or args.score:
        import phase4_third_fixture_audit as audit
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
