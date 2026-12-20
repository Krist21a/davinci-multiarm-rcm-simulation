"""Registered, non-actuating optical readout of unequal release in four P1 simulations."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_split_recovery_v1 as parent
from run_phase4_split_recovery_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,pilot,
                                         RESIDENT,bridge,live,field,route,optics)
import phase4_uneven_views as task
import phase4_uneven_reader as vision
import phase4_uneven_relaxation as screen

ID = 'phase4_uneven_views_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '07823fb128af07cfa0f2ce90870a01ad2edaaa570f6c9847053020f1e8702c62'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==parent.ID and cfg['n']==4
          and not cfg['authority'] and not cfg['qualification'],'changed passive protocol')
    batch = parent.registration()
    check(batch==read(HOME/parent.ID/'registration.json') and list(SLOTS)==list(batch['cases'])
          and batch['closed_stage']['seed_base']==4241228,'different two-cut history')
    p = HOME/screen.ID
    result = read(p/'summary.json')
    design = screen.plan()
    check(sha(p/'summary.json')==cfg['mechanics']==sha(screen.OUT/'summary.json') and
          result['scores']==sha(p/'scores.json')==sha(screen.OUT/'scores.json') and
          result['lock']==sha(p/'lock.json')==sha(screen.OUT/'lock.json') and
          screen.lock(screen.OUT)==read(p/'lock.json') and read(p/'start.json')==design and
          result==dict(screen.summarize(read(p/'scores.json'),design),scores=result['scores'],lock=result['lock'])
          and cfg['gap_um']==max(result['optical_screen_um']),'different physical comparison')
    z = cfg['gap_um']
    expected = {n:screen.LEVELS[('left_' if i%2==0 else 'right_')+str(z)] for i,n in enumerate(SLOTS)}
    check(cfg['levels_um']==expected and all(len(task.schedule(v))==30 for v in expected.values()),
          'different paired conditions')
    for key,record in cfg['sources'].items():
        base = HOME/key
        s = read(base/'summary.json')
        check(sha(base/'summary.json')==record==sha(DATA/key/'summary.json') and
              s['scores']==sha(base/'scores.json')==sha(DATA/key/'scores.json') and
              s['lock']==sha(base/'lock.json')==sha(DATA/key/'lock.json'),'changed prior evidence')
    sources = batch['acquisition_sources']
    paths = [SPEC,Path(__file__),p/'summary.json',Path(screen.__file__),Path(vision.__file__),
             Path(task.__file__),Path(parent.__file__),Path(task.closed.__file__),
             ROOT/'scripts/task/phase4_right_lead.py',ROOT/'scripts/vision/phase4_bilateral_warning.py',
             ROOT/'scripts/analysis/phase4_uneven_views_audit.py',
             ROOT/'scripts/analysis/phase4_global_change_audit.py',
             ROOT/'scripts/analysis/phase4_direction_pair_audit.py',
             ROOT/'scripts/analysis/phase4_bank_stress_audit.py',
             ROOT/'scripts/analysis/phase4_bilateral_warning_audit.py',
             ROOT/'scripts/analysis/phase4_pull_cadence.py',
             ROOT/'scripts/vision/phase4_global_change.py',ROOT/'scripts/vision/phase4_jaw_origin.py',
             ROOT/'scripts/vision/phase4_shaft_motion.py',ROOT/'scripts/analysis/phase4_jaw_origin_audit.py']
    for f in paths:
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'different acquisition input')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'unregistered acquisition sources')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,uneven=cfg))
    return batch


def worker(port,jobs):
    with patch.object(bridge,'Trial',task.Trial),route.development(),patch.object(bridge,'optics',optics):
        return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.host in ('127.0.0.1','localhost') and args.port==24780 and args.workers==1
          and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'incorrect local launch')
    batch = registration()
    if args.predict or args.score:
        import phase4_uneven_views_audit as audit
        check(batch==read(OUT/'registration.json'),'changed registration')
        exp = sys.modules[__name__]
        if args.predict:
            audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    preload = parent.preload
    check(sha(preload.OUT/'lock.json')==sha(HOME/preload.ID/'lock.json')
          and read(preload.OUT/'lock.json')==preload.exp.seal()
          and sha(preload.OUT/'summary.json')==read(parent.paired.SPEC)['preload'],'different live preload')
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=field.install):
            RESIDENT.installation(args,batch)
    else:
        p = DATA/(ID+'_install')
        proof = read(p/'check.json')
        check(sha(p/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
              and sha(p/'registration.json')==proof['start'] and read(p/'registration.json')==batch,
              'unverified installation')
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'different collection')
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
