"""Repeat the same first-burst protocol with intermediate stationary observations."""
from pathlib import Path
import shutil
from unittest.mock import patch

import run_phase4_optical_bursts_v1 as previous
from run_phase4_optical_bursts_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,pilot,RESIDENT,
                                          bridge,live,field,route,optics,parent)
import phase4_burst_timing as task

ID = 'phase4_optical_bursts_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '4fcca89cb725b767c59959ba6e1e96a8f77b442360dd5d399f30fb73981b418c'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
AUDITOR = ROOT/'scripts/analysis/phase4_burst_timing_audit.py'


def registration():
    cfg,base = read(SPEC),read(previous.SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and cfg['previous_spec']==previous.PIN
          and cfg['ticks']==list(task.TICKS) and all(cfg[k]==v for k,v in base.items() if k not in
          ('id','inherit','ticks')),'different protected comparison')
    batch = previous.registration()
    files = batch['acquisition_sources']
    for f in (SPEC,Path(__file__),Path(task.__file__),AUDITOR,ROOT/'scripts/analysis/phase4_optical_bursts_audit.py',
              ROOT/'scripts/analysis/phase4_burst_receipts.py'):
        check(files.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'different source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),binding=dict(batch['binding'],id=ID))
    return batch


def worker(port,jobs):
    with task.fresh(),patch.object(bridge,'Trial',task.Trial),route.development(),patch.object(bridge,'optics',optics):
        return bridge.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.host in ('127.0.0.1','localhost') and args.port==24780 and args.workers==1 and
          args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE and not OUT.exists() and
          not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'wrong or reused location')
    batch = registration()
    preload = parent.parent.preload
    check(sha(preload.OUT/'lock.json')==sha(HOME/preload.ID/'lock.json')
          and read(preload.OUT/'lock.json')==preload.exp.seal()
          and sha(preload.OUT/'summary.json')==read(parent.parent.paired.SPEC)['preload'],'different preload')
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
    run(parser.parse_args())
