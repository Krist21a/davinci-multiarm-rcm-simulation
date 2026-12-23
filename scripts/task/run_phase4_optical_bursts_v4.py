"""A stationary optical check between a shortened third request and any fourth one."""
from pathlib import Path
import shutil
from unittest.mock import patch

import run_phase4_optical_bursts_v3 as previous
from run_phase4_optical_bursts_v3 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,pilot,RESIDENT,
                                          bridge,live,field,route,optics,parent)
import phase4_metered_bursts as task

ID = 'phase4_optical_bursts_v4'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'fb0a624662e9e284b70f3bfab7fa347087d2e0dee8f79be4386cdcca55cf9cbd'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
AUDITOR = ROOT/'scripts/analysis/phase4_metered_bursts_audit.py'


def registration():
    cfg,base = read(SPEC),read(previous.SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and
          cfg['previous_spec']==previous.PIN and all(cfg[k]==v for k,v in base.items() if k not in
          ('id','inherit','previous_spec','amendment','design','paired','replay'))
          and list(task.SPLIT_TICKS)==cfg['split_ticks'] and list(task.SPLIT_EPOCHS)==cfg['split_epochs'],'different live protocol')
    review = HOME/previous.ID/'audit'
    check(sha(review/'summary.json')==cfg['paired'] and
          read(review/'summary.json')['verified']==len(SLOTS) and
          sha(review/'scores.json')==read(review/'summary.json')['scores'],'unverified online reference')
    short = HOME/'phase4_partial_burst_v1'
    p = HOME/'phase4_balance_limit_v1'
    report = read(p/'summary.json')
    check(sha(p/'summary.json')==cfg['replay'] and report['screen'] and
          sha(p/'scores.json')==report['scores'] and sha(p/'lock.json')==report['lock'] and
          sha(p/'start.json')==read(p/'lock.json')['start'] and
          sha(short/'summary.json')==cfg['partial']==read(p/'start.json')['source'] and
          read(short/'summary.json')['verification']==cfg['paired'] and
          all(sha(ROOT/k)==h for k,h in read(p/'start.json')['inputs'].items()),
          'changed or failed counterfactual')
    batch = previous.registration()
    files = batch['acquisition_sources']
    for f in (SPEC,Path(__file__),Path(task.__file__),Path(task.portion.__file__),AUDITOR,
              review/'summary.json',short/'summary.json',
              p/'summary.json',p/'start.json'):
        check(files.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'changed source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),binding=dict(batch['binding'],id=ID))
    return batch


def worker(port,jobs):
    with (task.base.fresh(),
          patch.object(bridge,'Trial',task.Trial),route.development(),patch.object(bridge,'optics',optics)):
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
