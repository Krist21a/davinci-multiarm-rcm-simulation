"""First guarded unequal return from live HD and wide images, before a third approach."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_uneven_views_v1 as parent
from run_phase4_uneven_views_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,pilot,
                                         RESIDENT,bridge,live,field,route,optics)
import phase4_optical_bursts as task

ID = 'phase4_optical_bursts_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '037e0cccede0b90631ce96d66cca675b337d3a2026ce1d93506423fdaf90bbe3'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==4 and cfg['inherit']==parent.ID and
          cfg['ticks']==list(task.TICKS) and cfg['epochs']==list(task.EPOCHS)
          and not cfg['qualification'] and not cfg['independent_trials'],'unregistered trial')
    batch = parent.registration()
    check(batch==read(HOME/parent.ID/'registration.json')==read(parent.OUT/'registration.json') and
          'reacquire' not in batch['binding'] and parent.seal()==read(parent.OUT/'lock.json'),
          'different trial base or supplied allocation')
    raw = HOME/'phase4_tooth_request_v1'
    ctrl = HOME/'phase4_tooth_views_v1/audit'
    check(sha(raw/'summary.json')==cfg['first'] and sha(ctrl/'summary.json')==cfg['reference']
          and read(ctrl/'summary.json')['verified']==4,'missing controls')
    first = read(raw/'summary.json')['results']
    check(first['initial']['first']==4 and first['initial']['mask_attempts']==8 and
          not first['initial']['masked_allocations'] and all(not r['wrong_first'] for r in first.values())
          and all(not first[k]['first'] for k in ('after','prior_after')),'unverified reader')
    task.channel.reader.calibration()
    sources = batch['acquisition_sources']
    paths = [SPEC,Path(__file__),Path(parent.__file__),raw/'summary.json',ctrl/'summary.json',
             task.channel.reader.SPEC,*(Path(m.__file__) for m in (task,task.channel,task.channel.reader,
             task.confirmation,task.dual,task.dual.reader,task.paired,task.fixture,bridge,bridge.transverse)),
             ROOT/'scripts/task/phase4_reacquire.py',ROOT/'scripts/task/phase4_recovery_hold.py']
    for k,v in read(raw/'start.json')['inputs'].items():
        check(sources.setdefault(k,v)==v,'different optical reader')
    for path in paths:
        check(sources.setdefault(path.relative_to(ROOT).as_posix(),sha(path))==sha(path),'changed trial source')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed dependency')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),binding=dict(batch['binding'],id=ID))
    return batch


def worker(port,jobs):
    with patch.object(bridge,'Trial',task.Trial),route.development(),patch.object(bridge,'optics',optics):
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
