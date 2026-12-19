"""Closed-cutter, no-action validation on two fresh co-timed HD/wide pairs per state."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_recovered_stage_v1 as source
from run_phase4_recovered_stage_v1 import (ROOT,HOME,DATA,check,sha,emit,read,pilot,bridge,route,
                                           RESIDENT,live,field,optics,parent,SLOTS)
import phase4_static_retry as trial

ID = 'phase4_static_retry_v1'
OUT = DATA/ID
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'b4c0e16303fb5d6200d41240835460fbc6af64c6ab1d4c52a07efb4536837466'
INSTALL = DATA/(ID+'_install')


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['source']==parent.ID and cfg['slots']==list(SLOTS)
          and cfg['orders']==list(trial.ORDERS) and cfg['steps']==list(trial.TIMES)
          and cfg['offsets']==list(trial.OFFSETS) and cfg['physical']==sha(parent.OUT/'lock.json')
          and not (cfg['authority'] or cfg['qualification'] or cfg['independent_trials']),'changed protocol')
    for k,pin in cfg['parents'].items():
        folder = HOME/k
        check(sha(folder/'summary.json')==pin==sha(DATA/k/'summary.json')
              and read(folder/'summary.json')['scores']==sha(folder/'scores.json')==sha(DATA/k/'scores.json'),
              'unverified parent')
    for offsets,mm in zip(trial.SIGNS,cfg['targets_mm'],strict=True):
        check(all(abs(q*trial.fixture.STEP*6000.-v)<1.e-10 for q,v in zip(offsets,mm,strict=True)),
              'changed directions')
    batch = source.registration()
    pins = batch['acquisition_sources']
    modules = (source,trial,trial.eye,trial.eye.peak,trial.eye.peak.change,trial.eye.peak.shaft,
               trial.eye.diagnosis,trial.detector)
    for q in [SPEC,Path(__file__),*(Path(m.__file__) for m in modules)]:
        check(pins.setdefault(q.relative_to(ROOT).as_posix(),sha(q))==sha(q),'changed input')
    return dict(batch,stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                binding=dict(batch['binding'],id=ID,static_retry=cfg))


def conditions(batch):
    check(batch['stage']==ID and batch['binding']['static_retry']==read(SPEC),'changed plan')
    return source.conditions(dict(batch,stage=source.ID))


def worker(port,jobs):
    check([a.challenge for a,*_ in jobs]==list(SLOTS) and all(a.out.parent==OUT for a,*_ in jobs),
          'wrong batch')
    with (patch.multiple(bridge,Trial=trial.Trial,conditions=conditions,optics=optics),
          patch.object(live,'World',trial.World),route.development()):
        return bridge.worker(OUT,OUT/'combined.lua',port,jobs)


def seal():
    check(list(read(OUT/'outcomes.json'))==list(SLOTS) and (OUT/'combined.lua').read_bytes()==live.script(),
          'changed script or cases')
    files = [OUT/k for k in ('registration.json','outcomes.json','combined.lua')]
    for n in SLOTS:
        folder = OUT/n
        files.extend(folder/k for k in ('protocol.json','run.json','result.json','uncut.json','final.json')
                     if (folder/k).is_file())
        files.extend(sorted(folder.rglob('*.npz')))
    return {p.relative_to(OUT).as_posix():sha(p) for p in files}


def run(args):
    check(args.workers==1 and args.host in ('localhost','127.0.0.1') and args.port==24780
          and args.out.resolve()==OUT and args.stage_dir.resolve()==DATA/(ID+'_stage')
          and not OUT.exists() and not args.stage_dir.exists() and shutil.disk_usage(DATA).free>6<<30,
          'wrong worker, path or simulator')
    batch = registration()
    if args.check:
        check(not INSTALL.exists(),'existing installation')
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=field.install):
            RESIDENT.installation(args,batch)
        return
    proof = read(INSTALL/'check.json')
    check(sha(INSTALL/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
          and proof['start']==sha(INSTALL/'registration.json') and read(INSTALL/'registration.json')==batch,
          'unverified installation')
    pilot.collect(args,batch,worker)
    check(batch==read(OUT/'registration.json')==registration(),'acquisition changed')
    emit(OUT/'lock.json',seal())
    print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    run(parser.parse_args())
