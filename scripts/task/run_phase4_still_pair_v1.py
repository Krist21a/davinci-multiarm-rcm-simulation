"""Passive third-stage confirmation on consecutive, clock-bound native exposures."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_recovered_stage_v1 as source
from run_phase4_recovered_stage_v1 import (ROOT,HOME,DATA,check,sha,emit,read,pilot,bridge,route,
                                           RESIDENT,live,field,optics,parent,SLOTS)
import phase4_still_pair as trial

ID = 'phase4_still_pair_v1'
OUT = DATA/ID
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '6e76c9ef8ed823675bacd0c06b03d6e39aea6a7bb3eb3c7440644bac065ecbff'
INSTALL = DATA/(ID+'_install')


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['source']==parent.ID and cfg['slots']==list(SLOTS)
          and cfg['steps']==list(trial.TIMES) and cfg['physical']==sha(parent.OUT/'lock.json')
          and not (cfg['authority'] or cfg['qualification'] or cfg['independent_trials']),'changed protocol')
    for k,pin in cfg['parents'].items():
        folder = HOME/k
        check(sha(folder/'summary.json')==pin==sha(DATA/k/'summary.json')
              and read(folder/'summary.json')['scores']==sha(folder/'scores.json')==sha(DATA/k/'scores.json'),
              'unverified parent')
    check(read(HOME/'phase4_stationarity_transfer_v1/summary.json')['candidate']['bracket'],
          'missing prior direction check')
    batch = source.registration()
    pins = batch['acquisition_sources']
    modules = (source,trial,trial.passive,trial.repeat,trial.eye,trial.eye.peak,trial.eye.peak.change,trial.eye.peak.shaft,
               trial.eye.diagnosis,trial.passive.detector)
    for q in [SPEC,Path(__file__),*(Path(m.__file__) for m in modules)]:
        check(pins.setdefault(q.relative_to(ROOT).as_posix(),sha(q))==sha(q),'changed input')
    return dict(batch,stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                binding=dict(batch['binding'],id=ID,still_pair=cfg))


def conditions(batch):
    check(batch['stage']==ID and batch['binding']['still_pair']==read(SPEC),'changed plan')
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
