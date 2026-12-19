"""Passive third-stage confirmation on consecutive, clock-bound native exposures."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_recovered_stage_v1 as source
from run_phase4_recovered_stage_v1 import (ROOT,HOME,DATA,check,sha,emit,read,pilot,bridge,route,
                                           RESIDENT,live,field,optics,parent,SLOTS)
import run_phase4_still_pair_v1 as failed
import phase4_still_pair_v2 as trial

ID = 'phase4_still_pair_v2'
OUT = DATA/ID
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '44c6137603cbe530cc56349c2fa363ad4d5e59b9074aa759503a2605ed0754b8'
INSTALL = DATA/(ID+'_install')


def registration():
    cfg = read(SPEC)
    batch = failed.registration()
    root = failed.OUT
    files = read(root/'lock.json')
    check(sha(SPEC)==PIN and cfg==dict(read(failed.SPEC),id=ID,repeat_of=failed.ID,
          interruption=sha(root/'lock.json'),correction=cfg['correction'])
          and batch==read(root/'registration.json') and files==failed.seal()
          and all(sha(root/k)==sha(HOME/failed.ID/k) for k in ('registration.json','outcomes.json','lock.json'))
          and read(root/'outcomes.json')==dict.fromkeys(SLOTS,'rejected'),'changed failed acquisition')
    for n in SLOTS:
        d,r = [read(root/n/k) for k in ('run.json','result.json')]
        check(r['outcome']=='rejected' and r['error']=='unexpected motion'
              and 'phase4_still_pair.py' in r['traceback'] and r['dedicated']['exited']
              and r['dedicated']['ports_free'] and len(r['monitor'])==516 and d['closed']
              and d['closures']==2 and not d['still']['complete'] and list(d['still']['views'])==list(trial.KEYS)
              and 'reserve' not in d['cycles']['2'] and 'third_open' not in d,'different partial run')
    pins = batch['acquisition_sources']
    for q in (SPEC,Path(__file__),Path(trial.__file__),
              *(HOME/failed.ID/k for k in ('registration.json','lock.json','outcomes.json'))):
        check(pins.setdefault(q.relative_to(ROOT).as_posix(),sha(q))==sha(q),'changed source')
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
