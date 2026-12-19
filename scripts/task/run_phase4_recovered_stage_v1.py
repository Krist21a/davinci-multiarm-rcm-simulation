"""Register four locked fixture branches for each of the two previous restart histories."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_dual_confirmation_v2 as parent
from run_phase4_dual_confirmation_v2 import (ROOT,HOME,DATA,check,sha,emit,read,pilot,bridge,route,
                                           RESIDENT,live,field,optics)
import phase4_recovered_stage as trial

ID = 'phase4_recovered_stage_v1'
OUT = DATA/ID
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '25cb11dfd557100e31b211ddfd8880415b9dfbf1d40f5ff1c1e8ed0db813a134'
SLOTS = tuple(parent.SLOTS[2:])
BRANCHES = trial.BRANCHES
INSTALL = DATA/(ID+'_install')


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['source']==parent.ID and cfg['id']==ID and cfg['slots']==list(SLOTS)
          and cfg['branches']==list(BRANCHES) and cfg['steps']==list(trial.TIMES) and
          not (cfg['authority'] or cfg['qualification'] or cfg['independent_trials']),'different protocol')
    for k,pin in cfg['parents'].items():
        p = HOME/k
        check(sha(p/'summary.json')==pin==sha(DATA/k/'summary.json')
              and read(p/'summary.json')['scores']==sha(p/'scores.json'),'unverified development parent')
    base = parent.registration()
    check(base==read(HOME/parent.ID/'registration.json')==read(parent.OUT/'registration.json')
          and sha(parent.OUT/'lock.json')==cfg['physical']==sha(HOME/parent.ID/'lock.json')
          and base['closed_stage']['seed_base']==cfg['first_seed'],'different original histories')
    cases = read(HOME/parent.ID/'recovery/scores.json')
    check([k for k,v in cases.items() if v['recovery']['restarted']]==list(SLOTS)
          and all(cases[k]['error']=='support refused at third_stage' for k in SLOTS),
          'changed eligibility')
    for name,mm in zip(BRANCHES,cfg['targets_mm'],strict=True):
        check(all(abs(a*1000.-b)<1.e-10 for a,b in zip(trial.crossing(name,6),mm,strict=True)),
              'different branch')
    modules = (parent,trial,trial.fixture,trial.fixture.wide,trial.adjacent,trial.observer,
               trial.observer.surface,trial.observer.surface.strip,trial.observer.surface.depth,
               trial.observer.surface.jaw,trial.observer.support,trial.observer.support.uncertainty,
               trial.active,trial.active.original,trial.active.reader,field,bridge)
    pins = base['acquisition_sources']
    for q in [SPEC,Path(__file__),*(Path(m.__file__) for m in modules)]:
        check(pins.setdefault(q.relative_to(ROOT).as_posix(),sha(q))==sha(q),'different input')
    base.update(stage=ID,cases={n:base['cases'][n] for n in SLOTS},closed_stage=dict(base['closed_stage'],id=ID),
                binding=dict(base['binding'],id=ID,recovered_stage=cfg))
    return base


def scheduled(base,branch):
    check(branch in BRANCHES and base['stage']==ID and list(base['cases'])==list(SLOTS),'unknown branch')
    return dict(base,binding=dict(base['binding'],recovered_stage=dict(read(SPEC),branch=branch)))


def conditions(batch):
    source = read(HOME/parent.ID/'registration.json')
    check(batch['stage']==ID and batch['probes']==source['probes']
          and batch['binding']['dual_confirmation']==source['binding']['dual_confirmation']
          and batch['cases']=={k:source['cases'][k] for k in SLOTS},'wrong recovery slots')
    table = parent.conditions(source)
    return {k:table[k] for k in SLOTS}


def worker(port,jobs):
    root = jobs[0][0].out.parent
    check(root.parent==OUT and root.name in BRANCHES and all(a.out.parent==root for a,*_ in jobs)
          and [a.challenge for a,*_ in jobs]==list(SLOTS) and
          read(root/'registration.json')['binding']['recovered_stage']['branch']==root.name,'mixed batch')
    with (patch.multiple(bridge,Trial=trial.Trial,conditions=conditions,optics=optics),
          patch.object(live,'World',trial.World),route.development()):
        return bridge.worker(root,root/'combined.lua',port,jobs)


def seal(root):
    check(root.parent==OUT and root.name in BRANCHES and list(read(root/'outcomes.json'))==list(SLOTS)
          and (root/'combined.lua').read_bytes()==live.script(),'changed shutter or schedule')
    files = [root/k for k in ('registration.json','outcomes.json','combined.lua')]
    for n in SLOTS:
        path = root/n
        files.extend(path/k for k in ('protocol.json','run.json','result.json','support.npz',
                                      'uncut.json','final.json') if (path/k).is_file())
        files.extend(sorted(path.glob('*.npz')))
    return {p.relative_to(root).as_posix():sha(p) for p in files}


def run(args):
    check(args.workers==1 and args.host in ('localhost','127.0.0.1') and args.port==24780
          and args.out.resolve()==OUT and args.stage_dir.resolve()==DATA/(ID+'_stage')
          and shutil.disk_usage(DATA).free>8<<30,'wrong output, worker or simulator')
    base = registration()
    if args.check:
        check(not OUT.exists() and not INSTALL.exists() and not args.stage_dir.exists(),'existing output')
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=field.install):
            RESIDENT.installation(args,base)
        return
    pin,branch = args.collect
    proof = read(INSTALL/'check.json')
    check(sha(INSTALL/'check.json')==pin and proof['exited'] and proof['script']==base['shutter']
          and proof['start']==sha(INSTALL/'registration.json') and read(INSTALL/'registration.json')==base
          and branch in BRANCHES,'unverified installation or branch')
    for k in BRANCHES[:BRANCHES.index(branch)]:
        check(read(OUT/k/'lock.json')==seal(OUT/k),'incomplete preceding trial')
    args.out,args.stage_dir = OUT/branch,args.stage_dir/branch
    check(not args.out.exists() and not args.stage_dir.exists(),'not a fresh group')
    batch = scheduled(base,branch)
    pilot.collect(args,batch,worker)
    check(batch==read(args.out/'registration.json')==scheduled(registration(),branch),'changed acquisition')
    emit(args.out/'lock.json',seal(args.out))
    print('seal',sha(args.out/'lock.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect',nargs=2,metavar=('INSTALL','BRANCH'))
    run(parser.parse_args())
