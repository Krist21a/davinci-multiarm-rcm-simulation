"""Acquire actual post-return views without giving a proposed third bite any actuator access."""
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import run_phase4_uneven_views_v1 as parent
from run_phase4_uneven_views_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,pilot,
                                       RESIDENT,bridge,live,field,route,optics)
import phase4_reacquire as task
import phase4_uneven_response_audit as source

ID = 'phase4_reacquire_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '3879aaa39276d4ab450b508fe41fc331aec7bb9b2cfb573c1d5633236e09a95a'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==parent.ID and cfg['n']==4
          and not cfg['authority'] and not cfg['qualification'] and cfg['ticks']==list(task.TICKS),
          'changed acquisition')
    batch = parent.registration()
    check(batch==read(HOME/parent.ID/'registration.json')==read(parent.OUT/'registration.json')
          and cfg['physical']==sha(HOME/parent.ID/'lock.json')==sha(parent.OUT/'lock.json')
          and parent.seal()==read(parent.OUT/'lock.json'),'different optical reference')
    for key,pin in cfg['inputs'].items():
        p,q = HOME/key,DATA/key
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin==sha(q/'summary.json') and
              s['scores']==sha(p/'scores.json')==sha(q/'scores.json') and
              s['lock']==sha(p/'lock.json')==sha(q/'lock.json') and source.lock(q)==read(p/'lock.json'),
              'changed earlier record')
    design = read(source.OUT/'start.json')
    sealed = read(source.OUT/'predictions.json')
    check(design==source.plan() and sealed==source.proposals(design)
          and cfg['optical']==sealed['optical']==sha(parent.REPORT/'lock.json') and
          cfg['proposal']==sha(source.OUT/'lock.json'),'unverified archived predictions')
    raw = read(parent.REPORT/'predictions.json')
    output = {}
    for n in SLOTS:
        old = raw[n]
        a,b = old['samples']
        plan = sealed['rows'][n]['plan']
        check(old['status']=='read' and old['prediction']==sealed['rows'][n]['prediction']
              and a['images'][:3]==b['images'][:3] and
              plan==source.reader.forecast(old['prediction']) and plan is not None,'missing forecast')
        steps = task.steps(plan)
        reference = source.sequence(plan,task.MODE,'nominal')
        check(len(steps)==len(reference)==33 and all(t==s and np.allclose(pair,np.array([x,y])*.001,
              atol=1.e-16,rtol=0.) for (t,pair),(s,x,y) in zip(steps,reference,strict=True)),
              'different registered path')
        output[n] = dict(images=a['images']+b['images'][-2:],plan=plan)
    sources = batch['acquisition_sources']
    paths = [SPEC,Path(__file__),Path(parent.__file__),Path(task.__file__),Path(source.__file__),
             Path(source.reader.__file__),HOME/parent.ID/'lock.json',HOME/source.ID/'lock.json']
    paths.extend(HOME/k/'summary.json' for k in cfg['inputs'])
    for f in paths:
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'changed source')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'unregistered sources')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,reacquire=output))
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
