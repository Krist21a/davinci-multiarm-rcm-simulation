"""Paired two-cut P1 exposure experiment with frozen image-derived retraction amplitudes."""
from pathlib import Path
import sys
import shutil
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_reacquire_v1 as prior
from run_phase4_reacquire_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,pilot,live,task,
                                     parent,source,optics,route,bridge,field,RESIDENT)
import phase4_tooth_response as study

ID = 'phase4_tooth_views_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '511d0dbcb54b37aa33fe123cc8e0377abc4799658a4ffe44d03b7d8f69bbf668'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def bind(original,plans):
    check(list(original)==list(plans)==list(SLOTS),'changed trials')
    output = {}
    for n,record in original.items():
        q = plans[n]['native']
        check(record['plan']==plans[n]['wide'] and q is not None and not q['authority']
              and q['mm'][1]==record['plan']['mm'][1] and len(set(record['images']))==7,'unpaired forecast')
        path = task.steps(q)
        ref = source.sequence(q,task.MODE,'nominal')
        check(len(path)==len(ref)==33 and all(t==s and np.allclose(pair,np.array([x,y])*.001,
              atol=1.e-16,rtol=0.) for (t,pair),(s,x,y) in zip(path,ref,strict=True)),
              'changed paired schedule')
        output[n] = dict(images=record['images'],plan=q)
    return output


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==prior.ID and cfg['n']==4
          and not cfg['authority'] and not cfg['qualification'] and cfg['ticks']==list(task.TICKS)
          and cfg['physical']==sha(prior.OUT/'lock.json')==sha(HOME/prior.ID/'lock.json')
          and prior.seal()==read(prior.OUT/'lock.json'),'changed protocol')
    batch = prior.registration()
    check(batch==read(prior.OUT/'registration.json')==read(HOME/prior.ID/'registration.json'),
          'changed original experiment')
    p = HOME/study.ID
    s = read(p/'summary.json')
    check(cfg['response']==sha(p/'summary.json')==sha(study.OUT/'summary.json') and
          cfg['proposal']==s['lock']==sha(study.OUT/'lock.json')==sha(p/'lock.json') and
          s['scores']==sha(study.OUT/'scores.json')==sha(p/'scores.json') and
          read(p/'lock.json')==study.lock(study.OUT) and read(study.OUT/'start.json')==study.plan(cfg['vision'])
          and s['results']['native']['available']==20 and s['results']['native']['alarms']==0,
          'unverified or incomplete paired simulation')
    plans = read(study.OUT/'predictions.json')
    check(plans==study.proposals(),'different sealed optical prediction')
    fresh = bind(batch['binding']['reacquire'],plans)
    sources = batch['acquisition_sources']
    paths = [SPEC,Path(__file__),Path(prior.__file__),Path(study.__file__),Path(study.vision.__file__),
             Path(study.vision.eye.__file__),HOME/prior.ID/'lock.json',p/'summary.json',p/'lock.json',
             HOME/study.vision.ID/'summary.json',ROOT/'scripts/analysis/phase4_tooth_views_audit.py']
    for path in paths:
        check(sources.setdefault(path.relative_to(ROOT).as_posix(),sha(path))==sha(path),'changed source')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'unverified input')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,reacquire=fresh))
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
