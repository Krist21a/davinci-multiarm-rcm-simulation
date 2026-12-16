"""One fresh P1 attempt per slot with overlapped, same-instant wide and narrow review."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import run_phase4_first_review_v2 as prior
from run_phase4_first_review_v2 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,
    bind,sensor,lens,first,sync,KINDS,at,camera,receipt,gate,entry,inspect,session,original,bite,
    arrival,optical,script,post_receipt,single_session,review,World,Reader,MODE)
import phase4_review_pipeline as pipeline
import phase4_review_pipeline_audit as grade

ID = 'phase4_review_pipeline_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '10fde936b6011767b4233dc27ef0aef8aa3ceef3e3bfa6545a767ad0589f3a93'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/prior.ID
CLOCKS = HOME/'phase4_primary_witness_v1'


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    previous = read(BASE/'audit/summary.json')
    clocks = read(CLOCKS/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149980 and cfg['parent']==prior.PIN
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base'))
          and batch==read(BASE/'registration.json') and cfg['serial']==sha(BASE/'audit/summary.json')
          and previous['physical']==sha(BASE/'lock.json') and previous['scores']==sha(BASE/'audit/scores.json')
          and previous['lock']==sha(BASE/'audit/lock.json') and previous['verified_bites']==4
          and previous['second_pairs']==previous['second_matched']==4 and not previous['passed']
          and cfg['clocks']==sha(CLOCKS/'summary.json') and clocks['matched']==8
          and clocks['lock']==sha(CLOCKS/'lock.json') and clocks['scores']==sha(CLOCKS/'scores.json')
          and not clocks['ms']['wall']['within'],'changed serial study')
    files = [SPEC,Path(__file__),Path(pipeline.__file__),Path(grade.__file__),Path(prior.__file__)]
    for folder,keys in ((BASE,('registration','lock','audit/start','audit/lock','audit/scores','audit/summary')),
                        (CLOCKS,('lock','scores','summary'))):
        for key in keys:
            file = folder/(key+'.json')
            check(sha(file)==sha(DATA/file.relative_to(HOME)),'different evidence')
            files.append(file)
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping camera seeds')
    sources = batch['acquisition_sources']
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed sources')
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


def profiled(owner,role):
    visit = owner.visit
    def wrapped(trial,*args):
        w = trial.w
        events = []
        active = False
        def timed(name,fn):
            def call(*a,**kw):
                nonlocal active
                if active:
                    return fn(*a,**kw)
                active = True
                begin = perf_counter_ns()
                try:
                    return fn(*a,**kw)
                finally:
                    events.append([name,begin-zero,perf_counter_ns()-zero])
                    active = False
            return call
        command = 'command' if role=='pair' else 'camera_only'
        with ExitStack() as stack:
            for obj,name in ((w,command),(w,'camera'),(owner,'arms'),(w,'audit_plain'),
                             (w,'target_of'),(sync,'sample'),(entry.borrow,'expose')):
                stack.enter_context(patch.object(obj,name,timed(name,getattr(obj,name))))
            zero = perf_counter_ns()
            try:
                return visit(trial,*args)
            finally:
                if role in trial.data:
                    trial.data[role]['visit_ns'] = events
    return wrapped


def worker(port,jobs):
    with (ThreadPoolExecutor(max_workers=1) as pool,
          patch.object(original,'read_pair',partial(pipeline.first_pair,pool)),
          patch.object(review,'read_pair',partial(pipeline.second_pair,pool)),
          patch.object(entry.previous,'visit',profiled(entry.previous,'pair')),
          patch.object(prior.parent,'visit',profiled(prior.parent,'second')),
          patch.multiple(prior,OUT=OUT,LUA=LUA)):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA):
        return prior.seal()


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        grade.predict(exp,args.predict)
    elif args.score:
        grade.score(exp,args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
