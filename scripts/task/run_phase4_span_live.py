"""P1 closed WORK depth fits in a fresh single-stroke experiment with all previous interlocks."""
import math
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_review_pipeline as prior
from run_phase4_review_pipeline import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,
    bind,sensor,lens,first,sync,KINDS,at,camera,receipt,gate,entry,inspect,session,original,bite,
    arrival,optical,script,post_receipt,single_session,review,World,Reader,MODE,CLOCKS,grade)
import phase4_span_sequence as replay
from phase4_span_sequence import observer

ID = 'phase4_span_live_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '630b9f4bb7e60054c7a27c77acec78ca8a51e323b6fdd038bb8d3a9efa7b5829'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/prior.ID
FIT = HOME/replay.ID
TIMING = grade.timing


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    plan = replay.registration()
    baseline = read(BASE/'audit/summary.json')
    proof = read(FIT/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149990 and cfg['source_protocol']==prior.PIN
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base'))
          and batch==read(BASE/'registration.json') and cfg['original_observer']==sha(BASE/'audit/summary.json')
          and baseline['verified_bites']==3 and baseline['closed_prefix']['shots']==31 and not baseline['passed']
          and baseline['lock']==sha(BASE/'audit/lock.json') and baseline['scores']==sha(BASE/'audit/scores.json')
          and baseline['physical']==sha(BASE/'lock.json'),'changed pipeline comparison')
    check(plan==read(FIT/'start.json') and cfg['fitted_sequence']==sha(FIT/'summary.json')
          and proof['passed'] and proof['lock']==sha(FIT/'lock.json') and proof['scores']==sha(FIT/'scores.json')
          and all(proof[k]==v for k,v in replay.summary(read(FIT/'scores.json')).items())
          and read(FIT/'lock.json')==dict(start=sha(FIT/'start.json'),predictions=sha(replay.OUT/'predictions.json')),
          'unverified border depth fit')
    files = [SPEC,Path(__file__),Path(prior.__file__),Path(observer.__file__),Path(replay.__file__)]
    for folder,keys in ((BASE,('registration','lock','outcomes','audit/start','audit/lock','audit/scores','audit/summary')),
                        (FIT,('start','lock','scores','summary'))):
        for key in keys:
            file = folder/(key+'.json')
            check(sha(file)==sha(DATA/file.relative_to(HOME)),'changed on-disk evidence')
            files.append(file)
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    sources = batch['acquisition_sources']
    sources.update(plan['sources'])
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


def timing(record,role):
    result = TIMING(record,role)
    clocks = {}
    for kind in ('wide','narrow'):
        receipt = record['frames'][kind]['shutter']['seconds']
        check(set(receipt)=={'prepare','render','read','transfer','finish'} and
              all(type(v) in (float,int) and math.isfinite(v) and v>=0. for v in receipt.values()),
              'invalid shutter times')
        clocks[kind] = {k:v*1000. for k,v in receipt.items()}
    main = result['main_ms']
    total = sum(row['render'] for row in clocks.values())
    return dict(result,shutter_ms=clocks,render_ms=total,
                render_and_motion_ms=total+main['outbound']+main['returning'])


def worker(port,jobs):
    with (patch.object(entry.wall,'channel',observer.channel),patch.multiple(prior,OUT=OUT,LUA=LUA)):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA):
        return prior.seal()


def predict(exp,pin):
    with patch.object(entry.wall,'channel',observer.channel):
        return grade.predict(exp,pin)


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
        predict(exp,args.predict)
    elif args.score:
        with patch.object(grade,'timing',timing):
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
