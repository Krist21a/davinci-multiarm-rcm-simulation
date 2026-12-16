"""Simulated P1 single closure with the verified post-bite wide-view development adapter."""
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from types import FunctionType
from unittest.mock import patch

import numpy as np

import run_phase4_dual_window as prior
from run_phase4_dual_window import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,sensor,
    lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,World,Reader,MODE,CLOCKS,grade,camera,entry,script,receipt,post_receipt,clocks)
import phase4_wide_confirm as candidate
import phase4_review_pipeline as pipeline

ID = 'phase4_aligned_review_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'f4589bf9eb9449c05edc110599a97f2756a7e6bb145ed527de44fb43daa77a38'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/prior.ID
CHANNEL = candidate.channel()
ORIGINAL = pipeline.wide_read
K = (*bind.host.K[:3],candidate.SETTING[1])
POST = FunctionType(bind.host.wide_read.__code__,dict(bind.host.wide_read.__globals__,K=K),'post_read')


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    control = read(BASE/'audit/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149904
          and cfg['dual_source']==prior.PIN and cfg['dual_report']==sha(BASE/'audit/summary.json')
          and batch==read(BASE/'registration.json') and control['verified_bites']==4
          and control['second_accepted']==0 and control['pipeline']['windows']['matched']
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base'))
          and cfg['post_response']==dict(gain_rgb=list(candidate.COLOR),far=K[3],phase='p11')
          and bind.host.K[3]==.30 and K[3]==.20,'changed predecessor or response')
    plan = candidate.registration()
    proof = HOME/candidate.ID
    report = read(proof/'summary.json')
    check(cfg['replay']==sha(proof/'summary.json') and plan==read(proof/'start.json')
          and report['passed'] and report['total']['joint']==19 and report['total']['false_progress']==0
          and report['reproduced']==4 and not report['authority'] and not report['qualification']
          and report['lock']==sha(proof/'lock.json') and report['scores']==sha(proof/'scores.json')
          and read(proof/'lock.json')==dict(start=sha(proof/'start.json'),
                                           predictions=sha(candidate.OUT/'predictions.json')),'unbound confirmation')
    sources = batch['acquisition_sources']
    sources.update(plan['sources'])
    files = [SPEC,Path(__file__),Path(candidate.__file__),Path(prior.__file__),Path(pipeline.__file__)]
    for folder,keys in ((BASE,('registration','outcomes','lock','audit/start','audit/lock','audit/scores','audit/summary')),
                        (proof,('start','lock','summary','scores'))):
        for name in keys:
            p = folder/(name+'.json')
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'different report copy')
            files.append(p)
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed input')
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


def wide_read(pipe,images,token,ref,pose):
    if ref:
        return ORIGINAL(pipe,images,token,ref,pose)
    begin = perf_counter_ns()
    check(token==(1,13) and all(not a.flags.writeable for a in images),'unexpected post image')
    mapped = candidate.response(*images,candidate.SETTING)
    digest = bind.host.optics.fingerprint(mapped)
    row = POST(pipe,mapped,token,False,pose)
    return row,digest,begin,perf_counter_ns()


def worker(port,jobs):
    with (patch.multiple(prior,OUT=OUT,LUA=LUA,CHANNEL=CHANNEL),
          patch.object(pipeline,'wide_read',wide_read)):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA):
        return prior.seal()


def replay_pixels(rgb,z):
    # The replay consumes the archived raw optical packet after all original hash checks.
    color = np.rint(rgb*np.array([.41,.41,.37],float)).astype(np.uint8)
    depth = z.copy()
    depth[z>=.20] = 0.
    color.flags.writeable = depth.flags.writeable = False
    return color,depth


def predict(exp,pin):
    original_load,original_map,original_read = sensor.load,bind.response.mapped,bind.host.wide_read
    pending = {}

    def load(folder,tag,i,role,view,lock):
        raw = original_load(folder,tag,i,role,view,lock)
        if tag=='park' and role=='wide':
            check(not pending and i==1,'duplicate replay')
            rgb,z = replay_pixels(*raw[:2])
            pending.update(rgb=rgb,z=z)
            return rgb,z,z>0.
        return raw

    def mapped(rgb):
        if pending:
            check(rgb is pending['rgb'] and not pending.get('mapped'),'unbound conversion')
            pending['mapped'] = True
            return rgb
        return original_map(rgb)

    def decide(pipe,inputs,token,ref,pose):
        if ref:
            check(not pending,'late post replay')
            return original_read(pipe,inputs,token,ref,pose)
        check(token==(1,13) and pending.get('mapped') and inputs[0] is pending['rgb']
              and inputs[1] is pending['z'],'post image from another shutter')
        pending.clear()
        with patch.object(bind.host,'K',K):
            return original_read(pipe,inputs,token,False,pose)

    with (patch.object(prior,'CHANNEL',CHANNEL),patch.object(sensor,'load',load),
          patch.object(bind.response,'mapped',mapped),patch.object(bind.host,'wide_read',decide)):
        prior.predict(exp,pin)
    check(not pending,'unconsumed exposure')


def statistics(scores,baseline):
    stats = prior.prior.statistics(scores,baseline)
    before = clocks(read(BASE/'audit/scores.json'))
    current = clocks(scores)
    valid = stats['station']['verified'] and current['visits']==before['visits']==stats['matched']==8
    stats['station']['previous_wall_ms'] = before['wall']
    return dict(stats,windows=dict(current=current,control=before,matched=valid,
                delta_ms=current['wall']['median']-before['wall']['median'] if valid else None))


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
        with patch.multiple(grade,timing=prior.prior.timing,statistics=statistics):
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
