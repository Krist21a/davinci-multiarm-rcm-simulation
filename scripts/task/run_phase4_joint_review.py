"""Single-closure simulation using the post-bite adapter and the validated pooled WORK profile."""
from pathlib import Path
import math
import shutil
import sys
from unittest.mock import patch

import run_phase4_aligned_review as prior
from run_phase4_aligned_review import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,World,Reader,MODE,CLOCKS,grade,camera,entry,script,receipt,post_receipt,clocks)
import phase4_joint_projection as transfer
import phase4_open_pool_worker as pooled

ID = 'phase4_joint_review_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'f910cf2efcd4efa172d225cbd686f1c887ba867243cdc80b12995b7f7fca0f4a'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/prior.ID
station = prior.prior.prior
VISIT = station.visit
MOTION = 'call:setRCMTarget'


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    old = read(BASE/'audit/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4150000
          and cfg['aligned_source']==prior.PIN and cfg['aligned_report']==sha(BASE/'audit/summary.json')
          and batch==read(BASE/'registration.json') and old['verified_bites']==old['second_verified']==4
          and old['verified']==3 and not old['passed'] and old['pipeline']['windows']['matched']
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base'))
          and cfg['pooled_profile']==sha(pooled.PROFILE)==pooled.PIN
          and cfg['profile']==pooled.station.PIN and cfg['transfer']==transfer.PIN,
          'changed original review or optical models')
    plan = transfer.inventory()
    proof = HOME/transfer.ID
    report = read(proof/'summary.json')
    check(cfg['projection']==sha(proof/'summary.json') and plan==read(proof/'start.json')
          and report['passed'] and report['identical']==report['verified']==31 and report['stopped']
          and not report['authority'] and not report['qualification'] and report['arrivals']==30
          and report['lock']==sha(proof/'lock.json') and report['scores']==sha(proof/'scores.json')
          and read(proof/'lock.json')==dict(start=sha(proof/'start.json'),
                                           predictions=sha(transfer.OUT/'predictions.json')),
          'changed projected sweep')
    sources = batch['acquisition_sources']
    sources.update(plan['sources'])
    files = [SPEC,Path(__file__),Path(transfer.__file__),Path(prior.__file__),Path(pooled.__file__)]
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


def visit(trial,records=None):
    # Read the existing simulator adapter timers after returning. No additional physical calls.
    clock = trial.w.timing
    start = len(clock.get(MOTION,()))
    try:
        return VISIT(trial,records)
    finally:
        key = 'pair' if records is not None else 'second'
        if key in trial.data:
            trial.data[key]['ecm_seconds'] = clock.get(MOTION,[])[start:]


def worker(port,jobs):
    check(station.AFTER.optical is optical and optical is pooled.prior,'unexpected camera worker')
    with (patch.multiple(prior,OUT=OUT,LUA=LUA),patch.object(station,'visit',visit),
          patch.object(optical,'channel',pooled.channel)):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA):
        return prior.seal()


def predict(exp,pin):
    check(grade.surface.audit.optical is optical,'unexpected replay path')
    with patch.object(optical,'channel',pooled.channel):
        prior.predict(exp,pin)


def timing(record,role):
    base = station.timing(record,role)
    commands = record['ecm_seconds']
    main = base['main_ms']
    check(len(commands)==2 and all(type(t) is float and math.isfinite(t) and 0.<1000.*t<=main[key]
                                   for t,key in zip(commands,('outbound','returning'),strict=True)),
          'unbound ECM timing')
    sample = sum(g['sample']['ns'] for g in record['guards'])*1.e-6
    station_ms = sum(row['total_ns'] for row in base['station_reads'])*1.e-6
    movement = main['outbound']+main['returning']
    rest = base['wall']-movement-station_ms-sample-main['expose']-main['detail_read']
    check(sample<=main['sample'] and rest>=0.,'overlapping station accounting')
    return dict(base,ecm_seconds=commands,account_ms=dict(controller=1000.*sum(commands),
                movement_other=movement-1000.*sum(commands),station=station_ms,monitor=sample,
                exposure=main['expose'],narrow=main['detail_read'],other=rest))


def statistics(scores,baseline):
    stats = prior.statistics(scores,baseline)
    before = clocks(read(BASE/'audit/scores.json'))
    current = clocks(scores)
    valid = stats['station']['verified'] and current['visits']==before['visits']==stats['matched']==8
    stats['station']['previous_wall_ms'] = before['wall']
    rows = [row[k]['timing'] for row in scores.values() for _,k in grade.ROLES if row[k]]
    values = {}
    for t in rows:
        assert_account(t)
        for k,v in t['account_ms'].items():
            values.setdefault(k,[]).append(v)
    return dict(stats,account_ms={k:grade.describe(v) for k,v in values.items()},
                windows=dict(current=current,control=before,matched=valid,
                delta_ms=current['wall']['median']-before['wall']['median'] if valid else None))


def assert_account(t):
    parts = t['account_ms']
    main = t['main_ms']
    check(set(parts)=={'controller','movement_other','station','monitor','exposure','narrow','other'}
          and all(math.isfinite(v) and v>=0. for v in parts.values())
          and abs(sum(parts.values())-t['wall'])<1.e-6 and parts['exposure']==main['expose']
          and parts['narrow']==main['detail_read'] and 0.<parts['monitor']<=main['sample']
          and parts['station']==sum(row['total_ns'] for row in t['station_reads'])*1.e-6
          and abs(parts['controller']+parts['movement_other']-main['outbound']-main['returning'])<1.e-6
          and parts['controller']==1000.*sum(t['ecm_seconds']) and len(t['ecm_seconds'])==2
          and all(0.<1000.*v<=main[k] for v,k in zip(t['ecm_seconds'],('outbound','returning'),strict=True)),
          'different timing partition')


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
        with patch.multiple(grade,timing=timing,statistics=statistics):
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
