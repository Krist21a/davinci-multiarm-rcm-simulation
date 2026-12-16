"""Account for all paired optical and monitor work on a separate markerless development stream."""
from pathlib import Path
import math
import shutil
import sys
from unittest.mock import patch

import run_phase4_joint_review as prior
import phase4_numeric_ranges as ranges
from run_phase4_joint_review import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,World,Reader,MODE,CLOCKS,grade,camera,entry,script,receipt,post_receipt,clocks,predict)

ID = 'phase4_guard_cost_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'd2cb8f2fef68723facd2e50a8dd79ae87e53ba7b26b1d3b855763715c3379f94'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/prior.ID
GROUP = HOME/'phase4_ecm_groups_v2/summary.json'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4
          and cfg['seed_base']==4241000,'changed registration')
    explicit = ranges.check_registration(SPEC)
    quarantine = ranges.quarantine()
    batch = prior.registration()
    check(read(BASE/'registration.json')==batch and cfg['prior_review']==sha(BASE/'audit/summary.json')
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base'))
          and sha(GROUP)==cfg['group_report'] and read(GROUP)['physical']
          and not read(BASE/'audit/summary.json')['passed'],'changed reference')
    sources = batch['acquisition_sources']
    files = [Path(__file__),SPEC,Path(prior.__file__),Path(ranges.__file__),Path(registry.__file__),
             ranges.HISTORY/'schedule.json',ranges.HISTORY/'stop.json',GROUP]
    for key in ('registration','lock','outcomes','audit/start','audit/lock','audit/scores','audit/summary'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(DATA/p.relative_to(HOME)),'changed sealed record')
        files.append(p)
    for index,slot in enumerate(SLOTS):
        key = slot+'/run.json'
        check(sha(prior.OUT/key)==read(BASE/'lock.json')[key] and
              read(prior.OUT/key)['seed']==quarantine['occupied'][index],'wrong prior noise record')
    sources.update(explicit)
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed sources')
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 prior_overlap=quarantine,explicit_ranges=explicit)
    return batch


def worker(port,jobs):
    with patch.multiple(prior,OUT=OUT,LUA=LUA):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA):
        return prior.seal()


def costs(base,guards):
    prior.assert_account(base)
    parts = base['account_ms'].copy()
    check(len(guards)==len(base['station_reads']) and len(guards) in (5,6),'incomplete monitor')
    calls = [g['sample']['calls'] for g in guards]
    check(all([k for k,v in seq]==['phase4Snapshot','getRCMStats','tissueStats','tissueNodes',
                                   'tissueConstraints','tissueConstraints']
              and all(type(v) is int and v>=0 for k,v in seq)
              and sum(v for k,v in seq)<=g['sample']['ns']
              for g,seq in zip(guards,calls,strict=True)),'invalid monitor timers')
    parts['snapshot'] = sum(r[0][1] for r in calls)*1.e-6
    parts['rcm'] = sum(r[1][1] for r in calls)*1.e-6
    parts['monitor_reads'] = sum(t for r in calls for k,t in r[2:])*1.e-6
    parts['monitor_rest'] = parts.pop('monitor')-parts['snapshot']-parts['rcm']-parts['monitor_reads']
    parts['render'] = base['render_ms']
    parts['other_exposure'] = parts.pop('exposure')-parts['render']
    check(all(math.isfinite(v) and v>=0. for v in parts.values())
          and abs(sum(parts.values())-base['wall'])<1.e-6,'inconsistent owner clock')
    return parts


def timing(record,role):
    base = prior.timing(record,role)
    return dict(base,detail_ms=costs(base,record['guards']))


def statistics(scores,baseline):
    with patch.object(prior,'BASE',BASE):
        stats = prior.statistics(scores,baseline)
    trips = [slot[key]['timing'] for slot in scores.values() for role,key in grade.ROLES if slot[key]]
    series = {}
    for t in trips:
        for k,v in t['detail_ms'].items():
            series.setdefault(k,[]).append(v)
    return dict(stats,detail_ms={k:grade.describe(v) for k,v in series.items()})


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
