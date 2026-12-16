"""Four P1 first-stroke trials with constant-pitch wide and narrow sensor windows."""
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

import run_phase4_station_packet as prior
from run_phase4_station_packet import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,
    bind,sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,World,Reader,MODE,CLOCKS,grade)
import verify_phase4_wide_window_camera as build
import phase4_wide_window_replay as wide
import phase4_narrow_datum_replay as narrow
from verify_phase4_wide_window_camera import window,script

ID = 'phase4_dual_window_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'ddab1228f828d3d752373fd30015fe6f163fa87a5a8980a89f7b6a36a06f67a6'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
BASE = HOME/prior.ID
camera = SimpleNamespace(VIEWS=dict(prior.camera.VIEWS,wide=window.VIEW))
entry = SimpleNamespace(roi=narrow.shared,wall=prior.entry.wall)
CHANNEL = window.channel(wide.ORIGINAL)


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    control = read(BASE/'audit/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149984
          and cfg['station_source']==prior.PIN and cfg['station_report']==sha(BASE/'audit/summary.json')
          and batch==read(BASE/'registration.json') and control['pipeline']['station']['verified']
          and control['verified_bites']==4 and not control['passed']
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base','views','build'))
          and cfg['views']=={k:list(v) for k,v in camera.VIEWS.items()}
          and control['lock']==sha(BASE/'audit/lock.json') and control['scores']==sha(BASE/'audit/scores.json')
          and control['physical']==sha(BASE/'lock.json'),'changed control')
    window.verify_camera(*cfg['views']['wide'])
    binary = build.verify(cfg['build'])
    files = [SPEC,Path(__file__),Path(prior.__file__),Path(build.__file__)]
    for key in ('registration','lock','outcomes','audit/start','audit/lock','audit/scores','audit/summary'):
        file = BASE/(key+'.json')
        check(sha(file)==sha(DATA/file.relative_to(HOME)),'changed reference packet')
        files.append(file)
    sources = batch['acquisition_sources']
    for name in ('start.json','summary.json'):
        file = HOME/wide.ID/'build'/name
        check(sha(file)==sha(build.BUILD/name),'changed build')
        files.append(file)
    sources.update(read(build.BUILD/'start.json')['sources'])
    for study,expected,count in ((wide,cfg['wide_replay'],378),(narrow,cfg['shared_replay'],195)):
        folder = HOME/study.ID
        summary = read(folder/'summary.json')
        plan = read(folder/'start.json')
        check(sha(folder/'summary.json')==expected and summary['passed'] and summary['matched']==count
              and not summary['authority'] and not summary['qualification']
              and summary['lock']==sha(folder/'lock.json') and summary['scores']==sha(folder/'scores.json')
              and read(folder/'lock.json')==dict(start=sha(folder/'start.json'),
                                                predictions=sha(study.OUT/'predictions.json')),
              'unverified window replay')
        for name in ('start','lock','scores','summary'):
            file = folder/(name+'.json')
            check(sha(file)==sha(study.OUT/file.name),'unbound study')
            files.append(file)
        sources.update(plan['sources'])
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]),
                 module=binary,shutter=sha256(script()).hexdigest())
    return batch


def receipt(*args):
    with patch.object(prior.entry,'camera',camera):
        prior.receipt(*args)


def post_receipt(*args):
    with patch.object(prior.AFTER,'camera',camera):
        prior.post_receipt(*args)


def worker(port,jobs):
    # Change sensor transport and the within-frame narrow fit only for this disposable instance.
    with (patch.multiple(prior,OUT=OUT,LUA=LUA),
          patch.multiple(prior.AFTER,script=script,camera=camera),
          patch.multiple(prior.entry,camera=camera,roi=narrow.shared),
          patch.multiple(prior.entry.build,BUILD=build.BUILD,SIZES=build.SIZES),
          patch.dict(sensor.ADAPTER.run.__globals__,channel=CHANNEL)):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA),patch.object(prior.AFTER,'script',script):
        return prior.seal()


def predict(exp,pin):
    with patch.dict(sensor.ADAPTER.run.__globals__,channel=CHANNEL):
        return prior.predict(exp,pin)


def clocks(scores):
    rows = [r[k]['timing'] for r in scores.values() for _,k in grade.ROLES if r[k]]
    return dict(visits=len(rows),wall=grade.describe([t['wall'] for t in rows]),
                movement=grade.describe([t['main_ms']['outbound']+t['main_ms']['returning'] for t in rows]),
                acquisition=grade.describe([t['main_ms']['expose'] for t in rows]),
                narrow_read=grade.describe([t['main_ms']['detail_read'] for t in rows]),
                render_motion=grade.describe([t['render_and_motion_ms'] for t in rows]),
                render_motion_late=sum(t['render_and_motion_ms']>200. for t in rows),
                render={k:grade.describe([t['shutter_ms'][k]['render'] for t in rows]) for k in KINDS})


def statistics(scores,baseline):
    stats = prior.statistics(scores,baseline)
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
        with patch.multiple(grade,timing=prior.timing,statistics=statistics):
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
