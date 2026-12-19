"""Cross every original guide with both right-arm histories, preserving the two-cut stop."""
from functools import partial
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_bank_stress_v1 as parent
from run_phase4_bank_stress_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,
    previous,observer,live,MODE)
import phase4_matched_return as mechanics
import phase4_bank_stress_audit as audit

SPEC = ROOT/'config/task/phase4_return_views_v1.json'
PIN = '7de8b60dbc38a87558c408a36eb52e0d3ab823b58427a4de25f0c57f4ddf1e0a'
IDS = ('phase4_return_views_a_v1','phase4_return_views_b_v1')
ORIGINAL = live.ORDERS
parent_run = parent


def orders(name):
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and tuple(cfg['series'])==IDS and name in IDS and cfg['n']==len(SLOTS)==4
          and cfg['source']==parent.ID and cfg['ticks']==list(live.TICKS)
          and cfg['hd_ticks']==list(live.HD_TICKS) and cfg['step_m']==live.STEP
          and cfg['limit_m']==live.LIMIT and cfg['primary']==live.fusion.PRIMARY
          and cfg['width']==live.fusion.WIDTH and not (cfg['authority'] or cfg['qualification']
          or cfg['independent_trials']),'changed paired design')
    paths = cfg['paths']
    check(set(paths)==set(mechanics.PATHS) and tuple(paths['reversed'])==ORIGINAL[1]
          and all(sorted(pair)==sorted(paths) for pair in zip(*cfg['paired'],strict=True))
          and all(len(a)==4 and a.count('direct')==2 for a in cfg['paired']),'unbalanced series')
    for k,seq in paths.items():
        offsets = mechanics.steps(2,k)[:mechanics.END]
        check(len(seq)==14 and seq==[2*(offsets[j]-offsets[j-1]) for j in range(1,29,2)],
              'changed physical control')
    return tuple(tuple(paths[k]) for k in cfg['paired'][IDS.index(name)])


def registration():
    seq = orders(ID)
    cfg = read(SPEC)
    with patch.object(live,'ORDERS',ORIGINAL):
        batch = parent.registration()
    check(batch==read(HOME/parent.ID/'registration.json') and sha(parent.OUT/'lock.json')==
          sha(HOME/parent.ID/'lock.json')==mechanics.BASE,'different historical exposure')
    paths = [SPEC,Path(__file__),Path(parent.__file__),Path(audit.__file__),Path(mechanics.__file__)]
    for k,key in ((mechanics.ID,'mechanics'),(mechanics.PARENT,'support'),
                  ('phase4_shaft_transfer_v1','calibration')):
        p = HOME/k
        check(sha(p/'summary.json')==cfg[key] and read(p/'summary.json')['scores']==sha(p/'scores.json')
              and sha(DATA/k/'summary.json')==cfg[key],'unverified historical evidence')
        paths.extend([p/'summary.json',p/'start.json'])
    sources = batch['acquisition_sources']
    for f in paths:
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'changed source')
    protocol = dict(cfg,id=ID,orders=[list(v) for v in seq])
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=protocol))
    return batch


def worker(name,port,jobs):
    root = DATA/name
    check(all(job[0].out.parent==root and job[3]['stage_id']==name for job in jobs),'mixed job')
    with patch.object(live,'ORDERS',orders(name)):
        return live.worker(root,root/'combined.lua',port,jobs)


def seal():
    return live.seal(OUT,LUA)


def select(name):
    global ID,OUT,STAGE,LUA,REPORT
    check(name in IDS,'unknown group')
    ID = name
    OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
    LUA,REPORT = OUT/'combined.lua',OUT/'audit'


def run(args):
    select(args.out.name)
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong paths')
    batch = registration()
    if args.predict or args.score:
        check(batch==read(OUT/'registration.json') and read(OUT/'lock.json')==seal(),'different acquisition')
        with patch.object(live,'ORDERS',orders(ID)):
            action = audit.predict if args.predict else audit.score
            action(sys.modules[__name__],args.predict or args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F folders')
    if args.check:
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=live.install):
            RESIDENT.installation(args,batch)
    else:
        dest = DATA/(ID+'_install')
        proof = read(dest/'check.json')
        check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
              and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
              'different installation')
        pilot.collect(args,batch,partial(worker,ID))
        check(read(OUT/'registration.json')==registration(),'changed registration')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    run(parser.parse_args())
