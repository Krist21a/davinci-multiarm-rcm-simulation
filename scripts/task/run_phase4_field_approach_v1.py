"""Registered camera-guided closed transfer at the second return in a simulated task."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_recheck_v2 as previous
import phase4_field_approach as transfer
import phase4_field_native as isolated
import phase4_field_recheck as task
import phase4_masked_arrival as candidate
import phase4_field_pairs as paired
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_field_step_lazy as live

ID = 'phase4_field_approach_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '46aa45eae0dce8ecfc7e41da26b7736955d655c5c1ed4effd0affc14edbd5666'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg = read(SPEC)
    old = HOME/previous.ID
    base = old/'field'
    summary = read(base/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and
          cfg['previous']==sha(base/'summary.json') and sha(base/'scores.json')==summary['scores']
          and sha(base/'lock.json')==summary['lock'] and sha(old/'lock.json')==summary['physical']
          and summary['verified']==4 and summary['extra']==3 and summary['off_axis']==0
          and cfg['noise_family']==transfer.NOISE==354 and cfg['primary']=='anchored'
          and cfg['authority']=='one_closed_approach_only' and not cfg['qualification'],'changed design')
    batch = previous.registration()
    check(batch==read(old/'registration.json') and sha256(live.script()).hexdigest()==batch['shutter']
          and batch['closed_stage']['seed_base']==4241232,'changed controls')
    sources = batch['acquisition_sources']
    files = [SPEC,Path(__file__),base/'summary.json',old/'lock.json',Path(transfer.__file__),
             Path(transfer.axis.__file__),Path(transfer.support.__file__),Path(transfer.scene.__file__)]
    for tag,name in (('temporal','phase4_field_temporal_v1'),('direction','phase4_field_direction_v1'),
                     ('archive','phase4_field_direction_archive_v1')):
        folder = HOME/name
        item = read(folder/'summary.json')
        check(sha(folder/'summary.json')==cfg[tag] and sha(folder/'scores.json')==item['scores']
              and sha(folder/'lock.json')==item['lock'] and sha(folder/'start.json')==read(folder/'lock.json')['start']
              and not item['authority'] and not item['qualification'],'changed sealed study')
        if tag=='direction':
            choice = item['results']['native']['anchored']
            check(choice['verified']==[SLOTS[i] for i in (0,1,3)] and not choice['false_plan']
                  and item['parent']==cfg['temporal'],'no candidate')
        elif tag=='archive':
            records = item['results']['anchored']
            check(item['parent']==cfg['direction'] and len(records['verified'])==46 and
                  len(records['refused'])==5 and not records['false_plan'],'missing transfer study')
        for k,h in read(folder/'start.json')['inputs'].items():
            check(sources.setdefault(k,h)==h,'conflicting reader')
        files.append(folder/'summary.json')
    for f in files:
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'changed acquisition')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed population')
    return batch


def check_selection():
    root = previous.OUT
    files = read(root/'lock.json')
    check(sha(root/'lock.json')==read(HOME/previous.ID/'field/summary.json')['physical'],'different parent')
    station = read(root/'registration.json')['station']
    study = read(HOME/'phase4_field_direction_v1/scores.json')['rows']
    for n in SLOTS:
        f = root/n/'run.json'
        check(sha(f)==files[n+'/run.json'],'changed prior trial')
        d = read(f)
        result = transfer.select(d['recheck'],d['third'],d['observations']['settled'],station,
                                 *first.reach.constants()[:2])
        old = study[n]['native']['candidates']['anchored']
        check(old['eligible']==(result['selected'] is not None) and
              (not old['eligible'] or result['candidates']['anchored']==old),'different orientation')
    print('paired rules reproduced',len(SLOTS),flush=True)


def worker(port,jobs):
    check(candidate.pool.prior is optical,'unexpected arrival reader')
    with (patch.object(paired,'Trial',transfer.Trial),patch.object(live,'World',transfer.World),
          patch.object(candidate.pool,'channel',candidate.channel)):
        return paired.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.port==24780 and args.host=='127.0.0.1' and args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_field_approach_audit as audit
        exp = sys.modules[__name__]
        if args.predict:
            with patch.object(candidate.pool,'channel',candidate.channel):
                audit.predict(exp,args.predict)
        else:
            audit.score(exp,args.score)
        return
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        previous.nested_probe()
        check_selection()
        with patch.multiple(RESIDENT,ID=ID,script=live.script,install=live.install):
            RESIDENT.installation(args,batch)
    else:
        dest = DATA/(ID+'_install')
        proof = read(dest/'check.json')
        check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
              and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
              'unverified installation')
        pilot.collect(args,batch,worker)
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
