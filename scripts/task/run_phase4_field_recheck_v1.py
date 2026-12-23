"""Two time-separated observations after a single guarded optical correction."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_pairs_v2 as previous
import phase4_field_recheck as task
import phase4_masked_arrival as candidate
import phase4_field_pairs as paired
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_field_step_lazy as live

ID = 'phase4_field_recheck_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '2882d20897eec93b7af548798bd4bb5fd9961a469bfa8a9872b23c9439933e40'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg,prior = read(SPEC),read(previous.SPEC)
    old = HOME/previous.ID
    records = HOME/'phase4_field_restart_v2'
    witness = read(records/'comparison.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==previous.ID and
          all(cfg[k]==v for k,v in prior.items() if k not in ('id','inherit','previous','acquisition'))
          and 'seed_base' not in cfg and cfg['seed_source']==previous.previous.PIN
          and cfg['previous']==sha(old/'field/summary.json')==witness['current']
          and sha(old/'field/scores.json')==read(old/'field/summary.json')['scores']
          and cfg['comparison']==sha(records/'comparison.json') and witness['paired_screen']
          and witness['view']==cfg['vision'] and witness['restart']==cfg['restart']
          and task.LIMIT==357 and task.KEYS==('field_2','field_3'),'changed registered input')
    batch = previous.registration()
    check(batch==read(old/'registration.json') and sha256(live.script()).hexdigest()==batch['shutter']
          and batch['closed_stage']['seed_base']==4241232,'changed baseline')
    sources = batch['acquisition_sources']
    files = [SPEC,Path(__file__),Path(task.__file__),task.WORKER,Path(task.resume.__file__),
             Path(task.eyes.__file__),Path(task.eyes.work.__file__),Path(task.path.__file__),
             Path(task.framing.__file__),ROOT/'scripts/analysis/phase4_field_recheck_audit.py',
             records/'comparison.json',old/'field/summary.json']
    for tag,study in (('vision','phase4_field_pair_vision_v2'),('restart','phase4_field_restart_v2'),
                      ('support','phase4_field_edge_support_v1')):
        folder = HOME/study
        item = read(folder/'summary.json')
        check(sha(folder/'summary.json')==cfg[tag] and item['scores']==sha(folder/'scores.json')
              and item['lock']==sha(folder/'lock.json') and
              sha(folder/'start.json')==read(folder/'lock.json')['start'] and
              not item['authority'] and not item['qualification'],'missing optical study')
        if tag=='vision':
            check(item['results']['native']['screen'],'unverified full aperture')
        if tag=='restart':
            check(all(item['results']['native']['post'][k] for k in SLOTS[:2]),'missing earlier candidate')
        files.append(folder/'summary.json')
    for f in files:
        key = f.relative_to(ROOT).as_posix()
        check(sources.setdefault(key,sha(f))==sha(f),'changed registered code')
    check(all(sha(ROOT/k)==h for k,h in sources.items()),'changed baseline source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed population')
    return batch


def worker(port,jobs):
    check(candidate.pool.prior is optical,'unexpected arrival reader')
    with patch.object(paired,'Trial',task.Trial),patch.object(candidate.pool,'channel',candidate.channel):
        return paired.worker(OUT,LUA,port,jobs)


def seal():
    return live.seal(OUT,LUA)


def run(args):
    check(args.port==24780 and args.host=='127.0.0.1' and args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.predict or args.score:
        import phase4_field_recheck_audit as audit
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
