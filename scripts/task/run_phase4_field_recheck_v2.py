"""Two time-separated observations after a single guarded optical correction."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from unittest.mock import patch

import run_phase4_field_recheck_v1 as rejected
import phase4_field_native as isolated
import run_phase4_field_pairs_v2 as previous
import phase4_field_recheck as task
import phase4_masked_arrival as candidate
import phase4_field_pairs as paired
from run_phase4_second_approach import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,camera,entry,receipt,post_receipt,clocks,statistics,RESIDENT,timing,grade,CLOCKS,parent)
import phase4_field_step_lazy as live

ID = 'phase4_field_recheck_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '737cb8a08f453828e087b5ceb18ee9dec44660d6d49d5e0412550a9659e3ad2e'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
MODE = live.MODE


def registration():
    cfg,prior = read(SPEC),read(rejected.SPEC)
    old = HOME/rejected.ID
    summary = read(old/'field/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['inherit']==rejected.ID
          and all(cfg[k]==v for k,v in prior.items() if k not in ('id','inherit'))
          and cfg['rejection']==sha(old/'field/summary.json')
          and summary['scores']==sha(old/'field/scores.json')
          and summary['lock']==sha(old/'field/lock.json') and summary['physical']==sha(old/'lock.json')
          and summary['verified']==summary['extra']==0 and not summary['authority']
          and any(x=='invalid WORK packet' for x in summary['refused'].values()),
          'unverified transport failure')
    batch = rejected.registration()
    check(batch==read(old/'registration.json') and sha256(live.script()).hexdigest()==batch['shutter']
          and isolated.SOURCE==Path(task.eyes.work.__file__),'changed parent or native reader')
    sources = batch['acquisition_sources']
    for f in (SPEC,Path(__file__),Path(isolated.__file__),isolated.SOURCE,
              old/'field/summary.json',old/'field/scores.json',old/'lock.json'):
        check(sources.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'changed source')
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID),
                 binding=dict(batch['binding'],id=ID,field_protocol=cfg))
    check(list(live.conditions(batch))==list(SLOTS),'changed population')
    return batch


def nested_probe():
    """Exercise the actual nested worker on the paired reference, without scoring geometry."""
    import phase4_field_pair_vision as archive
    from phase4_field_recheck_audit import instant
    files = read(previous.OUT/'lock.json')
    check(sha(previous.OUT/'lock.json')==read(HOME/previous.ID/'field/summary.json')['physical'],
          'changed optical reference')
    work = task.eyes.work
    initial = work.SHAPE,work.__file__
    constants = first.archive.constants()
    with patch.object(archive,'trial',previous),candidate.channel(constants) as resident:
        context = work.SHAPE,work.__file__
        check(context[0]==task.eyes.window.SHAPE and context[1]==candidate.__file__,
              'window not resident')
        with work.channel(*constants) as legacy,isolated.native().channel(*constants) as full:
            check(legacy.buffer[0].shape==resident.buffer[0].shape==(*context[0],3)
                  and full.buffer[0].shape==(*task.eyes.window.FULL,3),'different transport')
            for n in SLOTS:
                f = previous.OUT/n/'run.json'
                check(sha(f)==files[n+'/run.json'],'changed receipt')
                d = read(f)
                key = task.KEYS[0]
                arrays = archive.image(n,key,'native',files)
                wide = d['field']['measurements'][2]['result']
                try:
                    task.sample(legacy,arrays,wide)
                except ValueError as exc:
                    check(str(exc)=='invalid WORK packet','unexpected diagnostic')
                else:
                    raise ValueError('did not reproduce window conflict')
                sample = task.sample(full,arrays,wide)
                at = instant(d[key])
                row = task.record(at,2,d[key+'_native'],d[key]['before'],d['second_park']['q'],
                                  d['second_park']['jaws'],sample)
                check(row['digest']==d[key+'_native']['digest'] and
                      (work.SHAPE,work.__file__)==context,'lost independent native reading')
        check((work.SHAPE,work.__file__)==context,'changed resident after full channel')
    check((work.SHAPE,work.__file__)==initial,'changed WORK on exit')
    print('nested full WORK verified',len(SLOTS),flush=True)


def worker(port,jobs):
    check(candidate.pool.prior is optical,'unexpected arrival reader')
    with patch.object(paired,'Trial',isolated.Trial),patch.object(candidate.pool,'channel',candidate.channel):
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
        nested_probe()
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
