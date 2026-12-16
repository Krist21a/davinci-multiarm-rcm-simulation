"""Fresh same-tick mechanical readbacks for closed WORK and the two observation roles."""
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import run_phase4_role_borrowed as previous
from run_phase4_role_borrowed import (ROOT,HOME,DATA,ROLES,SLOTS,check,sha,read,emit,pilot,registry,live,
                                     first,old,order,camera,Calibrated,expected,CAL,REPLAY,audit)
import phase4_guard_recovery as recovery
import phase4_work_monitor as monitor
import phase4_role_sync as review

ID = 'phase4_role_sync_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'observer'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'b610934449b61e886f154f2a24d323bf4d9818044a128b8aeca7161e8c860d93'
PROOF = HOME/'phase4_guard_work_v1'
PRIOR = HOME/previous.ID


def registration():
    cfg = read(SPEC)
    batch = previous.registration()
    prior = read(PRIOR/'observer/summary.json')
    proof = read(PROOF/'source_check/proof.json')
    paired = read(PROOF/'verified/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149870
          and all(cfg[k]==v for k,v in batch['sweep'].items() if k not in ('id','seed_base'))
          and cfg['borrowed']==sha(PRIOR/'observer/summary.json')
          and prior['scores']==sha(PRIOR/'observer/scores.json') and not prior['work_ok']
          and prior['motion']==sha(PRIOR/'audit/summary.json') and prior['lock']==sha(PRIOR/'observer/lock.json')
          and read(PRIOR/'audit/summary.json')['lock']==sha(PRIOR/'lock.json')
          and read(PRIOR/'registration.json')==batch,'wrong closed control')
    check(cfg['proof']==sha(PROOF/'source_check/proof.json') and cfg['paired']==sha(PROOF/'verified/summary.json')
          and paired['comparison']['passed'] and paired['comparison']['same_pixels']==18
          and paired['scores']==sha(PROOF/'verified/scores.json')
          and proof['scene']==sha(recovery.SCENE)==recovery.SCENE_PIN
          and proof['controllers']==recovery.reconstruct(proof['prefix'])
          and monitor.snapshot.LUA==recovery.SNAP and monitor.plain is first.pairs.plain
          and first.pairs.screen is first.interface.base.UNCUT,'wrong monitor or controller')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    files = [PRIOR/k for k in ('registration.json','lock.json','observer/lock.json','observer/scores.json',
                                'observer/summary.json','audit/summary.json')]
    check(all(sha(previous.OUT/p.relative_to(PRIOR))==sha(p) for p in files),'changed preceding report')
    files += [SPEC,Path(__file__),Path(review.__file__),Path(monitor.__file__),Path(monitor.snapshot.__file__),
              monitor.snapshot.LUA,Path(recovery.__file__),PROOF/'source_check/proof.json',
              PROOF/'verified/summary.json',PROOF/'verified/scores.json']
    sources = batch['acquisition_sources']
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed sources')
    batch.update(stage=ID,sweep=cfg,controllers=proof['controllers'],
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


class World(monitor.Synchronous,first.pairs.screen.UncutWorld):
    """Synchronous reads are opt-in. Physical step callbacks keep their original transport."""


def sample(w,original,packed):
    start = perf_counter_ns()
    sim = w.sim
    stamp = sim.getSimulationTime()
    check(w.active is None and not w.monitor_steps and w.truth.strict,'monitor active outside a check')
    calls,inputs = [],[]
    query = w.call

    def record(name,*args):
        begin = perf_counter_ns()
        value = query(name,*args)
        calls.append([name,perf_counter_ns()-begin])
        if name!='phase4Snapshot':
            check(not args,'unexpected query')
            inputs.append((name,value))
        return value

    with patch.object(w,'call',record):
        accepted = w.synchronous(original) if packed else original()
    check(accepted is True and w.sim is sim and w.active is None and sim.getSimulationTime()==stamp,
          'veto or stale snapshot')
    digest = monitor.fingerprint(inputs)
    check([key for key,_ in calls]==review.queries(packed),'changed sensor queries')
    return dict(stamp=stamp,calls=calls,digest=digest,ns=perf_counter_ns()-start)


def gate(w,original,results,reference=None):
    snapshot = sample(w,original,True)
    results.append(snapshot)
    if reference is not None:
        check(len(results)==1 and snapshot['stamp']==reference['stamp'] and snapshot['digest']==reference['digest'],
              'inconsistent same-tick safety inputs')
    return True


def measured(trial,stream,reader,rng,settings,tag,records,images):
    w,p = trial.w,trial.port
    original = p.safe
    check(tag not in trial.guards and w.active is None,'duplicate stop')
    event = trial.guards[tag] = dict(visits=[],work=[])
    if tag in ROLES:
        with patch.object(p,'safe',lambda:gate(w,original,event['visits'])):
            live.visit(trial,tag)
    live.check_camera(w.camera(),expected(tag))
    # The extra ordinary control has no exposure or command. The actual timed veto reads everything afresh.
    event['ordinary'] = sample(w,original,False)
    with patch.object(p,'safe',lambda:gate(w,original,event['work'],event['ordinary'])):
        return live.measure(trial,stream,reader,rng,settings,tag,records,images)


class Trial(live.Trial):
    def handoff(self,data):
        self.guards = data['guard_records'] = {}
        return super().handoff(data)


def worker(port,jobs):
    with (patch.object(previous,'SPEC',SPEC),patch.object(first.pairs.screen,'UncutWorld',World),
          patch.multiple(live,Trial=Trial,measured=measured)):
        return previous.worker(port,jobs)


def seal():
    with patch.object(previous,'OUT',OUT):
        return previous.seal()


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    if args.predict or args.score:
        audit.run(sys.modules[__name__],args.predict or args.score,args.score is not None)
        if args.score:
            review.score(sys.modules[__name__],args.score)
        raise SystemExit(0)
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        print('verified',ID,len(batch['acquisition_sources']),flush=True)
    else:
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed setup')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
