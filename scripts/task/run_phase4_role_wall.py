"""Use the dual-sided entry depth estimator on live near images in the registered closed-only route."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import run_phase4_role_sync as previous
from run_phase4_role_sync import (ROOT,HOME,DATA,SLOTS,ROLES,check,read,sha,emit,registry,pilot,live,
                                  old,order,camera,Calibrated,expected,CAL,REPLAY,audit,review)
import phase4_wall_fit_replay as proof
from phase4_wall_fit_replay import fit

ID = 'phase4_role_wall_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'f3ab425ccf7d3cdc537c2300858569086631ffb4ea8f68be44ecd87281bf9f3d'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'observer'
HISTORY = HOME/previous.ID
PAIR = HOME/proof.ID


def registration():
    batch = previous.registration()
    cfg = read(SPEC)
    baseline = read(HISTORY/'observer/guard_summary.json')
    measure = read(PAIR/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149880
          and all(cfg[k]==v for k,v in batch['sweep'].items() if k not in ('id','seed_base'))
          and batch==read(HISTORY/'registration.json') and baseline['pairs']==baseline['faster']==34
          and baseline['observation']==sha(HISTORY/'observer/summary.json')
          and baseline['guards']==sha(HISTORY/'observer/guards.json') and not baseline['passed']
          and cfg['sync']==sha(HISTORY/'observer/guard_summary.json')
          and cfg['wall']==sha(PAIR/'summary.json') and measure['passed']
          and measure['scores']==sha(PAIR/'scores.json') and measure['lock']==sha(PAIR/'lock.json')
          and read(PAIR/'lock.json')['predictions']==sha(proof.OUT/'predictions.json')
          and read(PAIR/'lock.json')['start']==sha(PAIR/'start.json')
          and measure['matched']==measure['current']['within']==70 and proof.design()==read(PAIR/'start.json'),
          'different wall fit or trial')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    files = [PAIR/(k+'.json') for k in ('start','lock','scores','summary')]
    check(all(sha(p)==sha(proof.OUT/p.name) for p in files),'changed optical proof')
    files += [HISTORY/'observer'/(k+'.json') for k in ('summary','guards','guard_summary')]
    sources = batch['acquisition_sources']
    sources.update(read(PAIR/'start.json')['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files+[SPEC,Path(__file__)]})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed observer sources')
    batch.update(stage=ID,sweep=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def route(packet):
    if not packet.get('bound'):
        return packet
    control = packet['control']
    refined = packet['estimate']
    quality = packet['quality']
    if control.get('state')=='near':
        if (not refined or not quality or not refined.get('observed') or refined.get('state')!='near'
                or control.get('jaw')!='closed' or refined.get('jaw')!='closed' or not control.get('observed')):
            return fit.work.unknown(packet['digest'])
        result = dict(refined,wall_control=control,wall_quality=quality)
    else:
        check(refined is None and quality is None,'ambiguous sensor output')
        result = control
    check('digest' not in result and 'bound' not in result,'unverified payload')
    return dict(result,digest=packet['digest'],bound=True)


class Reader:
    def __init__(self,camera):
        self.camera = camera

    def reset(self):
        self.camera.reset()

    def read(self,arrays):
        start = perf_counter_ns()
        call = self.camera.read(arrays)
        output = route(call['result'])
        ms = (perf_counter_ns()-start)*1.e-6
        return dict(result=output,ms=ms,late=call['late'] or ms>200.)


@contextmanager
def channel(constants):
    with fit.channel(constants) as reader:
        yield Reader(reader)


def worker(port,jobs):
    with patch.object(previous,'SPEC',SPEC),patch.object(old,'eye',sys.modules[__name__]):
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
        with patch.object(audit.work,'eye',sys.modules[__name__]):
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
