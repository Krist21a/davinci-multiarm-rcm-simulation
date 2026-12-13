"""P1 mechanical probe with three measured anchors and one guarded third advance."""
from copy import copy
from functools import lru_cache
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

import phase4_stroke_clock as timing
import phase4_narrow_v2 as second
from phase4_narrow_v2 import ROOT,fixture,read,sha,put,check,pilot,blind

sys.path.insert(0,str(ROOT/'scripts/data'))
import phase4_camera_archive as codec

SPEC = ROOT/'config/task/phase4_stroke_clock_v1.json'
STOP = second.HOME/'stop.json'
ESTIMATE = second.HOME/'stroke_replay.json'
ARMS = fixture.ARMS


def anchor(g,v):
    return .5*(g[6,11]+g[7,12])-.0001*v


class Trial(fixture.Trial):
    pending = False
    active_target = None

    def watch(self):
        super().watch()
        if 445 <= len(self.raw) <= 478:
            # This check is local to the fixture. No support or endpoint
            # information is transferred to the optical observer.
            v = self.w.v
            target = self.active_target if self.active_target is not None else anchor(self.raw[444][0],v)
            check(np.linalg.norm(target-anchor(self.raw[-1][0],v))<.00005,'stale tracked target')

    def follow(self,first,opened,v):
        w,p = self.w,self.port
        check(len(self.raw)==463 and p.closures==2 and not p.closed()
              and self.active_target is None and not self.pending,'unexpected tracking window')
        q = p.q().copy()
        records = []
        goal = first
        for i in range(3):
            if i:
                w.steps(5)
            check(len(self.raw)==463+5*i and p.safe() and np.allclose(p.grip(),.5,atol=1e-6,rtol=0)
                  and np.array_equal(q,p.q()),'open hold changed')
            with w.truth.purpose('mechanical_cut_planning'):
                point = anchor(w.nodes(),v)
            check(i>0 or np.array_equal(point,opened),'opening measurement changed')
            goal,record = timing.track(first,goal,point,v)
            self.active_target = goal
            record.update(steps=len(self.raw),stamp=w.sim.getSimulationTime(),q=q.tolist())
            records.append(record)
        self.pending = True
        return goal,dict(original=first.tolist(),samples=records,corrected=goal.tolist())

    def handoff(self,data):
        # The original port issues an atomic pose, then waits 15 ticks.
        # Split that dwell only for the designated open forward command.
        w = self.w
        native = w.tool_command
        def command(arm,q,n=15):
            if not self.pending:
                return native(arm,q,n)
            check(arm==w.cutter and n==15 and len(self.raw)==473 and self.port.closures==2
                  and np.allclose(self.port.grip(),.5,atol=1e-6,rtol=0),'wrong advance')
            self.pending = False
            self.r['third_advance'] = dict(before=len(self.raw),q=np.asarray(q).tolist(),ticks=5)
            return native(arm,q,5)
        with patch.object(fixture,'refresh',self.follow),patch.object(w,'tool_command',command):
            super().handoff(data)
        check(len(self.raw)==672 and not self.pending and 'third_advance' in self.r,'timing drift')


def worker(port,jobs):
    with patch.object(fixture.pairs,'PairTrial',Trial),patch.object(fixture.sensor,'np',codec.SensorArrays()):
        return fixture.speed.worker(port,jobs)


@lru_cache(maxsize=2)
def header(build,height):
    spec = read(SPEC)
    result = read(ESTIMATE)
    check(spec['stop']==sha(STOP) and spec['replay']==sha(ESTIMATE)
          and result['all_fresh'] and result['n']==224 and result['timing']==sha(Path(timing.__file__))
          and result['source']==sha(ROOT/'scripts/analysis/phase4_stroke_replay.py')
          and not read(STOP)['complete'] and not read(STOP)['fit'],'unverified mechanical study')
    plan = fixture.registration(build,height)
    check(spec['n']==32 and len(spec['preload_um'])==len(spec['psm1_along_edge_um'])==4
          and len(set(map(tuple,spec['preload_um'])))==4,'bad preflight size')
    old = [j for f in (second.PARENT,second.PLAN) for j in read(f)['jobs']]
    seeds,spans,_,_ = second.dev.inventory()
    current = set(range(spec['seed_base'],spec['seed_base']+spec['n']))
    check(not current & (seeds-{spec['seed_base']}) and not current & {j['seed'] for j in old}
          and spans.count((spec['seed_base'],spec['seed_base']+spec['n']))==1
          and sum(any(a<=k<b for k in current) for a,b in spans)==1
          and not set(map(tuple,spec['preload_um'])) & {tuple(j['preload_um']) for j in old},
          'overlap with earlier controls')
    paths = [SPEC,STOP,ESTIMATE,Path(__file__),Path(timing.__file__),Path(codec.__file__),
             Path(second.__file__),ROOT/'scripts/analysis/phase4_stroke_check.py',
             ROOT/'scripts/task/sim_world.py',Path(pilot.__file__)]
    plan['acquisition_sources'].update(blind.source_pins())
    plan['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    plan.update(stage=spec['id'],clock=spec)
    return plan


def family(build,height,i):
    from copy import deepcopy
    plan = deepcopy(header(build,height))
    spec = plan['clock']
    check(i in range(4),'invalid mechanical probe')
    plan['family'] = i
    for j,(name,job) in enumerate(plan['probes'].items()):
        job.update(seed=spec['seed_base']+8*i+j,actual_um=dict(zip(ARMS,spec['preload_um'][i],strict=True)))
        placement = plan['placements'][name].copy()
        placement['offset_mm'] = round(-.0625+spec['psm1_along_edge_um'][i]/1000,7)
        plan['placements'][name] = placement
    return plan


def register(build,height):
    plan = header(build,height)
    return dict(spec=plan['clock'],mechanical=plan['mechanical_sources'],source=plan['acquisition_sources'],
                kernels=[plan['build']['dll_sha256'],plan['height']['dll_sha256']])


def collect(a):
    check(a.workers==4 and not a.out.exists() and shutil.disk_usage(a.out.parent).free>14e9,'invalid output')
    reg = register(a.build,a.height)
    a.out.mkdir(exist_ok=False)
    put(a.out/'plan.json',reg)
    previous = sha(a.out/'plan.json')
    for i in range(4):
        args = copy(a)
        args.out = a.out/f'family_{i:03d}'
        print('begin mechanical',i,flush=True)
        batch = family(a.build,a.height,i)
        pilot.collect(args,batch,worker)
        states = read(args.out/'outcomes.json')
        complete = states==dict.fromkeys(blind.NAMES,'completed')
        paths = ['registration.json','outcomes.json']+[n+'/'+key for n in blind.NAMES
                 for key in ('protocol.json','result.json','run.json')]
        seal = args.out/'acquired.json'
        put(seal,dict(previous=previous,family=i,complete=complete,files={p:sha(args.out/p) for p in paths}))
        check(complete,'incomplete timing family retained')
        previous = sha(seal)
        print('sealed mechanical',i,previous,flush=True)
    put(a.out/'finish.json',dict(chain=previous,plan=sha(a.out/'plan.json')))


if __name__=='__main__':
    p = pilot.parser()
    for key in ('build','height'):
        p.add_argument('--'+key,type=Path,required=True)
    collect(p.parse_args())
