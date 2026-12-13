"""Check an earlier bounded fixture anchor. No visual control or evaluation access."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_narrow_v3 as old
import phase4_stroke_reserve as reserve
from phase4_narrow_v3 import ROOT,fixture,check,sha,read,pilot,codec

SPEC = ROOT/'config/task/phase4_reserve_probe_v1.json'
HISTORY = old.HOME/'reserve.json'
STOP = old.HOME/'stop.json'
CLOCK_FAMILY = fixture.family
ARMS = fixture.ARMS


class Trial(fixture.Trial):
    def solve(self,point,z,x):
        if len(self.raw)==445 and self.port.closures==2:
            check('reserve_start' not in self.r,'repeated third approach')
            v = self.w.v
            first = reserve.measure(self.raw[444][0],v)
            check(np.linalg.norm(point-(first-.002*v))<1e-12,'unexpected third pose')
            point = first-.00190*v
            self.r.update(reserve_start=point.tolist(),proposals=[])
            self.active_target,self.distance = first,0.
        return super().solve(point,z,x)

    def watch(self):
        super().watch()
        k = len(self.raw)
        if k in range(447,474,2):
            v = self.w.v
            first = reserve.measure(self.raw[444][0],v)
            now = reserve.measure(self.raw[-1][0],v)
            self.active_target,self.distance = reserve.adjust(first,self.active_target,now,v,self.distance)
            self.r['proposals'].append(dict(steps=k,goal=self.active_target.tolist()))

    def follow(self,first,opened,v):
        w,p = self.w,self.port
        check(len(self.raw)==463 and p.closures==2 and not self.pending
              and np.array_equal(opened,reserve.measure(self.raw[-1][0],v)),'opening changed')
        q = p.q().copy()
        samples = []
        for i in range(3):
            if i:
                w.steps(5)
            check(len(self.raw)==463+5*i and p.safe() and np.allclose(p.grip(),.5,atol=1e-6,rtol=0)
                  and np.array_equal(q,p.q()),'open hold changed')
            samples.append(dict(steps=len(self.raw),stamp=w.sim.getSimulationTime(),q=q.tolist()))
        check(len(self.r['proposals'])==14,'missing position sample')
        self.pending = True
        return self.active_target,dict(original=first.tolist(),samples=samples,corrected=self.active_target.tolist())


def worker(port,jobs):
    parent = fixture.fixture
    with patch.object(parent.pairs,'PairTrial',Trial),patch.object(parent.sensor,'np',codec.SensorArrays()):
        return parent.speed.worker(port,jobs)


def register(build,height):
    config,report = read(SPEC),read(HISTORY)
    check(config['stop']==sha(STOP) and not read(STOP)['scoring'] and config['replay']==sha(HISTORY)
          and report['timing']==sha(Path(reserve.__file__))
          and report['source']==sha(ROOT/'scripts/analysis/phase4_reserve_replay.py')
          and set(report['results'])=={'train','calibration'} and config['n']==32
          and len(config['preload_um'])==len(config['psm1_along_edge_um'])==4,'changed preflight')
    seeds,spans,_,_ = old.dev.inventory()
    base = config['seed_base']
    check(not set(range(base,base+32))&(seeds-{base}) and sum(l<base+32 and h>base for l,h in spans)==1,
          'seed reuse')
    for source in (old.second.PARENT,old.second.PLAN,old.PLAN):
        check(not {tuple(j['preload_um']) for j in read(source)['jobs']}&set(map(tuple,config['preload_um'])),
              'prior load reuse')
    template = fixture.header(build,height)
    paths = [SPEC,HISTORY,STOP,Path(__file__),Path(old.__file__),Path(reserve.__file__),
             ROOT/'scripts/analysis/phase4_reserve_check.py',old.PROOF/'summary.json',old.PLAN]
    pins = dict(template['acquisition_sources'])
    pins.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(spec=config,mechanical=template['mechanical_sources'],source=pins,
                kernels=[template[k]['dll_sha256'] for k in ('build','height')])


def family(build,height,i):
    reg = register(build,height)
    spec = reg['spec']
    plan = CLOCK_FAMILY(build,height,i)
    plan.update(acquisition_sources=reg['source'],stage=spec['id'],reserve_probe=spec)
    for j,(name,job) in enumerate(plan['probes'].items()):
        job.update(seed=spec['seed_base']+8*i+j,actual_um=dict(zip(ARMS,spec['preload_um'][i],strict=True)))
        plan['placements'][name]['offset_mm'] = round(-.0625+spec['psm1_along_edge_um'][i]/1000,7)
    return plan


if __name__=='__main__':
    p = pilot.parser()
    for key in ('build','height'):
        p.add_argument('--'+key,type=Path,required=True)
    with patch.multiple(fixture,register=register,family=family,worker=worker):
        fixture.collect(p.parse_args())
