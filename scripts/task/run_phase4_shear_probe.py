"""Mechanical preflight of independently measured along-edge retractor displacement."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import phase4_narrow_evaluation as dev
from phase4_narrow_evaluation import ROOT,live,old,codec,read,check,sha,pilot

SPEC = ROOT/'config/task/phase4_shear_probe_v1.json'
SUMMARY = dev.HOME/'summary.json'
ARMS = live.ARMS
clock = live.fixture


def along(pull):
    check(type(pull) is int and 166<=pull<=199,'invalid normal loading')
    return 6 if pull%2 else -6


def displacement(command,pull):
    check(0<=command<=.2+1e-10,'unregistered load')
    return along(pull)*1e-6*max(0.,(command-.05)/.15)


class Trial(live.Trial):
    def target(self,arm,mm):
        v = self.w.v
        pull = self.w.args.probe['actual_um'][arm]
        return super().target(arm,mm)+v*displacement(mm,pull)

    def handoff(self,data):
        self.r['along_um'] = {arm:along(q) for arm,q in self.w.args.probe['actual_um'].items()}
        super().handoff(data)


def worker(port,jobs):
    parent = clock.fixture
    with patch.object(parent.pairs,'PairTrial',Trial),patch.object(parent.sensor,'np',codec.SensorArrays()):
        return parent.speed.worker(port,jobs)


@lru_cache(maxsize=2)
def template(build,height):
    spec,result = read(SPEC),read(SUMMARY)
    check(sha(SUMMARY)==spec['development'] and result['passed'] and result['physical_coverage']
          and result['source']==sha(Path(dev.__file__)) and result['model']==sha(dev.MODEL)
          and result['schedule']==sha(dev.PLAN) and result['predictions']==sha(dev.HOME/'lock.json')
          and result['scoring']==sha(dev.HOME/'audit.json') and not result['qualification'],
          'invalid development result')
    check(spec['n']==32 and len(spec['preload_um'])==4 and spec['along_magnitude_um']==6
          and {(along(a),along(b)) for a,b in spec['preload_um']}=={(x,y) for x in (-6,6) for y in (-6,6)},
          'incomplete shear corners')
    prior = [r for p in (old.second.PARENT,old.second.PLAN,old.PLAN,dev.PLAN) for r in read(p)['jobs']]
    seeds,spans,_,_ = old.dev.inventory()
    low = spec['seed_base']
    check(not set(map(tuple,spec['preload_um']))&{tuple(r['preload_um']) for r in prior}
          and not set(range(low,low+32))&((seeds-{low})|{r['seed'] for r in prior})
          and sum(l<low+32 and h>low for l,h in spans)==1,'reused preflight')
    batch = deepcopy(dev.template(build,height))
    sources = [Path(__file__),SPEC,SUMMARY,dev.PLAN,dev.HOME/'lock.json',dev.HOME/'audit.json',
               ROOT/'scripts/analysis/phase4_shear_check.py']
    batch['acquisition_sources'].update({f.relative_to(ROOT).as_posix():sha(f) for f in sources})
    batch.update(stage=spec['id'],shear_probe=spec)
    return batch


def register(build,height):
    batch = template(build,height)
    return dict(spec=batch['shear_probe'],source=batch['acquisition_sources'],
                mechanical=batch['mechanical_sources'],kernels=[batch[k]['dll_sha256'] for k in ('build','height')])


def family(build,height,i):
    batch = deepcopy(template(build,height))
    spec = batch['shear_probe']
    batch['family'] = i
    for j,(name,job) in enumerate(batch['probes'].items()):
        commands = dict(zip(ARMS,spec['preload_um'][i],strict=True))
        job.update(seed=spec['seed_base']+8*i+j,actual_um=commands,along_um={a:along(x) for a,x in commands.items()})
        check(batch['placements'][name]['offset_mm']==-.0625,'changed grasp')
    return batch


if __name__=='__main__':
    p = pilot.parser()
    for k in ('build','height'):
        p.add_argument('--'+k,type=Path,required=True)
    with patch.multiple(clock,register=register,family=family,worker=worker):
        clock.collect(p.parse_args())
