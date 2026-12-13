"""P1 fixed tilt mechanical transfer, with synchronized active and stereo depth."""
from pathlib import Path
from unittest.mock import patch

import run_phase4_tilt_screen_v2 as tilt
from run_phase4_tilt_screen import ROOT,base,check,pilot,plain,snap,station,EVIDENCE

SPEC = ROOT/'config/task/phase4_tilt_transfer_v1.json'
PRIOR = EVIDENCE/'phase4_tilt_v2/summary.json'


def registration(build):
    reg = tilt.registration(build)
    spec = base.load(SPEC)
    prior = base.load(PRIOR)
    require = [r['angle_deg'] for r in prior['cases'] if r['physical'] and any(r['reference'].values())]
    check(base.sha256(PRIOR)==spec['previous_sha256'] and require==[spec['angle_deg']]
          and [spec['angle_deg'],spec['offset_normal_mm']] in reg['translation']['mounts'],
          'no qualified mount')
    jobs = snap.fast.registration(build)['probes']
    for i,job in enumerate(jobs.values()):
        job.update(angle_deg=spec['angle_deg'],offset_normal_mm=spec['offset_normal_mm'],
                   seed=spec['seed_base']+i*10)
    reg.update(stage=spec['id'],probes=jobs,transfer_optics=spec)
    for f in (Path(__file__),SPEC,PRIOR):
        reg['acquisition_sources'][f.relative_to(ROOT).as_posix()] = base.sha256(f)
    return reg


class Trial(snap.pairs.PairTrial):
    def __init__(self,w,plan,r):
        g = plan['fixture_geometry']
        job = w.args.probe
        check(g==base.load(pilot.base.GEOMETRY),'fixture drift')
        adjusted = tilt.shift(g,job['offset_normal_mm'])
        plan['fixture_geometry'] = tilt.first.tilt(adjusted,job['angle_deg'])
        r['mount'] = plan['fixture_geometry']
        super().__init__(w,plan,r)


def worker(port,jobs):
    check(len(jobs)==1,'dedicated worker')
    primary = snap.pairs.sensor.capture
    def wide(trial, log, role, rng, cfg):
        key = primary(trial,log,role,rng,cfg)
        if role=='review':
            w = trial.w
            views = log.setdefault('wide',[])
            seed = w.args.probe['seed']+1+len(views)
            data = station.snap(trial,trial.plan['views']['ecm_review'],seed,
                                w.args.out/(key+'_wide.npz'))
            check(w.sim.getSimulationTime()==log['captures'][key]['stamp'] and trial.port.safe()
                  and trial.port.closed(),'unstable wide exposure')
            views.append(dict(key=key,views=[data]))
        return key
    with patch.object(snap.pairs.sensor,'capture',wide),patch.object(snap.pairs,'PairTrial',Trial):
        return snap.worker(port,jobs)


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    a = p.parse_args()
    pilot.collect(a,registration(a.build),worker)
