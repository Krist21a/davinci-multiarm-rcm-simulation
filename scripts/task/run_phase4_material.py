"""Change native material colour only. Never modify a camera pixel."""
from pathlib import Path
from unittest.mock import patch

import run_phase4_height_replay as speed
import run_phase4_tilt_transfer as wide
from run_phase4_height_replay import ROOT,base,check,plain,snap,pilot

SPEC = ROOT/'config/task/phase4_material_v1.json'
PRIOR = ROOT/'validation/task/phase4_film_pairs_v1/summary.json'
GATE = speed.PROOF/'live.json'


def shade(source):
    # Identical for every point of each physical surface at every instant.
    result = plain.replace(source,'T.colors={spec.color or {0.86,0.42,0.48}}',
                          'assert(not spec.color);T.colors={{78/255,47/255,50/255}}')
    return plain.replace(result,'T.colors[2]={0.62,0.24,0.29}','T.colors[2]={56/255,27/255,30/255}')


def registration(build,height):
    plan = speed.registration(build,height)
    cfg = base.load(SPEC)
    check(cfg['previous']==base.sha256(PRIOR) and not base.load(PRIOR)['passed']
          and cfg['kernel']==base.sha256(GATE) and base.load(GATE)['exact']
          and cfg['rgb']==[78,47,50] and cfg['rim']==[56,27,30],'unregistered surface')
    plan.update(stage=cfg['id'],transfer_optics=cfg)
    for i,job in enumerate(plan['probes'].values()):
        job['paired_wide_seed']=4142000+10*i
    for f in (Path(__file__),SPEC,PRIOR,GATE,Path(wide.station.__file__),Path(wide.station.stereo.__file__),
              ROOT/'scripts/learn/phase4_material_check.py'):
        plan['acquisition_sources'][f.relative_to(ROOT).as_posix()]=base.sha256(f)
    return plan


def worker(port,jobs):
    native = plain.stage
    primary = snap.pairs.sensor.capture
    def stage(code,kind):
        return shade(native(code,kind))
    def capture(trial,log,role,rng,cfg):
        key = primary(trial,log,role,rng,cfg)
        if role=='review':
            w = trial.w
            views = log.setdefault('wide',[])
            seed = w.args.probe['paired_wide_seed']+len(views)
            meta = wide.station.snap(trial,trial.plan['views']['ecm_review'],seed,
                                     w.args.out/(key+'_wide.npz'))
            check(w.sim.getSimulationTime()==log['captures'][key]['stamp'] and trial.port.safe()
                  and trial.port.closed(),'unstable shutter')
            views.append(dict(key=key,views=[meta]))
        return key
    with patch.object(plain,'stage',stage),patch.object(snap.pairs.sensor,'capture',capture):
        return speed.worker(port,jobs)


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--height',type=Path,required=True)
    a = p.parse_args()
    pilot.collect(a,registration(a.build,a.height),worker)
