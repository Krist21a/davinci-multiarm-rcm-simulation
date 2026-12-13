"""Four fixed mechanical contrasts. Vary traction physically after the original probe."""
from pathlib import Path
from unittest.mock import patch

import run_phase4_height_replay as speed
from run_phase4_height_replay import ROOT,base,check,pairs,pilot

SPEC = ROOT/'config/task/phase4_load_screen_v1.json'
PRIOR = ROOT/'validation/task/phase4_dim_film_v1/contrast.json'
PROOF = speed.PROOF/'live.json'
ARMS = tuple(pairs.cut.SIDES)


def offset(mm,total_um):
    """Change in pull, metres, for the three post-probe loading steps."""
    check(0 <= mm <= .2+1e-10 and type(total_um) is int and 165<=total_um<=199,'unsupported pull')
    return (total_um-200)*1e-6*max(0.,(mm-.05)/.15)


def registration(build,height):
    plan = speed.registration(build,height)
    spec = base.load(SPEC)
    check(base.sha256(PRIOR)==spec['prior'] and base.load(PRIOR)['matched']
          and base.sha256(PROOF)=='94c3a47b7236bbaf476dd3a76c858cad482317d71483184fc38a95ceca35f360'
          and base.load(PROOF)['exact'] and ARMS==('psm1','psm3')
          and spec['bands_m']==plan['acquisition']['bands_m']
          and len(spec['preload_um'])==4 and spec['n']==8,'unregistered inputs')
    original = pairs.registration()
    for key in ('cases','probes','placements','offsets'):
        plan[key] = original[key]
    plan.update(stage=spec['id'],loads=spec)
    plan['joint']['preload_sha256'] = {n:None for n in plan['probes']}
    for i,job in enumerate(plan['probes'].values()):
        job.update(seed=spec['seed_base']+i,actual_um=dict(zip(ARMS,spec['preload_um'][i//2],strict=True)))
    for f in (SPEC,PRIOR,PROOF,Path(__file__),ROOT/'scripts/task/bilateral_adaptive_trial.py',
              ROOT/'scripts/task/run_bilateral_transfer_v1.py',ROOT/'scripts/task/run_bilateral_tension_v1.py'):
        plan['acquisition_sources'][f.relative_to(ROOT).as_posix()] = base.sha256(f)
    return plan


class LoadTrial(pairs.PairTrial):
    def target(self,arm,mm):
        total = self.w.args.probe['actual_um'][arm]
        return super().target(arm,mm)-offset(mm,total)*pairs.cut.SIDES[arm]*self.w.u

    def edges_pose(self,fraction,pull=0.):
        if pull<=.00005:
            return super().edges_pose(fraction,pull)
        check(self.r['mode']=='fixed' and self.r['phase']=='preload' and fraction==1.
              and self.r['pull_m']==.0002,'non-fixed load')
        w = self.w
        for arm in ARMS:
            pairs.cut.grip.pose(w,arm,self.target(arm,pull*1000),self.axis[arm],self.normal)
        w.steps(2)
        self.positions(pull*1000)
        self.r.setdefault('load_commands',[]).append({
            arm:1e6*(pull+offset(pull*1000,w.args.probe['actual_um'][arm])) for arm in ARMS})

    def handoff(self,data):
        check(len(self.r['load_commands'])==3 and min(self.r['transport_mm'].values())>=.16,
              'load or transfer rejected')
        self.r['actual_command_um'] = self.w.args.probe['actual_um']
        self.positions(.2)
        super().handoff(data)


def worker(port,jobs):
    with patch.object(pairs,'PairTrial',LoadTrial):
        return speed.worker(port,jobs)


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--height',type=Path,required=True)
    a = p.parse_args()
    pilot.collect(a,registration(a.build,a.height),worker)
