"""One mechanical remeasurement at the opening boundary. Offline fixture only."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase4_load_screen as prior
from run_phase4_load_screen import ROOT,base,check,pilot,pairs,speed,ARMS
from run_phase4_plain_pairs import sensor,cut,joint

SPEC = ROOT/'config/task/phase4_open_refresh_v1.json'
STOP = ROOT/'validation/task/phase4_narrow_development_v1/stop.json'


def refresh(original,opened,v):
    check(all(np.shape(x)==(3,) and np.isfinite(x).all() for x in (original,opened,v))
          and abs(np.linalg.norm(v)-1)<1e-7,'invalid fixture state')
    drift = opened-original
    gap = float(np.linalg.norm(drift))
    check(gap<.00005,'stale at opening')
    start = original-.002*v
    proposed = original+drift*min(1.,.0000125/max(gap,1e-15))
    delta = proposed-start
    goal = start+delta*min(1.,.002/np.linalg.norm(delta))
    step = float(np.linalg.norm(goal-start))
    adjust = float(np.linalg.norm(goal-original))
    check(step<=.002+1e-12 and (goal-start)@v>0 and adjust<=.0000125+1e-12
          and np.linalg.norm(goal-opened)<=gap+1e-12,'refresh envelope')
    return goal,dict(original=original.tolist(),opened=opened.tolist(),corrected=goal.tolist(),
                     drift_um=gap*1e6,step_mm=step*1000,adjust_um=adjust*1e6)


def registration(build,height):
    plan = prior.registration(build,height)
    spec = base.load(SPEC)
    check(spec['stop']==base.sha256(STOP) and not base.load(STOP)['complete']
          and spec['preload_um']==[183,191] and spec['n']==8,'unregistered fixture')
    plan.update(stage=spec['id'],open_refresh=spec,loading_template=plan.pop('loads'))
    for k,job in enumerate(plan['probes'].values()):
        job.update(seed=spec['seed_base']+k,actual_um=dict(zip(ARMS,spec['preload_um'],strict=True)))
    for file in (Path(__file__),SPEC,STOP,Path(cut.base.__file__)):
        plan['acquisition_sources'][file.relative_to(ROOT).as_posix()] = base.sha256(file)
    return plan


class Trial(prior.LoadTrial):
    def handoff(self, data):
        w, p, r = self.w, self.port, self.r
        check(len(r['load_commands'])==3 and min(r['transport_mm'].values())>=.16,'load rejected')
        r['actual_command_um'] = w.args.probe['actual_um']
        self.positions(.2)
        nodes, tcp = zip(*self.raw)
        pin = joint.digest(nodes, tcp, w.u, w.v, 128)
        r.update(preload_sha256=pin, plain=w.audit_plain())
        check(len(self.raw) == 128 and (not r['expected_preload'] or pin == r['expected_preload'])
              and p.ready() and p.safe() and r['plain']['skins'] == [1196, 144], 'unqualified preload')
        rng, spec = np.random.default_rng(w.args.probe['seed']), base.load(pairs.SPEC)
        data.update(mode='mechanical_acquisition', closures=0, authorized=False, q_before_closure=[])
        w.on_step = self.watch
        try:
            self.phase('reference')
            with w.truth.purpose('mechanical_cut_planning'):
                sheet = w.nodes()
            _, z, x = cut.aim(sheet, 3, w.args.model, w.u, w.v, .1)
            self.entry = self.solve(sheet[0, 11:13].mean(0)-.005*w.v, z, x)
            cut.Trial.move(self, self.entry)
            sensor.capture(self, data, 'work', rng, spec)
            p._fixed_view('review')
            sensor.capture(self, data, 'review', rng, spec)
            for k, target in enumerate(self.spec['targets']):
                self.phase('approach')
                p._fixed_view('work')
                offset = w.args.probe['offset_mm'] if k == 3 else self.spec['aim_before_diagonal_mm']
                with w.truth.purpose('mechanical_cut_planning'):
                    sheet = w.nodes()
                aim, z, x = cut.aim(sheet, target, w.args.model, w.u, w.v, offset)
                start = self.solve(aim-.001*self.spec['max_advance_mm'][k]*w.v, z, x)
                cut.Trial.move(self, start)
                end = self.solve(aim, z, x)
                self.scissors(True)
                if k==2:
                    check(target==7 and len(self.raw)==463 and self.spec['max_advance_mm'][k]==2.,
                          'refresh outside registered window')
                    with w.truth.purpose('mechanical_cut_planning'):
                        opened, _, _ = cut.aim(w.nodes(),target,w.args.model,w.u,w.v,offset)
                    aim, record = refresh(aim,opened,w.v)
                    r['refresh'] = record
                    end = self.solve(aim,z,x)
                cut.Trial.move(self, end, closed=False)
                with w.truth.purpose('mechanical_cut_planning'):
                    fresh = w.nodes()
                current, _, _ = cut.aim(fresh, target, w.args.model, w.u, w.v, offset)
                check(np.linalg.norm(aim-current) < .00005, 'stale mechanical target')
                r['room_mm'].append(cut.check_sweep(w, fresh, target, aim))
                sensor.capture(self, data, 'work', rng, spec)
                data['q_before_closure'].append(p.q().tolist())
                self.scissors(False)
                data['closures'] = p.closures
                cut.Trial.move(self, start)
                cut.Trial.move(self, self.entry)
                self.phase('review_'+str(target))
                self.parked()
                p._fixed_view('review')
                w.steps(5)
                check(self.tick == 30, 'incomplete review window')
                self.sample('hold_'+str(k+1), True, target if k < 3 else None)
                sensor.capture(self, data, 'review', rng, spec)
            check(p.closures == 4 and p.safe() and p.closed() and len(data['captures']) == 10,
                  'incomplete acquisition')
            data.update(closed=True, state='HELD_FOR_SCORING')
            self.phase('complete')
        finally:
            w.on_step = None


def worker(port,jobs):
    with patch.object(pairs,'PairTrial',Trial):
        return speed.worker(port,jobs)


if __name__=='__main__':
    p=pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--height',type=Path,required=True)
    a=p.parse_args()
    pilot.collect(a,registration(a.build,a.height),worker)
