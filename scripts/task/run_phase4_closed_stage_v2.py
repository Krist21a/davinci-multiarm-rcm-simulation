"""Fresh closed stage development batch. Restore the original zero-contact release checks."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

import run_phase4_closed_stage as first
from run_phase4_closed_stage import (ROOT,DATA,HOME,read,sha,emit,check,registry,pilot,cut,pairs,
                                     SLOTS,stage,measured_frame,reach)

ID = 'phase4_closed_stage_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
PIN = 'f92d1488f623826749e1ca2abd2084446aa6e12e1ecbca96b3a0d6588de3d953'


def registration():
    cfg = read(SPEC)
    batch = first.registration()
    old = batch['closed_stage']
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149740 and cfg['n']==4
          and cfg['previous']==sha(first.OUT/'lock.json') and read(first.OUT/'lock.json')==first.seal()
          and all(cfg[k]==v for k,v in old.items() if k not in ('id','seed_base')),
          'different optics or motion protocol')
    seeds,spans,_,_ = registry.inventory()
    declared = (cfg['seed_base'],cfg['seed_base']+len(SLOTS))
    check(spans.count(declared)==1 and seeds.intersection(range(*declared))=={declared[0]}
          and all(b<=declared[0] or a>=declared[1] for a,b in spans if (a,b)!=declared),
          'overlapping stage seeds')
    batch.update(stage=ID,closed_stage=cfg)
    for p in (SPEC,Path(__file__),ROOT/'scripts/analysis/phase4_closed_stage_audit.py'):
        batch['acquisition_sources'][p.relative_to(ROOT).as_posix()] = sha(p)
    return batch


def release(trial):
    """Active support ends only after the guarded, closed return. Zero contact is mandatory thereafter."""
    p = trial.port
    check(p.ready() and p.closed() and not p.closures and p.safe(),'unsafe before release')
    trial.phase('release')
    trial.aperture(trial.grip['open_rad'])
    for k,f in enumerate((None,.75,.5,.25,0.)):
        if f is not None:
            trial.edges_pose(f)
        if f==0.:
            trial.w.steps(10)
        edges = trial.sample('release_'+str(k),False,0)
        check(p.ready() and p.closed() and not p.closures and np.array_equal(edges,trial.initial),
              'damage or movement during release')
    trial.phase('complete')


class Trial(pairs.joint.JointTrial):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        batch = read(w.args.out.parent/'registration.json')
        cfg = batch['closed_stage']
        pin = pairs.joint.digest(*zip(*self.raw),w.u,w.v,128)
        r.update(preload_sha256=pin,plain=w.audit_plain())
        check(pin==r['expected_preload'] and len(self.raw)==128 and p.ready() and p.safe()
              and not p.closures and r['plain']['skins']==[1196,144]
              and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['axis_spheres']==0,
              'unverified P1 loading')
        seed = cfg['seed_base']+SLOTS.index(w.args.challenge)
        data.update(mode='visual_closed_entry',authorized=False,closures=0,seed=seed,observations={},
                    confirmed=False,returned=False)
        model,limits,_ = reach.constants()
        check(np.allclose(limits,p.limits(),atol=1.e-7,rtol=0.),'unexpected joint limits')
        stream = stage.Sequence(model,limits,batch['station'])
        images = {}
        camera = self.reader
        camera.reset()
        rng = np.random.default_rng(seed)
        w.on_step = self.watch
        try:
            self.phase('reference')
            for tag in stage.ORDER:
                if tag in ('stage','confirm'):
                    w.steps(1)
                self.sample('visual_'+tag,True,0)
                q = measured_frame(self,stream,camera,rng,cfg,tag,data['observations'],images)
                if tag=='stage':
                    check(q is not None and p.ready() and not p.closures,'unexpected staging')
                    self.entry = q.copy()
                    cut.Trial.move(self,q)
                else:
                    check(q is None,'unexpected motion')
                if tag in ('arrival','confirm'):
                    with w.truth.purpose('scoring'):
                        data['scoring_sidecars'][tag] = dict(stamp=w.sim.getSimulationTime(),
                            tcp=cut.grip.matrix(w,w.cutter+'_tcp').tolist())
            check(stream.confirmed and not p.closures and p.closed(),'unconfirmed arrival')
            data['confirmed'] = True
            self.phase('ready')
            cut.Trial.move(self,p.ready_q)
            check(p.ready() and p.safe() and np.array_equal(self.initial,self.sample('ready',True,0)),
                  'failed guarded return')
            data['returned'] = True
        finally:
            w.on_step = None
            data.update(closures=p.closures,closed=p.closed(),ready=p.ready())
            # No disk or label read on the path from the current photograph to the joint command.
            for tag,(rgb,z,valid) in images.items():
                path = w.args.out/(tag+'.npz')
                with path.open('xb') as f:
                    np.savez_compressed(f,rgb=rgb,depth=z,valid=valid)
                data['captures'][tag] = dict(sha256=sha(path),stamp=data['observations'][tag]['stamp'])
            R,t = w.camera()
            data['station_audit'] = dict(cam_R=R.tolist(),cam_t=t.tolist())
        release(self)


def worker(port,jobs):
    with patch.object(first,'Trial',Trial):
        return first.worker(port,jobs)


def seal():
    with patch.object(first,'OUT',OUT):
        return first.seal()


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--score')
    args = parser.parse_args()
    if args.score:
        import phase4_closed_stage_audit as audit
        check(args.out.resolve()==OUT,'wrong batch')
        audit.score(sys.modules[__name__],args.score)
        raise SystemExit(0)
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE
          and not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>4<<30,
          'use a fresh F drive and one dedicated process')
    registered = registration()
    if args.check:
        print('verified',ID,registered['module'],flush=True)
    else:
        pilot.collect(args,registered,worker)
        check(read(OUT/'registration.json')==registration(),'changed setup')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
