"""Current-image approach to 1 mm outside the unmarked sheet. Disabled blades throughout."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

import run_phase4_closed_stage as first
from run_phase4_closed_stage import (ROOT,DATA,HOME,read,sha,emit,check,registry,pilot,cut,pairs,
                                     SLOTS,stage,measured_frame,reach)

import run_phase4_closed_stage_v2 as prior
import phase4_near_sequence as near
import phase4_near_observer as eye

ID = 'phase4_near_stage_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
PIN = 'dee924ce8e329919825c27a8b34345d4ae49dc75bdf670ba8036c70dcbeac7bd'


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    setup = batch['closed_stage']
    old = HOME/prior.ID
    offline = HOME/near.alignment.ID
    result = read(old/'audit/summary.json')
    study = read(offline/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149750 and cfg['n']==4
          and cfg['order']==list(near.ORDER) and cfg['steps']==list(near.STEPS)
          and cfg['previous']==sha(prior.OUT/'lock.json')==sha(old/'lock.json')==result['lock']
          and read(prior.OUT/'lock.json')==prior.seal()
          and cfg['audit']==sha(old/'audit/summary.json') and result['passed']
          and result['audit']==sha(Path(near.alignment.audit.__file__))
          and cfg['alignment']==sha(offline/'summary.json') and study['comparison']['planar']['passed']
          and study['lock']==sha(offline/'lock.json') and read(offline/'lock.json')['prior']==cfg['previous']
          and all(cfg[k]==setup[k] for k in ('slots','camera','bands_m','sensing','fixture','qualification')),
          'unverified near protocol')
    seeds,spans,_,_ = registry.inventory()
    declared = (cfg['seed_base'],cfg['seed_base']+len(SLOTS))
    check(spans.count(declared)==1 and seeds.intersection(range(*declared))=={declared[0]}
          and all(b<=declared[0] or a>=declared[1] for a,b in spans if (a,b)!=declared),
          'overlapping stage seeds')
    batch.update(stage=ID,closed_stage=cfg)
    files = [SPEC,Path(__file__),old/'lock.json',old/'audit/summary.json',offline/'lock.json',
             offline/'summary.json',*[Path(m.__file__) for m in (near,eye,near.alignment,
             near.alignment.frozen,near.alignment.control)]]
    for path in files:
        batch['acquisition_sources'][path.relative_to(ROOT).as_posix()] = sha(path)
    return batch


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
        stream = near.Sequence(model,limits,batch['station'])
        images = {}
        camera = self.reader
        camera.reset()
        rng = np.random.default_rng(seed)
        w.on_step = self.watch
        try:
            self.phase('reference')
            for tag in near.ORDER:
                if tag in ('stage','confirm','verify'):
                    w.steps(1)
                self.sample('visual_'+tag,True,0)
                q = measured_frame(self,stream,camera,rng,cfg,tag,data['observations'],images)
                if tag in near.ORDER[2:]:
                    with w.truth.purpose('scoring'):
                        data['scoring_sidecars'][tag] = dict(stamp=w.sim.getSimulationTime(),
                            tcp=cut.grip.matrix(w,w.cutter+'_tcp').tolist())
                if tag in ('stage','confirm','verify'):
                    check(q is not None and p.closed() and not p.closures,'unexpected motion')
                    if tag=='stage':
                        check(p.ready(),'not ready')
                        self.entry = q.copy()
                    if tag=='verify':
                        check(stream.aligned and np.array_equal(q,self.entry),'unconfirmed park command')
                    cut.Trial.move(self,q)
                else:
                    check(q is None,'unexpected command')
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
        prior.release(self)


def worker(port,jobs):
    with patch.object(first,'Trial',Trial),patch.object(first,'eye',eye):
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
        import phase4_near_stage_audit as audit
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
