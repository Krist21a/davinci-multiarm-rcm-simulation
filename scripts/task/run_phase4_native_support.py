"""Capture native support-reference pairs in a temporarily staged closed P1 fixture."""
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import run_phase4_triplet as previous
from run_phase4_triplet import ROOT, DATA, base, check, pairs, sensor, pilot

ID = 'phase4_native_support_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
OUT, STAGE = DATA/ID, DATA/(ID+'_stage')
CONTROL = ROOT/'validation/task'/previous.ID
SLOTS = previous.NAMES[::2]
PLAN = ['loaded_ready','loaded_entrance','entrance_work_ref','support']
cut = pairs.cut


def registration():
    batch = previous.registration()
    cfg = base.load(SPEC)
    prior = base.load(CONTROL/'summary.json')
    check(cfg['id']==ID and cfg['slots']==SLOTS and cfg['shots']==PLAN and cfg['seed_base']==4149720
          and cfg['native']==[1280,960,70] and cfg['detail']==batch['acquisition']['views']['work']
          and cfg['camera']==[3,0,.08] and cfg['prior']==base.sha256(CONTROL/'summary.json')
          and prior['identical']==8 and prior['scores']==base.sha256(CONTROL/'scores.json'),
          'changed support pilot')
    for key in ('cases','probes','placements','offsets'):
        batch[key] = {name:batch[key][name] for name in SLOTS}
    batch['joint']['preload_sha256'] = {
        name:base.load(previous.PRIOR/name/'result.json')['preload_sha256'] for name in SLOTS}
    del batch['triplet']
    batch.update(stage=ID,native_support=cfg)
    for p in (SPEC,Path(__file__),CONTROL/'summary.json',CONTROL/'scores.json',Path(pairs.screen.__file__)):
        batch['acquisition_sources'][p.relative_to(ROOT).as_posix()] = base.sha256(p)
    return batch


class NativeSupport(pairs.joint.JointTrial):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        cfg = base.load(SPEC)
        spec = base.load(pairs.SPEC)
        pin = pairs.joint.digest(*zip(*self.raw),w.u,w.v,128)
        r.update(preload_sha256=pin,plain=w.audit_plain())
        check(pin==r['expected_preload'] and len(self.raw)==128 and p.ready() and p.safe()
              and r['plain']['skins']==[1196,144] and w.far==.3 and spec['sigma_m']==.0005
              and np.allclose(self.plan['views']['ecm_work'],cfg['camera'],atol=1.e-7,rtol=0.),
              'changed preload or pose')
        seed = cfg['seed_base']+SLOTS.index(w.args.challenge)
        rng = np.random.default_rng(seed)
        data.update(mode='no_scissor_support',authorized=False,closures=0,seed=seed,stops={})

        def stop(tag,detail=False):
            check(PLAN[len(data['stops'])]==tag and p.closed() and not p.closures and p.safe()
                  and w.audit_plain()==r['plain'],'non-passive or changed camera')
            self.sample(tag,True,0)
            stamp,q = w.sim.getSimulationTime(),p.q().copy()
            row = data['stops'][tag] = dict(stamp=stamp,steps=len(self.raw))
            for lens in (['native','detail'] if detail else ['native']):
                views = dict(spec['views'],work=cfg[lens])
                row[lens] = sensor.capture(self,data,'work',rng,dict(spec,views=views))
            check(stamp==w.sim.getSimulationTime() and np.array_equal(p.q(),q) and p.safe()
                  and p.closed() and not p.closures,'changed ready state')

        w.on_step = self.watch
        try:
            self.phase('reference')
            stop('loaded_ready',True)
            with w.truth.purpose('mechanical_cut_planning'):
                sheet = w.nodes()
            _,z,x = cut.aim(sheet,3,w.args.model,w.u,w.v,.1)
            self.entry = self.solve(sheet[0,11:13].mean(0)-.005*w.v,z,x)
            cut.Trial.move(self,self.entry)
            stop('loaded_entrance')
            w.steps(1)
            stop('entrance_work_ref',True)
            w.steps(1)
            stop('support')
            self.phase('ready')
            cut.Trial.move(self,p.ready_q)
            self.final = self.sample('ready',True,0)
            check(p.ready() and p.safe() and p.closed() and not p.closures
                  and np.array_equal(self.initial,self.final),'nonpassive return')
            data.update(ready=True,closed=True)
        finally:
            w.on_step = None
        self.phase('release')
        self.aperture(self.grip['open_rad'])
        for k,f in enumerate((None,.75,.5,.25,0.)):
            if f is not None:
                self.edges_pose(f)
            if f==0.:
                w.steps(10)
            edges = self.sample('release_'+str(k),False,0)
            check(p.ready() and np.array_equal(edges,self.initial),'damage during release')
        self.phase('complete')


def worker(port,jobs):
    with patch.object(pairs.plain,'PlainWorld',pairs.screen.UncutWorld),patch.object(pairs,'PairTrial',NativeSupport):
        return pairs.worker(port,jobs)


if __name__=='__main__':
    args = pilot.parser().parse_args()
    check(args.out.resolve()==OUT.resolve() and args.stage_dir.resolve()==STAGE.resolve()
          and not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>(4<<30),
          'use a fresh F drive directory')
    pilot.collect(args,registration(),worker)
