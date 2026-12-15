"""Observe drift after a longer bilateral hold. No visual actuation or cutting."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase4_work_exposure_v2 as prior
from run_phase4_work_exposure_v2 import camera, ROOT, DATA, SLOTS, KEYS, read, sha
from run_phase4_sag_hold import CUT, LEVELS, check, first, fixture, parent, sweep

base = camera.base
ID = 'phase4_sag_settle_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'e6b95cc8babc84ae5c5c1615928113b31fc5d2ec3cb273bdfc0d2b1c88d70eb6'
HOME = ROOT/'validation/task'/ID
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')


def registration():
    cfg = read(SPEC)
    previous = prior.HOME/'audit/summary.json'
    earlier = read(previous)
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['previous'] == sha(previous)
          and not earlier['passed'] and earlier['matched'] == 18 and earlier['within_200ms'] == 0
          and earlier['paused']['windows']['38']['held'] == 5 and not earlier['online_control']
          and cfg['hold_ticks'] == [38,144,160] and cfg['seed_base'] == 4149550
          and cfg['follow_ticks'] == cfg['approach_ticks'] + cfg['latency_ticks'] == 31,
          'wrong settling trial')
    start,batch = prior.registration()
    check(start == read(prior.HOME/'start.json') and all(start['protocol'][k] == cfg[k]
          for k in ('slots','n','levels_um','dt_s','large_mm','reference','resources','qualification_plan')),
          'unregistered preparation')
    for path in (SPEC,Path(__file__),previous,prior.HOME/'start.json',prior.HOME/'shadow-lock.json',
                 ROOT/'scripts/analysis/phase4_work_exposure.py'):
        start['sources'][path.relative_to(ROOT).as_posix()] = sha(path)
    start['protocol'] = cfg
    return start,batch


class NoiseDraw:
    """One draw inside this shutter. Only the main thread communicates with the simulator."""
    def __init__(self, pool, rng):
        width,height,_ = camera.packet.VIEWS['work']
        self.shape = height,width
        self.used = False
        self.future = pool.submit(rng.standard_normal,self.shape,dtype=np.float32)

    def standard_normal(self, shape, dtype):
        check(not self.used and shape == self.shape and dtype is np.float32,'invalid noise request')
        self.used = True
        return self.future.result()


class OverlappedClock(camera.CameraClock):
    def acquire(self, sensor, rng):
        # The outer interval includes both thread startup and shutdown, including the first frame.
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = NoiseDraw(pool,rng)
            result = super().acquire(sensor,draw)
            check(draw.used,'missing depth noise')
            return result


class Settled(first.Excursion):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        cfg = base.plan()
        slot = w.args.challenge
        nodes,tcp = zip(*self.raw)
        r.update(preload_sha256=parent.joint.digest(nodes,tcp,w.u,w.v,128),plain=w.audit_plain())
        check(len(nodes)==128 and r['preload_sha256']==read(OUT/'start.json')['preloads'][slot]
              and w.args.band is None and p.ready() and p.safe() and r['plain']['skins']==[1196,144]
              and self.pull==.2 and self.cfg['max_step_mm']>=.0125,'invalid initial hold')
        seed = cfg['seed_base']+SLOTS.index(slot)
        rng = np.random.default_rng(seed)
        sensor = read(parent.pairs.SPEC)
        data.update(mode='settling',authorized=False,closures=0,seed=seed,commands=[],stops=[],holds=[])
        with w.truth.purpose('mechanical_cut_planning'):
            sheet = w.nodes()
        center = sheet[0,11:13].mean(0)-.005*w.v
        _,z,x = CUT.aim(sheet,3,w.args.model,w.u,w.v,.10)
        w.on_step = self.watch
        try:
            self.phase('park')
            self.entry = self.solve(center,z,x)
            CUT.Trial.move(self,self.entry)
            self.readback(0)
            previous = 0
            for index,value in enumerate(cfg['levels_um']):
                if index:
                    self.phase('sweep_'+str(index))
                    for d in sweep(previous,value):
                        data['commands'].append(first.paired_step(self,d))
                hold = dict(index=index,down_um=value,begin=len(self.raw))
                data['holds'].append(hold)
                tick = 0
                for when in cfg['hold_ticks']:
                    name = 'entry_'+LEVELS[len(data['stops'])]
                    self.phase(name)
                    w.steps(when-tick)
                    tick = when
                    self.readback(value)
                    self.sample(name,True,0)
                    check(fixture.capacity()>160.,'insufficient unreserved space')
                    key = parent.sensor.capture(self,data,'work',rng,sensor)
                    data['stops'].append(dict(step=len(self.raw)-1,down_um=value,tick=tick,key=key,index=index))
                    print('captured',slot,index,tick,key,flush=True)
                self.phase('follow_'+str(index))
                w.steps(cfg['follow_ticks'])
                self.readback(value)
                hold['end'] = len(self.raw)-1
                check(hold['end']-hold['begin']+1==191,'wrong hold duration')
                previous = value
            check(previous==0 and len(data['commands'])==160 and len(data['stops'])==9,'missing progression')
            self.phase('ready')
            CUT.Trial.move(self,p.ready_q)
            self.final = self.sample('ready',True,0)
            check(p.ready() and p.safe() and p.closed() and not p.closures
                  and np.array_equal(self.initial,self.final),'changed sheet or ready pose')
            data.update(ready=True,closed=True,moves=r['moves'])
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
            check(p.ready() and np.array_equal(edges,self.initial),'damage on release')
        self.phase('complete')


def verify(pin):
    registered = registration()
    with patch.multiple(camera,OUT=OUT,registration=lambda:registered):
        return camera.verify(pin)


def run(args):
    check(fixture.capacity() > 512. and not OUT.exists() and not STAGE.exists(),'capacity or occupied')
    registered = registration()
    with camera.fast.overlap.channel(*camera.entry.archive.constants()) as reader:
        shadow = camera.PassiveCapture(registered[1],reader)
        with (patch.multiple(camera,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,HOME=HOME,
                             CameraClock=OverlappedClock), camera.layout(registered),
              patch.object(base,'Hold',Settled),patch.object(parent.sensor,'capture',shadow)):
            base.run(args)
    lock = verify(sha(OUT/'finish.json'))
    camera.write(OUT/'shadow-lock.json',lock)
    print('shadow lock',sha(OUT/'shadow-lock.json'),flush=True)


if __name__ == '__main__':
    run(base.pilot.parser().parse_args())
