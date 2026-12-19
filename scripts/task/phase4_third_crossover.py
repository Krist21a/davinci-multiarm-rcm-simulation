"""Two passive full-field exposures at an accepted third park. No command interface."""
from time import perf_counter_ns

import numpy as np

import phase4_third_fixture as fixture
from phase4_third_fixture import s,check
import phase4_full_packet as field
from phase4_full_packet import camera

ORDERS = fixture.ORDERS[::-1]
KEYS = tuple(fixture.KEY+'_wide_'+str(i) for i in range(2))
ANCHORS = ('third_park',fixture.KEY)


def install(sim,cam,script_handle):
    handles = fixture.lens.install(sim,cam,script_handle)
    field.check_render(sim,handles['wide'])
    return handles


def proof(sim,h,cam):
    return dict(sensor=cam,target=h,parent=sim.getObjectParent(h),stamp=sim.getSimulationTime(),
        explicit=sim.getExplicitHandling(h),layer=sim.getObjectInt32Param(h,sim.objintparam_visibility_layer),
        size=list(sim.getVisionSensorRes(h)),angle=sim.getObjectFloatParam(h,sim.visionfloatparam_perspective_angle),
        near=sim.getObjectFloatParam(h,sim.visionfloatparam_near_clipping),
        far=sim.getObjectFloatParam(h,sim.visionfloatparam_far_clipping),
        head=list(sim.getObjectMatrix(cam,-1)),matrix=list(sim.getObjectMatrix(h,-1)))


def validate(p,pair,stamp):
    check(p['sensor']==pair['sensor']==p['parent'] and p['target']==pair['render_targets']['wide']
          and p['sensor']!=p['target'] and p['stamp']==stamp and p['explicit']==1 and p['layer']==0
          and field.base.matches((*p['size'],p['angle']),field.FIELD)
          and abs(p['near']-.002)<1.e-7 and abs(p['far']-.30)<1.e-7,'changed full-field camera')
    m = np.asarray(p['head'],float).reshape(3,4)
    check(np.isfinite(m).all() and np.allclose(m.ravel(),p['matrix'],rtol=0.,atol=1.e-12)
          and np.linalg.det(m[:,:3])>0. and np.allclose(m[:,:3].T@m[:,:3],np.eye(3),rtol=0.,atol=1.e-7),
          'not co-located')


def capture(sim,h,pair,stamp,seed,i):
    lens = {}
    entropy = [seed,fixture.START,i]
    with field.full(sim,h,lens),field.format_wide():
        p = proof(sim,h,pair['sensor'])
        validate(p,pair,stamp)
        start = perf_counter_ns()
        status = sim.handleVisionSensor(h)
        count = status[0] if isinstance(status,(tuple,list)) else status
        rgb,size = sim.getVisionSensorImg(h)
        depth,shape = sim.getVisionSensorDepth(h,1)
        check(type(count) in (int,float) and count>=0 and tuple(size)==tuple(shape)==camera.SIZE and
              camera.packet.VIEWS['wide']==field.NATIVE and camera.packet.SIGMA==.0005 and
              camera.packet.FAR==.30,'different wide transport')
        rng = np.random.default_rng(np.random.SeedSequence(entropy,spawn_key=(70,)))
        frames = camera.packet.packet('wide',camera.packet.sensor_arrays('wide',bytes(rgb),bytes(depth),rng))
        for array in frames:
            array.flags.writeable = False
        digest = camera.optics.fingerprint(frames)
        clock = camera.assess(True,(perf_counter_ns()-start)*1.e-6)
        after = proof(sim,h,pair['sensor'])
        check(after==p,'unstable wide surface')
    return frames,dict(before=p,after=after,entropy=entropy,serial=i,digest=digest,clock=clock,lens=lens)


class Trial(fixture.Trial):
    def observe_fixture(self,i):
        w,d = self.w,self.data
        pair = d['fourth']
        tick = (fixture.START,fixture.END)[i]
        hd,key = ANCHORS[i],KEYS[i]
        h = w.receiver.targets['wide']

        def stationary():
            if i==0:
                check(self.ensure(3,0,0,0)==pair['guards'][-1]['arms'] and
                      not w.locked and self.open_interlock.veto.phase=='advance','unverified third park')
            else:
                check(self.snapshot().tick==tick and d['fixture']['complete'],'incomplete final pose')
            check(pair['accepted'] and pair['token']==[3,29] and w.receiver.sequence==28 and
                  w.receiver.count==8 and not w.receiver.failed and w.truth.strict and not w.markers and
                  w.cam==pair['sensor'] and w.update==6*i and not w.pending and w.fixture_command is None
                  and len(self.raw)==tick==d[hd]['steps'] and d[hd]['stamp']==w.sim.getSimulationTime()
                  and h==pair['render_targets']['wide'],'unbound full-field exposure')
            return s.arms(w)

        check([k for k in KEYS if k in d or k in self.open_images]==list(KEYS[:i]),'wrong shutter order')
        arms = stationary()
        frames,row = capture(w.sim,h,pair,d[hd]['stamp'],d['seed'],i)
        check(stationary()==arms and (not i or row['digest']!=d[KEYS[0]]['digest']),'changed or stale')
        self.open_images[key] = frames
        d[key] = dict(row,steps=tick,stamp=d[hd]['stamp'],anchor=hd,paired=d[hd]['digest'],closures=3)

    def calibrate(self):
        self.observe_fixture(0)
        super().calibrate()
        self.observe_fixture(1)
