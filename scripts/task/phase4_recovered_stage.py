"""Terminal, non-actuating optical comparison after the two original restart confirmations."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase4_dual_confirmation_v2 as active
import phase4_stage_views as fixture
import phase4_hold_adjacent as adjacent
import phase4_recovered_observer as observer
from phase4_support_resume import s,first,chain,check,visual,timeline,World as RecoveryWorld

START = 515
TIMES = (515,521,527)
BRANCHES = fixture.ORDERS
SIGNS = fixture.SIGNS


def crossing(name,index):
    check(name in BRANCHES and type(index) is int and index in range(7),'invalid stage command')
    return [v*fixture.STEP*index for v in SIGNS[BRANCHES.index(name)]]


class World(RecoveryWorld):
    """Ordinary support recovery until the controller is stopped. Then only a fixed test path."""
    testing = False
    update = 0
    fixture_command = None

    @property
    def pending(self):
        return self.next_arm

    @pending.setter
    def pending(self,value):
        self.next_arm = value

    def support(self,arm,q,instant):
        if not self.testing:
            return super().support(arm,q,instant)
        return fixture.World.support(self,arm,q,instant)

    def steps(self,n):
        if not self.testing:
            return super().steps(n)
        check(self.locked and self.next_arm==2 and n==2 and self.update<6
              and self.fixture_command is not None,'incomplete perturbation')
        super().steps(n)
        check(self.next_arm==0,'unacknowledged pair')
        self.update += 1
        self.fixture_command = None


def origin_frames(data,frames):
    key = data['recovery']['observed'][-1]
    names = (('second_park',active.key(0)),(key,data['dual_evidence'][key]['wide']))
    out = {}
    for label,(hi,lo),tick in zip(('park','restart'),names,(353,484),strict=True):
        wide = data[lo].get('instant',data[lo])
        check(data[hi]['steps']==tick==wide.get('tick',wide.get('steps'))
              and data[hi]['stamp']==wide['stamp'] and data[lo]['paired_digest']==data[hi]['digest'],
              'different observation clocks')
        out[label] = (frames[hi],frames[lo])
    return out


CAPTURE = fixture.wide.capture


def read_wide(sim,h,pair,stamp,seed,i):
    return CAPTURE(sim,h,pair,stamp,seed,22+i)


class Trial(active.Trial):
    def handoff(self,data):
        data.update(cycles={},released=False)
        try:
            s.prior.Trial.handoff(self,data)
        except s.paired.fsm.Stop as exc:
            raise ValueError(str(exc)) from exc
        check(data['closed'] and not data['ready'] and not data['returned'] and not data['released']
              and data['closures']==2 and data['fixture']['complete'] and self.w.locked
              and self.open_interlock.veto.phase=='stopped','incomplete locked endpoint')
        data.update(mode=fixture.base.MODE,state='RECOVERED_STAGE_FIXTURE_CLOSED')

    def close_once(self):
        s.tracked.Trial.close_once(self)
        w,d = self.w,self.data
        self.phase('second_review')
        d['measured_progress'] = self.current_work()
        with patch.dict(first.host.packet.VIEWS,s.core.entry.camera.VIEWS):
            s.visit(self,d['measured_progress'],2)
            try:
                visual.control.validate(d['pair']['wide'],True)
                check(d['pair']['wide']['sampling']['calls']==1
                      and d['adjustment']['proposal']['choice']['registration']['mode']==visual.stage.METHOD
                      and len(d['follow']['proof']['second_surface'])==2,'unexpected trajectory')
                check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
                      and self.open_interlock.veto.phase=='advance','changed checkpoint')
                w.locked = True
                self.restore_support()
                with timeline(d):
                    self.restart()
                    w.locked = False
                    # The trial ends before evaluating or reserving any third cut.
                    fixture.Trial.stroke(self,2)
                    self.calibrate()
            finally:
                self.open_interlock.veto.phase = 'stopped'
                w.locked = True

    def observe_chain(self,n,i,model):
        check(n==2 and i in (0,1,2),'past terminal observation')
        if i!=2:
            return super().observe_chain(n,i,model)
        w,d,p = self.w,self.data,self.port
        cycle = d['cycles']['2']
        state = self.ensure(2,31,2,2)
        tag = fixture.HD[0]
        check(len(self.raw)==START and len(cycle['hold'])==2 and state==cycle['actions'][-1]['after']
              and tag not in d and tag not in self.open_images and 'reserve' not in cycle
              and all(e['timing']['functional'] for e in cycle['hold'].values()),'changed precondition')
        stamp = w.sim.getSimulationTime()
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,stamp,'work')
            a,z,valid,pending = first.host.convert(pool,raw,draw)
            rgb,digest = pending.result()
            pixels = first.host.packet.packet('work',(rgb,z,valid))
            check(a.result()[0] is rgb and all(not v.flags.writeable for v in pixels)
                  and digest==s.live.source.sensor.optics.fingerprint(pixels)
                  and self.ensure(2,31,3,2)==state and stamp==w.sim.getSimulationTime(),'unbound exposure')
        self.open_images[tag] = pixels
        # Consumed exclusively by the locked fixture, never by a motion decision.
        d[tag] = dict(stamp=stamp,q=p.q().tolist(),jaws=p.grip().tolist(),steps=START,shutter=shutter,
                      digest=digest,lens=w.receiver.session,consumed=True,passive=True)
        self.sample('visual_'+tag,True)

    def calibrate(self):
        group = self.batch['binding']['recovered_stage']['branch']
        sign = SIGNS[BRANCHES.index(group)]
        # Both archived camera seeds receive the same intervention within a block.
        with patch.multiple(fixture,START=START,END=TIMES[-1],TICKS=TIMES,
                            ORDERS=(group,)*4,SIGNS=(sign,)*4):
            check(all(fixture.distances(group,i)==crossing(group,i) for i in range(7)),'incorrect path')
            fixture.Trial.calibrate(self)

    def snapshot(self):
        if self.w.testing:
            return fixture.Trial.snapshot(self)
        return super().snapshot()

    def view_at(self,i):
        with patch.object(fixture,'wide',SimpleNamespace(capture=read_wide)):
            fixture.Trial.view_at(self,i)
        d = self.data
        hd,wide = fixture.HD[i],fixture.WIDE[i]
        before = self.snapshot()
        pose = s.arms(self.w)
        t = perf_counter_ns()
        initial = d['observations']['arrival']['call']['result']
        current = self.open_images[hd],self.open_images[wide]
        origins = origin_frames(d,self.open_images)
        _,shot = adjacent.PRIMARY(self.ask_hold,None,current[0])
        report = observer.measure(active.read_pair,initial,d['hold']['arrival']['reply'],
            self.loaded_work,origins,current,shot['reply'],self.batch['binding']['dual_confirmation']['radii'])
        check(self.snapshot()==before and s.arms(self.w)==pose and not report['authority']
              and report['pairs']['park']['images'][-2:]==[d[hd]['digest'],d[wide]['digest']]
              and self.open_interlock.veto.phase=='stopped','changed during optical comparison')
        d.setdefault('stationary',{})[hd] = dict(report,direct=shot['reply'],ids=shot['ids'],
            tick=before.tick,ms=(perf_counter_ns()-t)*1.e-6)
        print('stationary pair',hd,before.tick,flush=True)
