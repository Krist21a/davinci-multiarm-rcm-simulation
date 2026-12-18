"""Record passive intermediate WORK frames without changing the fixture or granting motion."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from time import perf_counter_ns
from unittest.mock import patch

import run_phase4_relax_probe_v7 as previous
from run_phase4_relax_probe_v7 import check,live

s = live.s
BUDGET = 8
PASSIVE = 5


def waypoint(trial,instant):
    """Read the settled shutter at this existing actuator tick, with the shears locked."""
    w,d = trial.w,trial.data
    observed = d['waypoints']
    n = len(observed)+1
    tag = 'waypoint_'+str(n)
    check(n<=PASSIVE and w.next_arm==0 and instant==trial.snapshot() and instant.epoch==n
          and instant.tick==353+12*n and w.epoch==6*n and w.receiver.sequence==19+n
          and tag not in d and tag not in trial.open_images,'unbound passive frame')
    start = perf_counter_ns()
    pose = s.arms(w)
    with ThreadPoolExecutor(max_workers=1) as pool:
        draw = s.first.host.Draw(pool,trial.park_rng,'work')
        raw,shot = w.receiver.capture(w.cam,instant.stamp,'work')
        a,z,valid,pending = s.first.host.convert(pool,raw,draw)
        rgb,digest = pending.result()
        arrays = s.first.host.packet.packet('work',(rgb,z,valid))
        check(a.result()[0] is rgb and all(not x.flags.writeable for x in arrays),'mutable passive data')
    after = trial.snapshot()
    check(after==instant and s.arms(w)==pose and w.receiver.sequence==20+n
          and shot['serial']==20+n and shot['stamp']==instant.stamp
          and digest==s.live.source.sensor.optics.fingerprint(arrays),'changed passive shutter')
    trial.open_images[tag] = arrays
    d[tag] = dict(stamp=instant.stamp,steps=instant.tick,before=asdict(instant),after=asdict(after),
                  arms=pose,shutter=shot,lens=w.receiver.session,digest=digest,consumed=False,
                  capture_ms=(perf_counter_ns()-start)*1.e-6)
    observed.append(tag)
    print('passive waypoint',n,instant.tick,flush=True)


class Ramp(live.Ramp):
    def _pair(self,step,instant):
        end = super()._pair(step,instant)
        if step<0.:
            check(step==-.0003 and all(v['accepted'] and v['readback'] and v['end']==end.tick
                  for v in self.events[-2:]),'missing waypoint readback')
            waypoint(self.trial,end)
        return end


class Trial(previous.Trial):
    def challenge(self):
        check('waypoints' not in self.data,'duplicate waypoint session')
        self.data['waypoints'] = []
        with patch.object(live,'Ramp',Ramp):
            return super().challenge()

    def measure_recovery(self,i,policy):
        # Keep the original consecutive serial on the actual shutter and recovery record.
        n = len(self.data['waypoints'])
        check(n in (0,PASSIVE) and 0<=i<BUDGET-n,'camera budget exhausted')
        answer = super().measure_recovery(i+n,policy)
        check(i+n+1<BUDGET or answer['transition']!='RECOVER_TENSION','no view after active step')
        return answer
