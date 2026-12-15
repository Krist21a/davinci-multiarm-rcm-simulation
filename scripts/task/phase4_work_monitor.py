"""Read the original mechanical interlocks once per stationary callback, never across steps."""
import hashlib
import json
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_snapshot as snapshot
from run_phase4_snapshot import plain,check


class Synchronous:
    """Mixin for the disposable uncut world. No replacement of the physics or command path."""
    active = None
    monitor_steps = False
    snapshots = 0

    def start(self):
        stage = plain.stage
        extra = snapshot.LUA.read_text(encoding='ascii')
        with patch.object(plain,'stage',lambda code,kind:stage(code,kind)+'\n'+extra):
            super().start()

    def call(self,name,*args):
        if self.active is not None:
            if (name,*args) in self.active:
                return self.active[name,*args]
            check(name == 'getRCMStats' and not args,'unregistered call inside monitor')
        return super().call(name,*args)

    def synchronous(self,callback):
        check(self.active is None and self.truth.strict,'monitor outside strict sensing')
        real = self.sim
        stamp = real.getSimulationTime()
        result = []
        def invoke():
            check(self.active is not None and self.sim.getSimulationTime() == stamp,
                  'snapshot from different step')
            result.append(callback())
        snapshot.SnapshotWorld.monitor(self,invoke)
        check(self.sim is real and self.active is None and real.getSimulationTime() == stamp
              and len(result) == 1,'synchronous monitor advanced')
        return result[0]

    def steps(self,n):
        check(self.active is None,'step during readback')
        callback = self.on_step
        if not self.monitor_steps or callback is None:
            return super().steps(n)
        def checked():
            self.synchronous(callback)
            self.snapshots += 1
        with patch.object(self,'on_step',checked):
            return super().steps(n)


def fingerprint(records):
    """Canonicalize only the transport widths. Preserve order, node bits and all other fields."""
    names = [key for key,_ in records]
    check(names == ['getRCMStats','tissueStats','tissueNodes','tissueConstraints','tissueConstraints'],
          'unexpected safety reads')
    digest = hashlib.sha256()
    for key,value in records:
        if key == 'tissueNodes':
            values = np.asarray(value)
            check(values.shape == (1008,) and values.dtype == np.float64 and np.isfinite(values).all(),
                  'invalid nodes')
            data = values.astype('<f8',copy=False).tobytes()
        elif key == 'tissueConstraints':
            values = np.asarray(value)
            check(values.shape == (3657,) and values.dtype.kind in 'iu'
                  and np.min(values) >= 0 and np.max(values) < 336
                  and np.isin(values[2::3],[0,1]).all(),'invalid connections')
            data = values.astype('<u2',copy=False).tobytes()
        else:
            data = json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
        digest.update(key.encode())
        digest.update(len(data).to_bytes(8,'little'))
        digest.update(data)
    return digest.hexdigest()


class Comparison:
    """One timed veto and one fresh untimed-for-camera reference. Neither grants motion."""
    def __init__(self,port):
        self.world,self.original = port.w,port.safe
        self.sample = None

    def measure(self,packed):
        world = self.world
        calls = []
        original = world.call
        def record(name,*args):
            result = original(name,*args)
            if name != 'phase4Snapshot':
                check(not args,'unexpected safety query')
                calls.append((name,result))
            return result
        start = perf_counter_ns()
        stamp = world.sim.getSimulationTime()
        with patch.object(world,'call',record):
            passed = world.synchronous(self.original) if packed else self.original()
        check(passed is True and world.sim.getSimulationTime() == stamp,'mechanical veto or drift')
        elapsed = perf_counter_ns()-start
        return dict(stamp=stamp,ns=elapsed,digest=fingerprint(calls))

    def check_once(self):
        check(self.sample is None,'repeated guard')
        self.sample = self.measure(True)
        return True

    def reference(self,stamp):
        check(self.sample is not None and self.sample['stamp'] == stamp,'unbound guard')
        ref = self.measure(False)
        check(ref['stamp'] == stamp and ref['digest'] == self.sample['digest'],'guard mismatch')
        return dict(packed=self.sample,ordinary=ref)
