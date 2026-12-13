"""Read all mechanical monitor inputs once during a synchronous simulator step."""
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import run_phase4_fast_equivalence as fast
from run_phase4_fast_equivalence import ROOT, base, check, pairs, pilot, plain

LUA = ROOT/'src/tissue/phase4_snapshot.lua'
SPEC = ROOT/'config/task/phase4_snapshot_v1.json'


def registration(build):
    plan = fast.registration(build)
    gate = fast.BUILD/'live.json'
    spec = base.load(SPEC)
    check(spec['baseline'] == base.sha256(gate) and base.load(gate)['exact'], 'bad snapshot control')
    plan.update(stage=spec['id'], snapshot=spec)
    for path in [LUA, SPEC, Path(__file__), gate, ROOT/'scripts/analysis/verify_phase4_snapshot.py']:
        plan['acquisition_sources'][path.relative_to(ROOT).as_posix()] = base.sha256(path)
    return plan


class Readback:
    def __init__(self, sim, matrices, stamp):
        self.sim, self.matrices, self.stamp = sim, matrices, stamp

    def getSimulationTime(self):
        return self.stamp

    def getObjectMatrix(self, h, ref):
        if ref == -1 and h in self.matrices:
            return self.matrices[h]
        return self.sim.getObjectMatrix(h, ref)

    def __getattr__(self, name):
        return getattr(self.sim, name)


class SnapshotWorld(fast.FastWorld):
    active = None

    def start(self):
        native = plain.stage
        with patch.object(plain, 'stage', lambda code, kind: native(code, kind)+'\n'+LUA.read_text(encoding='ascii')):
            super().start()

    def call(self, name, *args):
        if self.active is not None:
            key = (name,*args)
            if name in ('tissueNodes','tissueStats','tissueConstraints','getBilateralContacts'):
                check(key in self.active, 'unregistered mechanical query')
                return self.active[key]
            check(name.startswith('get'), 'command attempted during frozen monitor '+name)
        return super().call(name,*args)

    def steps(self, n):
        check(self.active is None, 'nested monitoring')
        for _ in range(n):
            callback = self.on_step
            self.on_step = None
            try:
                super().steps(1)
            finally:
                self.on_step = callback
            if callback:
                self.monitor(callback)

    def monitor(self, callback):
        ids = [self.index[name] for name in ('psm1','psm3')]
        with self.truth.purpose('contact_monitor'):
            shot = self.truth._read('snapshot',lambda: self.call('phase4Snapshot',*ids))
        nodes = np.frombuffer(shot['nodes'], '<f8')
        edges = np.frombuffer(shot['edges'], '<u2')
        check(nodes.size == 1008 and np.isfinite(nodes).all() and edges.size == 3657
              and np.max(edges) < 336, 'malformed snapshot')
        matrices = {}
        values = {('tissueNodes',):nodes, ('tissueStats',):shot['stats'], ('tissueConstraints',):edges}
        for name,key,i in zip(('psm1','psm3'),('left','right'),ids,strict=True):
            matrices[self.by[name+'_tcp']] = shot[key]['matrix']
            values['getBilateralContacts',i] = shot[key]['contacts']
        real = self.sim
        self.sim, self.active = Readback(real,matrices,shot['stamp']), values
        try:
            callback()
        finally:
            self.sim, self.active = real, None


def worker(port,jobs):
    start = perf_counter()
    with patch.object(plain,'PlainWorld',SnapshotWorld):
        result = pairs.worker(port,jobs)
    print('elapsed',port,perf_counter()-start,flush=True)
    return result


if __name__ == '__main__':
    p = pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    args = p.parse_args()
    pilot.collect(args,registration(args.build),worker)
