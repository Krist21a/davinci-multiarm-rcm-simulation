"""Acquire a closed reverse pair after one frozen pre-bite dwell variation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import capture_m5_guided_reverse_v1 as reverse
import run_same_bite as parent
from run_cut_task import REPO, S, add_arguments, sha256

SPEC = REPO/'config/task/m5_guided_bank_holdout_v1.json'
V3 = REPO/'validation/task/m5_guided_bank_corridor_v3/registration.json'


class HoldoutFSM(reverse.ReverseFSM):
    def _entry_clearance_capture(self, obs):
        result = super()._entry_clearance_capture(obs)
        w = self.w
        if self.state!=S.ALIGN or not w.diagnostic_armed or w.bites!=2:
            return result
        q0,tcp0 = w.waypoint()
        camera = w.camera()
        ecm = np.asarray(w.target_of(w.view),dtype=float)
        if (not w.jaws_closed() or ecm.shape!=(3,)
                or not np.allclose(ecm,w.args.review_target,atol=1e-6,rtol=0)):
            return self.go(S.FAILED,'closed holdout dwell initial interlock',obs)
        for batch,n in enumerate(w.args.hold_batches,1):
            tick, t0 = w.tick,float(w.sim.getSimulationTime())
            w.steps(n)
            fresh = w.observe()
            t1 = float(w.sim.getSimulationTime())
            q1,tcp1 = w.waypoint()
            actual = np.asarray(w.target_of(w.view),dtype=float)
            blocked = self._mechanical(fresh)
            ok = bool(not blocked and w.tick>tick and math.isfinite(t0) and math.isfinite(t1) and t1>t0
                      and w.jaws_closed() and actual.shape==(3,) and np.array_equal(actual,ecm)
                      and all(np.array_equal(a,b) for a,b in zip(camera,w.camera(),strict=True))
                      and np.allclose(q1,q0,atol=1e-6,rtol=0) and reverse.pose_match(tcp1,tcp0)
                      and self.visible(fresh) and self.centred(fresh) and w.direct_progress(fresh) is not None)
            w.event_log.append(dict(event='holdout_closed_dwell',tick=w.tick,batch=batch,steps=n,
                                    time_before=t0,time_after=t1,accepted=ok))
            if not ok:
                return self.go(S.FAILED,'closed holdout dwell lost safety or direct view',fresh)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    for flag in ('out','evidence-out','clearance-reference'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--case',choices=('short','mid'),required=True)
    a = p.parse_args()
    plan = json.loads(SPEC.read_bytes())
    reader_sources = json.loads(V3.read_bytes())['sources']
    if (any(sha256(REPO/k)!=v for k,v in (reader_sources|plan['pins']).items())
            or plan['hold_batches_steps'] != [4,4]):
        raise ValueError('unregistered holdout source or dwell')
    a.hold_batches = plan['hold_batches_steps']
    a.out.mkdir(parents=True,exist_ok=True)
    lock = a.out/'acquisition_lock.json'
    sources = (Path(__file__).resolve(),SPEC,reverse.SPEC,Path(reverse.__file__).resolve(),V3)
    record = dict(policy=plan['id'],protocol=plan,
                  sources={f.relative_to(REPO).as_posix():sha256(f) for f in sources})
    if not lock.exists():
        parent.put(lock,record)
    if json.loads(lock.read_bytes())!=record:
        raise ValueError('holdout acquisition lock changed')
    old_spec,old_fsm = reverse.SPEC,reverse.ReverseFSM
    try:
        reverse.SPEC,reverse.ReverseFSM = SPEC,HoldoutFSM
        return reverse.run(a)
    finally:
        reverse.SPEC,reverse.ReverseFSM = old_spec,old_fsm


if __name__=='__main__':
    raise SystemExit(main())
