"""Acquire one held exposure after the recorded closed reverse, without new motion."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import capture_m5_guided_reverse_v1 as reverse
import run_same_bite as parent
from run_cut_task import REPO, S, add_arguments, sha256

SPEC = REPO/'config/task/m5_guided_bank_post_reverse_holdout_v1.json'
V3 = REPO/'validation/task/m5_guided_bank_corridor_v3/registration.json'
REFERENCE = REPO/'validation/task/m5_guided_reverse_capture_v1/predictions.json'


class DwellRejected(Exception):
    pass


class HoldoutFSM(reverse.ReverseFSM):
    def _reverse(self, obs):
        w = self.w
        native = w.read_review
        latest = obs
        marker = None
        count = 0

        def capture(sample):
            nonlocal latest, marker, count
            latest = sample
            result = native(sample)
            count += 1
            event = w.event_log[-1]
            phase, name = ('before','045_certificate.npz') if count==1 else ('after','047_certificate.npz')
            if count not in (1,2) or event.get('event')!='guided_prefix_review':
                raise DwellRejected('missing matched baseline review')
            ref = w.args.reverse_reference/f'm5_guided_reverse_capture_v1_{w.args.case}'/name
            with np.load(w.args.evidence_out/event['file'],allow_pickle=False) as a, np.load(ref,allow_pickle=False) as b:
                if set(a.files)!=set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a.files):
                    raise DwellRejected('closed reverse optical baseline did not reproduce: '+phase)
            if count==1:
                return result
            q0,tcp0 = w.waypoint()
            ecm = np.asarray(w.target_of(w.view),dtype=float)
            camera = w.camera()
            if (not w.jaws_closed() or ecm.shape!=(3,)
                    or not np.allclose(ecm,w.args.review_target,atol=1e-6,rtol=0)):
                raise DwellRejected('post-reverse initial interlock')
            with w.truth.purpose('scoring'):
                edges = w.truth._read('constraints',lambda:w.call('tissueConstraints'))
            struct = w.args.out/(w.args.case+'_immediate_structure.npz')
            with struct.open('xb') as f:
                np.savez_compressed(f,edges=np.asarray(edges))
            first_tick = w.tick
            for batch,n in enumerate(w.args.hold_batches,1):
                tick,t0 = w.tick,float(w.sim.getSimulationTime())
                w.steps(n)
                latest = w.observe()
                t1 = float(w.sim.getSimulationTime())
                q1,tcp1 = w.waypoint()
                actual = np.asarray(w.target_of(w.view),dtype=float)
                ok = bool(not self._mechanical(latest) and w.jaws_closed() and w.tick>tick
                          and math.isfinite(t0) and math.isfinite(t1) and t1>t0
                          and actual.shape==(3,) and np.array_equal(actual,ecm)
                          and all(np.array_equal(a,b) for a,b in zip(camera,w.camera(),strict=True))
                          and np.allclose(q1,q0,atol=1e-6,rtol=0) and reverse.pose_match(tcp1,tcp0))
                w.event_log.append(dict(event='post_reverse_closed_dwell',tick=w.tick,batch=batch,
                                        steps=n,time_before=t0,time_after=t1,accepted=ok))
                if not ok:
                    raise DwellRejected('post-reverse dwell lost mechanical or closed interlock')
            marker = dict(event='post_reverse_holdout_acquired',tick=w.tick,immediate_tick=first_tick,
                          immediate_file=event['file'],immediate_sha256=event['frame_sha256'],
                          immediate_structure_file=struct.name,immediate_structure_sha256=sha256(struct))
            return native(latest)

        w.read_review = capture
        try:
            result = super()._reverse(obs)
        except DwellRejected as err:
            return self.go(S.FAILED,str(err),latest)
        finally:
            w.read_review = native
        if marker is not None and w.event_log[-1]['event']=='diagnostic_final_capture':
            w.event_log.append(marker)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    for flag in ('out','evidence-out','clearance-reference','reverse-reference'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--case',choices=('short','mid'),required=True)
    a = p.parse_args()
    plan = json.loads(SPEC.read_bytes())
    readers = json.loads(V3.read_bytes())['sources']
    if (any(sha256(REPO/k)!=v for k,v in (readers|plan['pins']).items())
            or plan['hold_batches_steps']!=[4,4]):
        raise ValueError('unregistered post-reverse sources or dwell')
    archive = json.loads(REFERENCE.read_bytes())['cases'][a.case]['optics']
    for phase,name in (('before','045_certificate.npz'),('after','047_certificate.npz')):
        f = a.reverse_reference/f'm5_guided_reverse_capture_v1_{a.case}'/name
        if sha256(f)!=archive[phase]['sha256']:
            raise ValueError('post-reverse baseline pin changed')
    a.hold_batches = plan['hold_batches_steps']
    a.out.mkdir(exist_ok=True,parents=True)
    lock = a.out/'acquisition_lock.json'
    sources = (Path(__file__).resolve(),SPEC,reverse.SPEC,Path(reverse.__file__).resolve(),V3,REFERENCE)
    record = dict(policy=plan['id'],protocol=plan,sources={f.relative_to(REPO).as_posix():sha256(f) for f in sources})
    if not lock.exists():
        parent.put(lock,record)
    if json.loads(lock.read_bytes())!=record:
        raise ValueError('post-reverse holdout acquisition lock changed')
    old_spec,old_fsm = reverse.SPEC,reverse.ReverseFSM
    try:
        reverse.SPEC,reverse.ReverseFSM = SPEC,HoldoutFSM
        return reverse.run(a)
    finally:
        reverse.SPEC,reverse.ReverseFSM = old_spec,old_fsm


if __name__=='__main__':
    raise SystemExit(main())
