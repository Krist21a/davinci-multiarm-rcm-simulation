"""One pre-registered acquisition-only guarded lateral view at the entrance anchor."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import capture_m5_guided_slip_optical_v1 as prior
from run_cut_task import REPO, S, sha256

SPEC = REPO/'config/task/m5_guided_slip_lateral_capture_v1.json'
BASE = prior.trace.prior.base


class LateralFSM(prior.CaptureFSM):
    def _review(self,obs,first):
        if first:
            return super()._review(obs,first)
        w = self.w
        self._closed(obs)
        plan = w.args.slip_optics
        if (sum(e['event']=='closure' for e in w.event_log)!=plan['closures'] or not w.trail_valid
                or not w.awaiting_new_slit or not obs.scissors_visible or not obs.tissue_visible
                or not 3<=len(w.trail)<=w.args.max_waypoints or w.resume_index!=len(w.trail)-2
                or not w.at_waypoint(w.trail[-1]) or w.at_ready_pose()
                or prior.camera_action(w.target_of(w.view),w.args.review_target,0,0)!='reuse'):
            raise ValueError('slip acquisition lacks the matched closed trail')
        dist = prior.segment_length(w.trail[-1][1],w.trail[-2][1],w.TOOL_AXIS_COL,plan['max_first_backoff_m'])
        camera = w.camera()
        w.event_log.append(dict(event='slip_optical_checkpoint',tick=w.tick,waypoints=len(w.trail),
                                first_reverse_m=dist,camera_attempts=self.attempts[S.CAMERA_ADJUST]))
        self._pair(obs,'closed',camera)
        obs = self._path(obs,reversed(w.trail[:-1]),'slip_optical_reverse',camera)
        if not w.at_waypoint(w.trail[0]) or w.at_ready_pose():
            raise ValueError('not at the recorded entrance anchor')
        self._pair(obs,'entrance',camera)
        self._closed(obs)
        spec,key = w.args.lateral_plan,S.CAMERA_ADJUST
        before,limit,target = self.attempts[key],self.cfg['budgets']['camera_adjust_attempts'],spec['target']
        if (before!=spec['camera_attempts_before'] or limit!=spec['camera_limit'] or w.args.targets[1]!=target
                or prior.camera_action(w.target_of(w.view),target,before,limit)!='move'):
            raise ValueError('registered lateral command unavailable')
        tick = w.tick
        self.attempts[key] += 1
        ok = w.look_from(target)
        w.event_log.append(dict(event='slip_lateral_attempt',tick=tick,target=target,accepted=bool(ok),
                                attempts_before=before,attempts_after=self.attempts[key]))
        if not ok:
            raise ValueError('guarded lateral camera command refused')
        obs = self._fresh(tick)
        now = w.camera()
        if (not w.at_waypoint(w.trail[0]) or w.at_ready_pose()
                or all(np.array_equal(a,b) for a,b in zip(camera,now,strict=True))
                or prior.camera_action(w.target_of(w.view),target,0,0)!='reuse'):
            raise ValueError('lateral camera or stationary cutter readback changed')
        self._pair(obs,'lateral',now)
        return self.go(S.FAILED,'slip lateral capture complete; held closed without a permit',obs)


def main():
    plan = json.loads(SPEC.read_bytes())
    if (any(sha256(REPO/k)!=v for k,v in plan['pins'].items()) or plan['maximum_additional_attempts']!=1
            or [plan['camera_attempts_before'],plan['camera_limit']]!=[1,3]
            or json.loads(BASE.ACTIVE.read_bytes())['recovery_targets'][1]!=plan['target']):
        raise ValueError('unregistered lateral capture')
    parent,cls,run0 = BASE.parent,prior.CaptureFSM,BASE.run

    def register(out,policy,files):
        return parent.register(out,plan['id'],(*files,Path(__file__).resolve(),SPEC,*(REPO/k for k in plan['pins'])))

    def run(a):
        a.lateral_plan = plan
        return run0(a)

    try:
        BASE.parent,prior.CaptureFSM,BASE.run = SimpleNamespace(register=register,put=parent.put),LateralFSM,run
        return prior.main()
    finally:
        BASE.parent,prior.CaptureFSM,BASE.run = parent,cls,run0


if __name__=='__main__':
    raise SystemExit(main())
