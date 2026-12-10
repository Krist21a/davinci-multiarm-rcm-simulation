"""Single matched noise reproduction; alternative FK solutions are diagnostic only."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

import run_m5_guided_disturbance_fault_trace_v1 as trace
import tool_pose
from run_cut_task import REPO, sha256

SPEC = REPO/'config/task/m5_guided_noise_ik_margin_v1.json'
DRY = REPO/'validation/task/m5_guided_disturbance_dry_diagnostic_v1'


class MarginWorld(trace.TraceWorld):
    probe_index = 0

    def _tool_solve(self,arm,target_p,target_axis=None,target_yaw=None):
        native = super()._tool_solve(arm,target_p,target_axis,target_yaw)
        plan = self.args.margin_plan
        if arm!=self.cutter or self.tick!=plan['tick']:
            return native
        expected = self.args.original_targets[self.probe_index]
        self.probe_index += 1
        stamp = self.sim.getSimulationTime()
        q,tcp = self.waypoint()
        camera,closed = self.camera(),self.jaws_closed()
        _,ws = self._tool_q(arm)
        lo,hi = self._tool_limits(arm,ws)
        ks = ('converged','pos_err_m','axis_err_rad','yaw_axis_err_rad','iterations','at_limit')
        if (native is None or {k:native[k] for k in ks}!=expected['native']
                or not np.array_equal(q,expected['original_q']) or not np.array_equal(target_p,expected['target_m'])
                or not np.array_equal(lo,expected['lo']) or not np.array_equal(hi,expected['hi'])):
            raise ValueError('native ALIGN snapshot changed')
        axis = target_axis/np.linalg.norm(target_axis)
        hinge = target_yaw/np.linalg.norm(target_yaw)
        scale = tool_pose._SCALE
        fk = self._tool_fk(arm)
        opt = plan['diagnostic_residual_scale']
        x0 = np.asarray(expected['variants'][0]['result']['q'])

        def evaluate(q,w_pos,w_rot):
            pose = fk(q)
            result = tool_pose._residual(pose,target_p,axis,hinge,w_pos,w_rot,self.TOOL_AXIS_COL,self.TOOL_YAW_COL)
            return pose,result

        def weighted(z):
            return evaluate(z/scale,1./opt['position_m'],1./opt['axis_rad'])[1][0]

        rows=[]
        for m in plan['yaw_margin_deg']:
            lower,upper = lo+tool_pose._MARGIN,hi-tool_pose._MARGIN
            lower[0] += m
            upper[0] -= m
            seed = np.clip(x0,lower,upper)
            try:
                res = least_squares(weighted,seed*scale,bounds=(lower*scale,upper*scale),jac='3-point',
                                    diff_step=.001,max_nfev=plan['least_squares_max_nfev'])
                proposed = res.x/scale
                pose,(_,dp,da,dh) = evaluate(proposed,1.,.02)
                counts = self._candidate_view_counts(tcp,pose) if dp<.0002 and da<.02 and dh<.02 else (None,None)
                rows.append(dict(required_yaw_margin_deg=m,seed_q=seed.tolist(),q=proposed.tolist(),
                                 status=int(res.status),nfev=int(res.nfev),pos_err_m=dp,axis_err_rad=da,
                                 hinge_err_rad=dh,tcp=pose.tolist(),clear=counts[0],at_front=counts[1],error=None))
            except RuntimeError as err:
                rows.append(dict(required_yaw_margin_deg=m,seed_q=seed.tolist(),error=str(err)))
        again,pose = self.waypoint()
        if (not np.array_equal(again,q) or not np.array_equal(pose,tcp) or self.jaws_closed()!=closed
                or self.sim.getSimulationTime()!=stamp
                or not all(np.array_equal(a,b) for a,b in zip(camera,self.camera(),strict=True))):
            raise ValueError('dry FK changed the world')
        self.trace('margin_probe',target_m=np.asarray(target_p).tolist(),axis=axis.tolist(),hinge=hinge.tolist(),
                   axis_col=self.TOOL_AXIS_COL,hinge_col=self.TOOL_YAW_COL,results=rows)
        return native


def main():
    plan = json.loads(SPEC.read_bytes())
    lock = json.loads((DRY/'registration.json').read_bytes())
    d = json.loads((DRY/'diagnosis.json').read_bytes())
    if (any(sha256(REPO/k)!=v for k,v in plan['pins'].items())
            or any(sha256(REPO/k)!=v for k,v in lock['sources'].items())
            or not d['matched_trajectories'] or plan['case']!='depth_noise_0p5'):
        raise ValueError('unregistered noise margin screen')
    parent,run0,world = trace.base.parent,trace.base.run,trace.TraceWorld

    def register(out,policy,files):
        return parent.register(out,plan['id'],(*files,Path(__file__).resolve(),SPEC,
                                              *(REPO/k for k in plan['pins'])))

    def run(a):
        if a.case!=plan['case']:
            raise ValueError('only the matched noise case is registered')
        a.margin_plan = plan
        a.original_targets = d['dry_ik'][a.case]['targets']
        return run0(a)

    try:
        trace.base.parent,trace.base.run,trace.TraceWorld = SimpleNamespace(register=register,put=parent.put),run,MarginWorld
        return trace.main()
    finally:
        trace.base.parent,trace.base.run,trace.TraceWorld = parent,run0,world


if __name__=='__main__':
    raise SystemExit(main())
