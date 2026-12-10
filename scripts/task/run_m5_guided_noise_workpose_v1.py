"""Bounded alternate work-pose dry screen; never returns a candidate to control."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

import run_m5_guided_disturbance_fault_trace_v1 as trace
import tool_pose
from run_cut_task import REPO, sha256

SPEC = REPO/'config/task/m5_guided_noise_workpose_v1.json'
REF = REPO/'validation/task/m5_guided_noise_ik_margin_v1'


class WorkposeWorld(trace.TraceWorld):
    tested = False

    def _tool_solve(self,arm,target_p,target_axis=None,target_yaw=None):
        native = super()._tool_solve(arm,target_p,target_axis,target_yaw)
        plan = self.args.workpose_plan
        if self.tested or arm!=self.cutter or self.tick!=plan['tick']:
            return native
        self.tested = True
        expected = self.args.workpose_reference
        q,tcp = self.waypoint()
        front,tip,axis,lateral,_,_ = self._vision_alignment_geometry()
        if (not np.array_equal(target_p,expected['target_m']) or not np.allclose(target_axis,expected['axis'],rtol=0,atol=1e-14)
                or not np.allclose(target_yaw,expected['hinge'],rtol=0,atol=1e-14)
                or not np.allclose(target_p,tcp[:,3]+front-.001*axis-tip,rtol=0,atol=1e-14)):
            raise ValueError('original ALIGN pose did not reproduce')
        stamp,cam,closed = self.sim.getSimulationTime(),self.camera(),self.jaws_closed()
        lo,hi = self._tool_limits(arm,self._tool_q(arm)[1])
        fk,scale = self._tool_fk(arm),tool_pose._SCALE
        zcol,ycol = self.TOOL_AXIS_COL,self.TOOL_YAW_COL
        rows = []
        for off in plan['offsets_mm']:
            p = target_p+off*.001*lateral
            for margin in plan['yaw_margin_deg']:
                lower,upper = lo+tool_pose._MARGIN,hi-tool_pose._MARGIN
                lower[0] += margin
                upper[0] -= margin
                start = np.clip(expected['results'][0]['q'],lower,upper)

                def fun(x):
                    return tool_pose._residual(fk(x/scale),p,axis,lateral,1./.00015,1./.015,zcol,ycol)[0]

                entry = dict(offset_mm=off,required_yaw_margin_deg=margin,target_m=p.tolist(),seed_q=start.tolist())
                try:
                    fit = least_squares(fun,start*scale,bounds=(lower*scale,upper*scale),jac='3-point',
                                        diff_step=.001,max_nfev=plan['max_nfev'])
                    proposed = fit.x/scale
                    pose = fk(proposed)
                    _,dp,da,dh = tool_pose._residual(pose,p,axis,lateral,1.,.02,zcol,ycol)
                    counts = self._candidate_view_counts(tcp,pose) if dp<.0002 and max(da,dh)<.02 else (None,None)
                    entry.update(q=proposed.tolist(),tcp=pose.tolist(),pos_err_m=dp,axis_rad=da,hinge_rad=dh,
                                 nfev=int(fit.nfev),clear=counts[0],at_front=counts[1],error=None)
                except RuntimeError as err:
                    entry.update(error=str(err))
                rows.append(entry)
        q1,tcp1 = self.waypoint()
        if (not np.array_equal(q,q1) or not np.array_equal(tcp,tcp1) or self.jaws_closed()!=closed
                or self.sim.getSimulationTime()!=stamp
                or not all(np.array_equal(a,b) for a,b in zip(cam,self.camera(),strict=True))):
            raise ValueError('dry workpose changed the world')
        est = self._last_est['scissors']
        self.trace('workpose_probe',target_base_m=np.asarray(target_p).tolist(),front=front.tolist(),tip=tip.tolist(),
                   axis=axis.tolist(),lateral=lateral.tolist(),jaw=est['jaw_axis'],opening=est['opening_axis'],
                   current_tcp=tcp.tolist(),axis_col=zcol,hinge_col=ycol,lo=lo.tolist(),hi=hi.tolist(),results=rows)
        return native


def main():
    plan = json.loads(SPEC.read_bytes())
    lock = json.loads((REF/'registration.json').read_bytes())
    ref = json.loads((REF/'depth_noise_0p5.json').read_bytes())
    if (any(sha256(REPO/k)!=v for k,v in plan['pins'].items())
            or any(sha256(REPO/k)!=v for k,v in lock['sources'].items())):
        raise ValueError('unregistered workpose screen')
    first = next(e for e in ref['events'] if e['event']=='fault_trace_margin_probe')
    parent,run0,world = trace.base.parent,trace.base.run,trace.TraceWorld

    def register(out,policy,files):
        return parent.register(out,plan['id'],(*files,Path(__file__).resolve(),SPEC,*(REPO/k for k in plan['pins'])))

    def run(a):
        if a.case!='depth_noise_0p5':
            raise ValueError('only the original noise case is registered')
        a.workpose_plan,a.workpose_reference = plan,first
        return run0(a)

    try:
        trace.base.parent,trace.base.run,trace.TraceWorld = SimpleNamespace(register=register,put=parent.put),run,WorkposeWorld
        return trace.main()
    finally:
        trace.base.parent,trace.base.run,trace.TraceWorld = parent,run0,world


if __name__=='__main__':
    raise SystemExit(main())
