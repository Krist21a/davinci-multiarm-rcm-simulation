"""Recenter the rigid mount to preserve the shaft envelope before grasp."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase4_tilt_screen as first
from run_phase4_tilt_screen import ROOT, EVIDENCE, base, check, pilot, cut
from s2c_preflight_v3_4 import calibration
import s2c_preflight_v3_4 as optics

SPEC = ROOT/'config/task/phase4_tilt_screen_v2.json'
PREV = EVIDENCE/'phase4_tilt_v1/summary.json'


def shift(geometry, distance):
    g = deepcopy(geometry)
    d = distance*.001*np.cross(g['u'],g['v'])
    g['sheet_origin'] = (g['sheet_origin']+d).tolist()
    g['grasp_points'] = {k:(p+d).tolist() for k,p in g['grasp_points'].items()}
    return g


def forecast(g,degree,offset):
    m,limits = calibration()
    turned = first.tilt(shift(g,offset),degree)
    u,v,o = (np.array(turned[k]) for k in ('u','v','sheet_origin'))
    xx,yy = np.meshgrid(np.arange(24),np.arange(14))
    nodes = o+.001*((xx[...,None]-11.5)*u+yy[...,None]*v)
    end,z,x = cut.aim(nodes,9,m,u,v,.1)
    result = []
    for pt in (nodes[0,11:13].mean(0)-.005*v,end):
        sol = cut.grip.tool_pose.solve(m.pose,np.array(g['ready_q']),limits,pt,z,x,
                                      yaw_col=0,tol_p=1e-6,tol_axis=.0001)
        check(sol['converged'] and np.max(np.abs(sol['q'][:2]))<=2.8, 'failed analytic IK forecast')
        result.append(sol['q'].tolist())
    return result


def registration(build):
    reg = first.registration(build)
    spec = base.load(SPEC)
    check(base.sha256(PREV)==spec['v1_sha256'] and len(spec['mounts'])==4, 'changed predecessor')
    fixture = pilot.base.GEOMETRY
    for i,job in enumerate(reg['probes'].values()):
        angle,delta = spec['mounts'][i]
        job.update(angle_deg=angle, offset_normal_mm=delta, seed=spec['seed_base']+i,
                   forecast=forecast(base.load(fixture),angle,delta))
    reg.update(stage=spec['id'], translation=spec)
    for f in [Path(__file__),SPEC,PREV,fixture,Path(optics.__file__),
              ROOT/'validation/task/m5_v3_rigid_fk_v2.json']:
        reg['acquisition_sources'][f.relative_to(ROOT).as_posix()] = base.sha256(f)
    return reg


class Trial(first.Trial):
    def __init__(self,w,plan,r):
        original = plan['fixture_geometry']
        check(original == base.load(pilot.base.GEOMETRY), 'fixture mismatch')
        delta = w.args.probe['offset_normal_mm']
        plan['fixture_geometry'] = shift(original,delta)
        super().__init__(w,plan,r)
        r['mount']['offset_normal_mm'] = delta


def worker(port,jobs):
    with patch.object(first,'Trial',Trial):
        return first.worker(port,jobs)


if __name__ == '__main__':
    p = pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    a = p.parse_args()
    pilot.collect(a,registration(a.build),worker)
