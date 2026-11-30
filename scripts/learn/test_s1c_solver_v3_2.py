"""Numerical and geometric contracts for the fixed-correspondence and TCP-centred readers."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from diag_s1c_solver_v3_2 import profile_depth
from eval_s1c_dcal_v3_2 import DOMAINS, decision
from markerless_tool_pose_v3_2 import ROT_CAP, Pose, Reader, hits, objective, planar_seeds, rotation_map
from markerless_tool_reader_v2 import articulated, project
from raster_v3_1 import Jaws


class Solver(unittest.TestCase):
    def test_rotation_ball_and_world_tcp_box(self):
        E = Rotation.from_rotvec([.5,-.2,1.2]).as_matrix()
        tip = np.array([0.,.013,0.])
        p = Pose(E,np.array([.01,.01,.10]),E.T,np.zeros(3),tip,box=True)
        for r in ([1.,1.,1.],[0.,-.3,-1.],[0.,0.,0.]):
            x = np.r_[np.array(r)*ROT_CAP,[.0025,-.002,.00255],.01]
            A,b,tcp = p.transform(x)
            self.assertLessEqual(Rotation.from_matrix(A@E.T).magnitude(),ROT_CAP+1e-12)
            np.testing.assert_allclose(E@(tcp-p.tcp),x[3:6],atol=1e-16)
            np.testing.assert_allclose(A@tip+b,tcp)
            x[3:6] = 0
            A,b,tcp = p.transform(x)
            np.testing.assert_allclose(tcp,p.tcp)

    def test_both_planar_branches_are_proper_and_distinct(self):
        v = np.array([[0,0,0],[.003,0,0],[.003,.010,0],[0,.010,0],[-.001,.004,0]])
        k = np.array([500,500,100,100.])
        z0 = .10
        R = Rotation.from_rotvec([.65,.2,.4]).as_matrix()
        xy = k[2:]-(v@R.T)[:,:2]*k[:2]/z0
        seeds = planar_seeds(v,xy,k,z0)
        self.assertEqual(len(seeds),2)
        a,b = [r@np.array([0,1.,0]) for r,_ in seeds]
        self.assertGreater(abs(a[2]-b[2]),1.)
        for r,t in seeds:
            np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(r),1)
            np.testing.assert_allclose((v@r.T)[:,:2],(v@R.T)[:,:2],atol=1e-12)

    def test_analytic_fixed_depth_and_box_jacobians(self):
        rng = np.random.default_rng(73)
        R = Rotation.from_rotvec([.3,-.17,.1]).as_matrix()
        k = np.array([450,450,190,190.])
        v,s = rng.normal(0,.004,(8,3)),np.tile([1.,-1.],4)
        samples = (v[:5],s[:5],np.full(5,.085))
        for box in (False,True):
            p = Pose(R,np.array([.0,.0,.09]),R.T,np.array([.001,0,.001]),np.array([.001,.012,0]),box)
            x = np.array([.015,-.021,.03,.001,-.0003,.0012,.25])
            fun = objective(p,v,s,np.zeros((len(v),2)),k,None if box else samples,weak_z=box)
            y,J = fun(x)
            D = np.eye(7)*1e-7
            Jnum = np.column_stack([(fun(x+d)[0]-fun(x-d)[0])/2e-7 for d in D])
            np.testing.assert_allclose(J,Jnum,rtol=1e-6,atol=1e-5)
            if not box:
                moved = x.copy()
                moved[5] += .01
                self.assertEqual(len(fun(moved)[0]),len(y))
                self.assertGreater(np.linalg.norm(fun(moved)[0][-5:]-y[-5:]),10.)

    def test_perspective_material_hit_and_polygon_offset(self):
        v = np.array([[-.006,-.006,0],[.005,-.002,.003],[0,.006,-.0005]])
        face = np.array([[0,1,2]])
        cad = dict(hinge_Y=np.zeros(3),jaw_plus_V=v,jaw_minus_V=v+[0,0,.004],jaw_plus_F=face,jaw_minus_F=face)
        mesh = Jaws(cad)
        k,t = np.array([455.,455.,191.5,191.5]),np.array([0.,0.,.095])
        A = Rotation.from_rotvec([.13,.08,.2]).as_matrix()
        rz = mesh.render(A,t,.31,k)
        use = np.isfinite(rz)
        local,side,obs = hits(mesh,A,t,.31,k,rz,rz,use)
        xyz = articulated(local,side,np.zeros(3),.31)@A.T+t
        np.testing.assert_allclose(xyz[:,2],obs,rtol=0,atol=1e-12)
        ids = np.flatnonzero(use)[np.linspace(0,use.sum()-1,64,dtype=int)]
        xy = np.column_stack(np.unravel_index(ids,rz.shape)[::-1])
        np.testing.assert_allclose(project(xyz,k),xy,atol=1e-10)
        self.assertGreater(np.max(rz.ravel()[ids]-obs),1e-5)

    def test_unidentifiable_depth_and_fail_closed(self):
        J = np.eye(7)
        self.assertAlmostEqual(profile_depth(J),1.)
        J[:,5] = J[:,3]
        self.assertLess(profile_depth(J),1e-12)
        for kwargs in ({},dict(rgbd=(),prior=()),dict(rgbd=(),flat_box=True)):
            with self.assertRaises(ValueError):
                Reader.estimate(None,None,None,None,**kwargs)
        def stats(c,r):
            return dict(clear=253,frames=271,blocked=18,blocked_rejected=18,blocked_false_accept=0,
                        clear_coverage=c,clear_tcp={'outlier_gt_2mm_rate':r})
        old = {d:stats(.2,.15) for d in DOMAINS}
        new = {d:stats(.4,.08) for d in DOMAINS}
        self.assertTrue(all(r['improved'] and r['safety'] for r in decision(new,old).values()))
        new[DOMAINS[0]]['blocked_rejected'] = 17
        new[DOMAINS[1]]['clear_coverage'] = .15
        d = decision(new,old)
        self.assertFalse(d[DOMAINS[0]]['safety'])
        self.assertFalse(d[DOMAINS[1]]['improved'])
