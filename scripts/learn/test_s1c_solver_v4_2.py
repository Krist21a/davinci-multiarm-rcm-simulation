"""Noise-free, observable synthetic fit: test SciPy TRF, not detector or silhouette accuracy."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import eval_s1c_v4_2 as study
import markerless_tool_pose_v4_1 as v41
import markerless_tool_pose_v4_2 as v42


class ConstantRender:
    def render(self,*_):
        return np.full((384,384),.055)


def fixture():
    rng = np.random.default_rng(4258)
    pts = rng.uniform([-.0018,-.008,-.0018],[.0018,.007,.0018],(32,3))
    side = np.tile([1,-1],16)
    k = np.array([914.,914.,191.5,191.5])
    tcp = np.array([0.,0.,.055])
    cad = dict(hinge_Y=np.zeros(3),tip_Y=np.array([0.,.007,0.]),T_Y_tip=np.eye(4),jaw_max=1.4)
    readers = []
    for module in (v41,v42):
        reader = module.Reader.__new__(module.Reader)
        reader.cad,reader.mesh,reader.points,reader.sides = cad,ConstantRender(),pts,side
        readers.append(reader)
    masks = np.ones((2,384,384),bool)
    def exposure(jaw):
        xyz = v41.articulated(pts,side,cad['hinge_Y'],jaw)-cad['tip_Y']+tcp
        return masks,v41.project(xyz,k),np.ones(len(pts),bool)
    return rng,k,tcp,readers,exposure


class InteriorStart(unittest.TestCase):
    def test_200_closed_jaw_lower_bound_fits(self):
        rng,k,tcp,readers,exposure = fixture()
        obs = exposure(0.)
        errors,stalls,short = [[],[]],[0,0],[0,0]
        for _ in range(200):
            tcp0 = np.eye(4)
            tcp0[:3,3] = tcp+rng.uniform(-.0025,.0025,3)
            tcp0[:3,:3] = Rotation.from_rotvec(np.deg2rad(rng.uniform(-2,2,3))).as_matrix()
            j0 = rng.uniform(-.034,-.001)
            for i,(mod,reader) in enumerate(zip((v41,v42),readers)):
                result = study.traced_estimate(mod,reader,(obs,k,.3),dict(prior=(tcp0,j0,np.eye(3)),sigma=.144))
                self.assertTrue(result['accepted'])
                trace, = result['trf']
                self.assertEqual(trace['lo'],0.)
                if i==0:
                    self.assertEqual(trace['start_jaw'],0.)
                else:
                    self.assertTrue(trace['lo']<trace['start_jaw']<trace['hi'])
                stalls[i] += trace['short_stall']
                short[i] += trace['nfev']<=3
                errors[i].append(float(1000*np.linalg.norm(result['tcp_m']-tcp)))
        self.assertGreater(stalls[0],0,'positive control must expose the original defect')
        self.assertGreater(max(errors[0]),1.)
        self.assertEqual(stalls[1],0)
        self.assertLess(max(errors[1]),.1)
        self.synthetic = dict(n=200,seed=4258,setup='32 noise-free synthetic noncoplanar projected points; '
             '55mm working distance, f=914px, frozen-style 0.144px MAP scale. Constant silhouette isolates joint TRF.',
             old_first_stalls=stalls[0],new_first_stalls=stalls[1],old_first_nfev_le3=short[0],new_first_nfev_le3=short[1],
             max_tcp_error_mm_v41=max(errors[0]),max_tcp_error_mm_v42=max(errors[1]))

    def test_fk_narrow_box_both_ends(self):
        _,k,tcp,(_,reader),exposure = fixture()
        prior = np.eye(4)
        prior[:3,3] = tcp+[.0005,-.0004,.0008]
        for jaw,sign in ((0.,-1),(1.4,1)):
            j0 = jaw+sign*(np.deg2rad(2.1)-.0002)
            result = study.traced_estimate(v42,reader,(exposure(jaw),k,.3),dict(prior=(prior,j0,np.eye(3)),sigma=.144))
            c, = result['trf']
            self.assertAlmostEqual(min(c['start_jaw']-c['lo'],c['hi']-c['start_jaw']),.00005)

    def test_stereo_first_correspondence_stays_on_rendered_seed(self):
        _,_,tcp,(_,reader),exposure = fixture()
        intr = np.array([1280.,960.,914.,.3])
        _,k = v42.old.native_crop(intr)
        z = np.full((960,1280),tcp[2])
        args = (exposure(0.),k,.3)
        measured = []
        def synthetic_hits(mesh,A,b,jaw,k,rz,z,use):
            measured.append(jaw)
            return reader.points,reader.sides,np.full(32,tcp[2])
        def stop_at_start(fun,x0,**opts):
            self.assertEqual(measured,[0.])
            self.assertEqual(x0[6],.001)
            raise StopIteration
        with patch.object(v42,'planar_seeds',return_value=[(np.eye(3),tcp-reader.cad['tip_Y'])]), \
             patch.object(v42,'refine_seed',side_effect=lambda local,uv,k,R,t:(R,t)), \
             patch.object(v42,'hits',side_effect=synthetic_hits),patch.object(v42,'least_squares',stop_at_start):
            with self.assertRaises(StopIteration):
                reader.estimate(*args,rgbd=(np.zeros((960,1280,3),'u1'),z,intr))


if __name__=='__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(InteriorStart)
    cases = list(suite)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    evidence = next(case.synthetic for case in cases if hasattr(case,'synthetic'))
    study.io.write(study.UNIT,dict(passed=True,tests=result.testsRun,registration_sha256=study.data.sha(study.REG),
                                  synthetic=evidence))
    print(evidence,flush=True)
