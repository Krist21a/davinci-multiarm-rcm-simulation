from pathlib import Path
import sys, unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/tests'))
sys.path.insert(0,str(ROOT/'scripts/learn'))
import s2u3a1_protocol as cfg
from test_stage2_u3a_1_v1 import Integrity
import s2u3a1_fast_pose_reader as fast
from s2u3a1_waist import reader


class FastAndWaist(unittest.TestCase):
    def test_waist_keeps_physical_deadband_and_dispersion(self):
        f=reader((4,5,6,7)).__globals__['outboard'].decide
        ref=np.zeros((4,4,3));ref[:,:,0]=[-.011,-.003,.002,.010];cur=ref.copy();cur[:,3,0]-=.0003
        self.assertEqual(f(ref,cur)['action'],'would_pull');self.assertEqual(f(ref,cur)['rows'],[4,5,6,7]);cur=ref.copy();cur[:,3,0]-=[0,0,.001,.001];self.assertEqual(f(ref,cur)['action'],'dispersion');self.assertEqual(f(ref,ref)['action'],'in_band')

    def test_roi_raster_and_inverse_projection(self):
        from s2u3a_detector_world_b import Jaws
        from s2u3a_supervision_v1 import geometry
        cad=geometry()[0]
        for size,tile in ((384,96),(512,128)):
            k=np.array([500.,500.,(size-1)/2,(size-1)/2]);origin=(size//2-tile//2,)*2;roi=fast.roi_window(origin,tile,size);x,y,r,b=roi;mesh=Jaws(cad,size);R=np.eye(3);t=np.array([0.,0.,.15]);full=mesh.render(R,t,.2,k);small=fast.render_roi(mesh,R,t,.2,k,roi,size);np.testing.assert_array_equal(np.isfinite(small),np.isfinite(full[y:b,x:r]));np.testing.assert_allclose(small,full[y:b,x:r],rtol=0,atol=1.e-12);self.assertGreater(np.isfinite(small).sum(),0);kr=k.copy();kr[2:]-=[x,y];v=np.array([.002,-.007,.12]);u=kr[2:]-kr[:2]*v[:2]/v[2];np.testing.assert_allclose(u+[x,y],k[2:]-k[:2]*v[:2]/v[2]);np.testing.assert_allclose((kr[2:]-u)*v[2]/kr[:2],v[:2])

    def test_reject_crossed_streams_before_solver(self):
        masks=np.zeros((2,384,384),bool);obs=(masks,np.zeros((32,2)),np.zeros(32,bool));inst=object.__new__(fast.Reader)
        with self.assertRaises(ValueError):inst.estimate_roi(obs,np.ones(4),1.,(0,0),96,rgbd=(1,2,3),prior=(1,2,3),sigma=.2)


if __name__=='__main__':
    unittest.main()
