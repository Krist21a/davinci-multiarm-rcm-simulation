from pathlib import Path
import sys, unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/tests'))
sys.path.insert(0,str(ROOT/'scripts/learn'))
import s2u3a_io_v1 as io
from test_stage2_u3a_v1 import BoundaryTests
import torch
from s2u3a_detector_world_b import DetectorWorldB,native_crop,observations
from s2u3a_outboard_net_v2 import OutboardTrackerV2
from s2u3a_outboard_reader_v2 import lift


class NetworkTests(unittest.TestCase):
    def test_sizes_geometry_weights(self):
        torch.set_num_threads(2)
        for view,w,h,n in [('main',640,480,384),('hd',1280,960,512)]:
            f=w*.5/np.tan(np.deg2rad(35));sl,k=native_crop([w,h,f,.5]);pts=np.array([[.002,-.013,.07],[-.017,.006,.09],[.015,.004,.075]])
            xy=k[2:]-k[:2]*pts[:,:2]/pts[:,2:];full=np.array([w/2-.5,h/2-.5])-f*pts[:,:2]/pts[:,2:]
            np.testing.assert_allclose(xy+[sl[1].start,sl[0].start],full,rtol=0,atol=.00002);np.testing.assert_allclose((k[2:]-xy)*pts[:,2:]/k[:2],pts[:,:2],atol=1.e-12)
            det=DetectorWorldB(view);state=torch.load(io.DET/f'detector_v4_{view}.pt',map_location='cpu',weights_only=True);det.load_state_dict(state['model'],strict=True)
            tracker=OutboardTrackerV2(view);self.assertNotIn('image_grid',dict(tracker.named_buffers()));self.assertEqual(tracker.enc[0][0].in_channels,64)
            x=torch.zeros(1,4,n,n);K=torch.from_numpy(k)[None]
            with torch.inference_mode():
                preds=tracker(x,x,K);out=det(x);mask,_,_=observations(out)
            self.assertEqual(tuple(preds['heat'].shape[-2:]),(n//4,n//4));self.assertEqual(mask.shape,(2,n,n))
            p=np.full((4,4,2),n-30.);z=np.full((n,n),.07);z[n-30,n-30]=0
            xyz=lift(np.ones_like(z),z,p,k,np.ones((4,4),bool));self.assertTrue(np.isfinite(xyz).all());np.testing.assert_allclose(xyz[:,:,2],.07)

    def test_stride_aligned_patch_and_local_encoder(self):
        torch.manual_seed(44);net=OutboardTrackerV2('main').eval();x=torch.randn(1,4,128,128);shifted=torch.roll(x,(32,32),(-2,-1))
        with torch.inference_mode():
            a,b=net.patch(x),net.patch(shifted);self.assertTrue(torch.equal(torch.roll(a,(8,8),(-2,-1)),b));a,b=net.enc[0](a),net.enc[0](b)
        torch.testing.assert_close(torch.roll(a,(8,8),(-2,-1)),b,atol=1e-5,rtol=1e-4)


if __name__=='__main__':
    unittest.main()
