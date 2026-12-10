import unittest
import torch

from slit_lip_track_net_v4 import TrackerV4
from s2u3b_slit_net_v5 import SlitLipTrackNetV5, origin


class SlitNetV5Tests(unittest.TestCase):
    def test_legacy_state_shapes_and_no_image_grid(self):
        torch.set_num_threads(2)
        for view,n,size in (('main',384,96),('hd',512,128)):
            torch.manual_seed(17)
            legacy=TrackerV4(view)
            net=SlitLipTrackNetV5(view).eval()
            self.assertNotIn('image_grid',dict(net.named_buffers()))
            net.load_state_dict(legacy.state_dict(),strict=True)
            x=torch.zeros(1,4,n,n)
            k=torch.tensor([[500.,500.,(n-1)/2,(n-1)/2]])
            with torch.inference_mode():
                out=net(x,x,k)
                full=net.predict_full(x,x,k)
            self.assertEqual(tuple(out['mask'].shape[-2:]),(size,size))
            self.assertEqual(tuple(out['heat'].shape[-2:]),(size,size))
            self.assertEqual(tuple(out['forward'].shape[-2:]),(size,size))
            self.assertEqual(tuple(out['backward'].shape[-2:]),(size,size))
            for name in ('mask','heat','forward','backward'):
                self.assertEqual(tuple(full[name].shape[-2:]),(n,n))

    def test_dynamic_origin_at_last_32px_peak_and_interior_stride(self):
        for view,n,size in (('main',384,96),('hd',512,128)):
            coarse=n//8
            edge=torch.full((1,1,coarse,coarse),-100.)
            edge[0,0,coarse//2,coarse-3]=100.
            off=origin(edge,size)[0]
            self.assertEqual(int(off[0]),n-size)
            if view=='hd':
                self.assertGreater(n-size,384-size)

            inner=torch.full((2,1,coarse,coarse),-100.)
            x,y=coarse//2-2,coarse//2
            inner[0,0,y,x]=100.
            inner[1,0,y,x+1]=100.
            pair=origin(inner,size)
            self.assertEqual((pair[1]-pair[0]).tolist(),[8,0])


if __name__=='__main__':
    unittest.main()
