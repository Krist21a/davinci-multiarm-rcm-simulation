from pathlib import Path
import sys, unittest
import numpy as np
HERE=Path(__file__).resolve().parents[1]/'learn'
sys.path.insert(0,str(HERE))
import s2u3a_io_v1 as io
from s2u3a_sensors_v1 import read_stream


class BoundaryTests(unittest.TestCase):
    def test_phase_permissions_and_signed_parents(self):
        for mode,allowed in io.STAGE.items():
            g=io.Boundary(mode)
            self.assertEqual(g.resolve(allowed),allowed)
            for s in {'H1_holdout','H2_confirm',*io.NS}-{allowed}:
                with self.assertRaises(PermissionError): g.resolve(s)
                with self.assertRaises(PermissionError): g('open',(str(io.DATA/s/'never.npz'),'rb',0))
        for n,h in io.PINS.items():
            if n.is_relative_to(io.ROOT): self.assertEqual(io.sha(n),h)

    def test_poison_channel_boundaries(self):
        im=np.zeros((16,16,3),'u1'); intr=np.array([16,16,20,.5]);z=np.full((16,16),.1,'f4')
        base={'rgb':im,'intrinsics':intr}; rgb,z1,_=read_stream(dict(base,depth=z),'main','stream_rgbd',sigma=.00025,seed=12)
        self.assertEqual(z1.shape,im.shape[:2]);self.assertTrue(np.array_equal(rgb,im))
        imu=dict(base,cam_R=np.eye(3),cam_t=np.zeros(3),sensor_fk_tcp_M=np.eye(4),sensor_fk_jaw_rad=.2)
        _,_,prior=read_stream(imu,'main','stream_rgb_fk');self.assertAlmostEqual(prior[1],.2)
        with self.assertRaises(ValueError):read_stream(imu,'main','stream_rgb_fk',sigma=0,seed=0)


if __name__=='__main__':
    unittest.main()
