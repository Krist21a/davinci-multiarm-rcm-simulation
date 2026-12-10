from pathlib import Path
import sys, unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
sys.path.insert(0,str(ROOT/'scripts/learn'))
from s2u3b_work_geometry import make_chart


def rotation():
    def rx(a):
        c,s=np.cos(a),np.sin(a);return np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
    def ry(a):
        c,s=np.cos(a),np.sin(a);return np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    def rz(a):
        c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    return rz(np.deg2rad(31.))@rx(np.deg2rad(23.))@ry(np.deg2rad(-17.))


def fixture():
    R=rotation();t=np.array([.031,-.042,.086])
    rows=np.arange(11.)
    left_all=np.column_stack((rows*.001,np.zeros(11),np.full(11,.2)))
    right_all=left_all+np.array([0.,.025,0.])
    keep=np.array([0,2,4,6,8,10])
    local=np.stack((left_all[keep],right_all[keep]),1)
    pairs=np.einsum('ij,abj->abi',R,local)+t
    return pairs,R,t


def centre(mm):
    return np.array([mm*.001,.0125,.2])


class WorkGeometryTests(unittest.TestCase):
    def test_rotated_translated_grid_chart(self):
        pairs,R,t=fixture()
        self.assertTrue((pairs[:,:,2]>0).all())
        chart=make_chart(pairs,5.5)
        self.assertIsNotNone(chart)
        self.assertEqual(chart.prefix_mm,6)
        np.testing.assert_allclose(chart.front,R@centre(5.5)+t,rtol=0,atol=1.e-12)
        np.testing.assert_allclose(chart.aim,R@centre(9.)+t,rtol=0,atol=1.e-12)
        np.testing.assert_allclose(chart.limit,R@centre(10.)+t,rtol=0,atol=1.e-12)
        x,y,z=np.eye(3)
        np.testing.assert_allclose(chart.direction,R@x,rtol=0,atol=1.e-12)
        self.assertGreater(chart.direction@(R@x),0.)
        np.testing.assert_allclose(chart.opening,R@y,rtol=0,atol=1.e-12)
        np.testing.assert_allclose(np.cross(chart.direction,chart.opening),R@z,rtol=0,atol=1.e-12)

    def test_missing_required_or_bracketing_rows_return_none(self):
        pairs,_,_=fixture()
        missing_end=pairs.copy();missing_end[-1]=np.nan
        self.assertIsNone(make_chart(missing_end,5.5))
        missing_bracket=pairs.copy();missing_bracket[2]=np.nan
        self.assertIsNone(make_chart(missing_bracket,5.5))

    def test_invalid_mm_returns_none(self):
        pairs,_,_=fixture()
        for mm in (np.nan,10.1,None):
            self.assertIsNone(make_chart(pairs,mm))


if __name__=='__main__':
    unittest.main()
