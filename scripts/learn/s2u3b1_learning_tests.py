from pathlib import Path
import sys
import unittest

import s2u3b1_protocol as protocol
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
sys.path.insert(0,str(ROOT/'scripts/learn'))
from s2u3b_slit_net_v5 import SlitLipTrackNetV5
from s2u3b1_slit_reader_v5_1 import make_chart,project,read_geometry
from s2u3b_slit_reader_v5 import ROWS


def geometry_fixture(rowvis=None,aperture=True,lips_visible=True):
    mask=np.zeros((96,96),np.uint8)
    mask[38:45,5:70]=2
    mask[48:55,5:70]=3
    if aperture:mask[45:48,22:61]=1
    z=np.full((96,96),.2)
    z[np.isin(mask,(2,3))]=.1
    k=np.array([457.2,457.2,47.5,47.5])
    xy=np.zeros((15,2));xy[0]=[60.,42.];xy[1]=[60.,50.];xy[2]=[60.,46.]
    xs=np.array([12.,22.,32.,42.,52.,62.])
    for i,x in enumerate(xs):
        xy[3+2*i]=[x,42.];xy[4+2*i]=[x,50.]
    vis=np.ones(15,bool)
    if not lips_visible:vis[:2]=False
    if rowvis is not None:
        for i,good in enumerate(rowvis):vis[3+2*i:5+2*i]=good
    heat=[.8,.8,.8,.1,.1,.1]
    origin=np.array([0,0])
    flow=np.zeros((2,96,96))
    return (xy,vis,heat,origin,origin.copy(),mask,flow,flow.copy()),z,k


class BatchConsistencyTests(unittest.TestCase):
    def test_random_cpu_network_batched_matches_individual_both_views(self):
        torch.set_num_threads(2);torch.manual_seed(6301)
        for view,n in (('main',384),('hd',512)):
            net=SlitLipTrackNetV5(view).eval()
            refs=torch.randn(2,4,n,n);curs=torch.randn(2,4,n,n)
            k=torch.tensor([[457.2,457.2,(n-1)/2,(n-1)/2],[457.2,457.2,(n-1)/2,(n-1)/2]],dtype=torch.float32)
            with torch.inference_mode():
                batch=net(refs,curs,k)
                singles=[net(refs[i:i+1],curs[i:i+1],k[i:i+1]) for i in range(2)]
            self.assertEqual(set(batch),{'loc','origin','mask','heat','visibility','forward','backward'})
            for i,one in enumerate(singles):
                self.assertTrue(torch.equal(batch['origin'][[i,i+2]],one['origin']))
                for name in batch:
                    if name=='origin':continue
                    want=one[name]
                    got=batch[name][[i,i+2]] if name=='loc' else batch[name][i:i+1]
                    torch.testing.assert_close(got,want,atol=1e-4,rtol=1e-5)


class GeometryContractTests(unittest.TestCase):
    def test_make_chart_valid_rows_and_missing_row10(self):
        pairs=np.full((6,2,3),np.nan)
        for i,row in enumerate(ROWS[1:],1):
            centre=np.array([row*.001,0.,.1])
            pairs[i,0]=centre;pairs[i,1]=centre+np.array([0.,.005,0.])
        valid=np.r_[False,np.ones(5,bool)]
        chart=make_chart(pairs,valid,5.5)
        self.assertIsNotNone(chart)
        self.assertEqual(chart.prefix_mm,6)
        np.testing.assert_allclose(chart.front,[.0055,.0025,.1],rtol=0,atol=1e-12)
        np.testing.assert_allclose(chart.aim,[.009,.0025,.1],rtol=0,atol=1e-12)
        np.testing.assert_allclose(chart.limit,[.010,.0025,.1],rtol=0,atol=1e-12)
        np.testing.assert_allclose(chart.direction,[1.,0.,0.],rtol=0,atol=1e-12)
        np.testing.assert_allclose(chart.opening,[0.,1.,0.],rtol=0,atol=1e-12)
        bad=valid.copy();bad[-1]=False
        self.assertIsNone(make_chart(pairs,bad,5.5))

    def test_read_geometry_finite_with_row0_absent(self):
        decoded,z,k=geometry_fixture(rowvis=[False,True,True,True,True,True])
        out=read_geometry(decoded,z,k)
        self.assertIsNone(out['reason'])
        self.assertIsNotNone(out['mm'])
        self.assertTrue(np.isfinite(out['mm']))
        self.assertIsNotNone(out['optical'])

    def test_read_geometry_needs_one_entry_half_row_and_row10_at_near_distal(self):
        decoded,z,k=geometry_fixture(rowvis=[False,False,True,True,True,True])
        out=read_geometry(decoded,z,k)
        self.assertIsNone(out['mm'])
        decoded,z,k=geometry_fixture(rowvis=[False,True,True,True,True,False])
        out=read_geometry(decoded,z,k)
        self.assertIsNone(out['mm'])
        self.assertIsNotNone(out['reason'])

    def test_no_aperture_work_prior_chart_has_no_numeric_certificate(self):
        decoded,z,k=geometry_fixture(rowvis=[False,True,True,True,True,True],aperture=False,lips_visible=False)
        out=read_geometry(decoded,z,k,work=True,prior=5.5)
        self.assertIsNotNone(out['chart'])
        self.assertEqual(out['chart_route'],'fresh_optical_review')
        self.assertIsNone(out['mm'])
        self.assertIsNone(out['optical'])

    def test_project_distal_extension_and_behind_apex_rules(self):
        uv=np.zeros((6,2));centres=np.full((6,3),.1)
        for i,row in enumerate(ROWS):uv[i]=[row*10.,0.]
        supported=lambda i,j:True
        target=np.array([80.+1.01*20.,0.])
        got=project(target,np.array([4,5]),uv,centres,supported,1.)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got[1],10.02,places=12)
        self.assertIsNone(project(target,np.array([3,4]),uv,centres,supported,1.))
        beyond=np.array([80.+1.09*20.,0.])
        self.assertIsNone(project(beyond,np.array([4,5]),uv,centres,supported,1.))
        inside=np.array([90.,0.]);apex=np.array([92.,0.])
        self.assertIsNone(project(inside,np.array([4,5]),uv,centres,supported,1.,apex))


if __name__=='__main__':
    unittest.main()
