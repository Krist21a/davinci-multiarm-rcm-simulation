"""Geometric and optical occluder checks on synthetic sensors only."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_view_fixture as view

CAMERA = (np.eye(3),np.zeros(3))
TARGET = np.array([-.016,.026,.12])


class Sensor:
    primitiveshape_spheroid = 1
    shapeintparam_static,shapeintparam_respondable = 2,3
    objectspecialproperty_collidable,objectspecialproperty_renderable = 4,8
    def __init__(self):
        self.params = {2:0,3:1}
        self.properties = 4|8
    def getSimulationTime(self):
        return 24.75
    def getObjectMatrix(self,h,ref):
        return np.column_stack((np.eye(3),TARGET-np.array(view.cut_perception.MARKER_DISTAL_OFF))).ravel().tolist()
    def createPrimitiveShape(self,kind,scale,flags):
        assert scale==[.004]*3 and flags==0 and kind==1
        return 123
    def getObjectInt32Param(self,h,k):
        return self.params[k]
    def setObjectInt32Param(self,h,k,v):
        self.params[k] = v
    def setObjectPosition(self,h,ref,p):
        self.p = p
    def getObjectPosition(self,h,ref):
        return self.p
    def getObjectSpecialProperty(self,h):
        return self.properties
    def setObjectSpecialProperty(self,h,v):
        self.properties = v


class ViewFixture(unittest.TestCase):
    def test_closed_return_coverage(self):
        import phase4_view_preflight as trial
        file = trial.HOME/'phase4_view_preflight_v1/summary.json'
        self.assertEqual(trial.sha(file),'fce7080f4654a7f4eec24e94b142e74e922064d01f1a5210a4510e806ff7cc20')
        archived = trial.read(file)
        inputs = {k:{a:v[a] for a in ('q','steps','sha')} for k,v in archived['rows'].items()}
        trial.require(len(inputs)==4,'incomplete history')
        result = trial.report(inputs)
        self.assertFalse(result['qualification'] or result['live_obstacles'])
        for name,row in result['rows'].items():
            self.assertFalse(row['work']['contained'])
            self.assertLess(row['work']['margin_px'],0.)
            self.assertTrue(row['wide']['contained'])
            for which in ('wide','work'):
                for field in ('pixel','depth_m','margin_px','radius_px'):
                    np.testing.assert_allclose(row[which][field],archived['rows'][name][which][field],
                                               rtol=0.,atol=1.e-7)
        inputs.popitem()
        with self.assertRaises(ValueError):
            trial.report(inputs)

    def test_motion_and_readback(self):
        self.enterContext(patch.object(view.fixture,'checkpoint',return_value=dict(stamp=24.75)))
        for mode in ('fixed','moving'):
            trial = SimpleNamespace(data={},port=SimpleNamespace(closures=2,closed=lambda:True,safe=lambda:True),
                w=SimpleNamespace(args=SimpleNamespace(challenge='probe_1_0'),sim=Sensor(),markers=[],
                camera=lambda:CAMERA,truth=SimpleNamespace(strict=True,purpose=lambda key:nullcontext()),
                by={'psm2_dvrk_yaw_frame':67}))
            case = view.fixture.Condition('ep3' if mode=='fixed' else 'ep4',1,
                                          'occlusion_'+mode,.0001,'probe_1_0')
            item = view.Obstacle(trial,case,lambda:trial.port.closures)
            info = item.install()
            self.assertTrue(info['properties']['renderable'])
            with self.assertRaises(ValueError):
                item.install()
            for i in range(1,5):
                point = item.before_work()
                obs = view.verify_position(info,point,TARGET,CAMERA)
                np.testing.assert_allclose(obs,point['position'])
                self.assertEqual(point['serial'],i)
                with self.assertRaises(ValueError):
                    view.verify_position(info,dict(point,offset_m=.004),TARGET,CAMERA)
            with self.assertRaises(ValueError):
                item.before_work()
            self.assertEqual(len(item.positions),5 if mode=='moving' else 1)

    def test_obstruction_requires_real_depth(self):
        world = view.centre(TARGET,CAMERA)
        field = view.projection(world,CAMERA)
        self.assertTrue(field['contained'])
        self.assertFalse(view.projection(world,CAMERA,(1152,1088),2954.)['contained'])
        z = np.full((960,1280),.13)
        self.assertFalse(view.depth_evidence(world,CAMERA,z)['visible'])
        x,y = field['pixel']
        yy,xx = np.ogrid[:960,:1280]
        z[(xx-x)**2+(yy-y)**2<32**2] = field['depth_m']-.002
        self.assertTrue(view.depth_evidence(world,CAMERA,z)['visible'])
        with self.assertRaises(ValueError):
            view.depth_evidence(world,CAMERA,z[:500])
        with self.assertRaises(ValueError):
            view.centre(-TARGET,CAMERA)
        with self.assertRaises(ValueError):
            view.centre(TARGET,(-np.eye(3),CAMERA[1]))


if __name__=='__main__':
    unittest.main()
