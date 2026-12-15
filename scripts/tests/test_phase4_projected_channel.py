"""The isolated projected reader must retain the baseline, deadline and refusal rules."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_projected_replay as replay

sensor = replay.sensor


def measurement(a,b):
    return dict(x=200.,y=125.,z=.133,angle=.49,banks=[dict(length_mm=x) for x in (a,b)])


def inputs():
    return (np.zeros((2,3,3),np.uint8),np.full((2,3),.13,np.float32),np.ones((2,3),bool))


class ProjectedChannel(unittest.TestCase):
    def test_isolated_training_receipt(self):
        folder = ROOT/'validation/task/phase4_projected_channel_v1'
        path = folder/'summary.json'
        self.assertEqual(replay.sha(path),'460fff5ec37756164cd10bc7b0f11e01a13430bb4181246824809e11c5fa2759')
        result = replay.read(path)
        self.assertEqual(result['lock'],replay.sha(folder/'lock.json'))
        lock = replay.read(folder/'lock.json')
        self.assertEqual(lock['start'],replay.sha(folder/'start.json'))
        self.assertEqual(list(lock['files']),list(replay.pilot.inventory(replay.read(replay.PLAN),'train')))
        expected = dict(spec=replay.sha(replay.SPEC),source=replay.sha(Path(replay.__file__)),
                        worker=replay.sha(Path(sensor.__file__)),training=replay.sha(replay.HOME/'train-summary.json'),
                        reference=replay.sha(replay.PREVIOUS))
        self.assertEqual(replay.read(folder/'start.json'),expected)
        self.assertEqual({k:result[k] for k in expected},expected)
        self.assertTrue(result['posthoc'] and result['matched'] and result['interface']['passed'])
        self.assertFalse(any(result[k] for k in ('model','acquisition','qualification','online','discrepancies')))
        self.assertEqual(list(result['shots']),replay.SHOTS)
        for shot in result['shots'].values():
            self.assertEqual((shot['n'],shot['bound'],shot['late']),(384,384,0))
            self.assertLessEqual(shot['maximum_ms'],sensor.bridge.LIMIT_MS)
        self.assertEqual(result['timing']['n'],1920)
        self.assertEqual(result['timing']['maximum_ms'],max(r['maximum_ms'] for r in result['shots'].values()))
        for name,r in result['interface']['checks'].items():
            self.assertEqual(r['candidates']+r['late'],0)
            self.assertTrue(all(x=='UNKNOWN' for x in r['rejected']))
            self.assertEqual(r['bound'],{'reset':[True,True],'no_reference':[False,False]}.get(
                name,[True,False,False]))
        case, = result['prior_refusals']
        self.assertTrue(case['bound'] and not case['original'])
        self.assertAlmostEqual(abs(case['banks_mm'][0]-case['banks_mm'][1]),.30762554)

    def test_same_axis_and_projected_surface_only(self):
        arrays = inputs()
        axis,regions = object(),object()
        with patch.object(sensor.bridge.optics,'SHAPE',(2,3)), \
             patch.object(sensor.pixels,'regions',return_value=(axis,regions)), \
             patch.object(sensor.pixels,'measure',side_effect=[measurement(11.,11.),measurement(4.,4.1)]) as fit:
            ref = sensor.observe(*arrays)
            self.assertEqual(ref['status'],'BASELINE')
            now = sensor.observe(*arrays,ref)
            self.assertEqual(now['status'],'OBSERVED')
            self.assertAlmostEqual(now['progress_mm'],13*(1-4.05/11))
            self.assertAlmostEqual(now['bank_estimates_mm'][0],13*(1-4/11))
            self.assertEqual(fit.call_count,2)
            fit.assert_called_with(axis,regions,'projected')
            self.assertNotIn('candidate',now)

    def test_no_fallback_or_stale_reference(self):
        arrays = inputs()
        with patch.object(sensor.bridge.optics,'SHAPE',(2,3)), \
             patch.object(sensor.pixels,'regions',return_value=(None,[])), \
             patch.object(sensor.pixels,'measure') as fit:
            fit.return_value = measurement(11.,11.)
            ref = sensor.observe(*arrays)
            for invalid in (dict(ref,status='OBSERVED'),dict(ref,source='previous'),
                            dict(ref,measurement=None),dict(status='BASELINE')):
                self.assertEqual(sensor.observe(*arrays,invalid),dict(status='UNKNOWN'))
            self.assertEqual(fit.call_count,1)
            for item in (measurement(4.,3.6),measurement(4.,3.),measurement(4.,float('nan')),
                         dict(measurement(4.,4.),x=211.)):
                fit.return_value = item
                self.assertEqual(sensor.observe(*arrays,ref),dict(status='UNKNOWN'))
            fit.side_effect = np.linalg.LinAlgError
            self.assertEqual(sensor.observe(*arrays,ref),dict(status='UNKNOWN'))

    def test_mask_type_and_resolution_checked_before_geometry(self):
        a,b,c = inputs()
        with patch.object(sensor.pixels,'regions') as regions:
            self.assertEqual(sensor.observe(a,b,c)['status'],'UNKNOWN')
            with patch.object(sensor.bridge.optics,'SHAPE',(2,3)):
                for triplet in [(a,b,c.astype('u1')),(a,b.astype(float),c),(a[:1],b,c)]:
                    self.assertEqual(sensor.observe(*triplet)['status'],'UNKNOWN')
            regions.assert_not_called()

    def test_all_protocol_differences_are_retained(self):
        item = dict(initial=False,digest='one',bound=True,wall='FULL',prefix=3,features=[0.]*16,
                    candidate=False,head='unknown',decision='UNKNOWN',mm=3.,banks_mm=[2.95,3.05])
        original = deepcopy(item)
        row = dict(result=item,ms=200.,late=False)
        expected = [2.95,3.05]
        self.assertEqual(replay.check_call(row,False,original,expected),[])
        item.update(bound=False,digest='two',features=None,prefix=7,candidate=True,mm=3.01)
        row.update(ms=200.001,late=True)
        self.assertEqual(set(replay.check_call(row,False,original,expected)),{
            'deadline','refusal','binding','contour','wall','unexpected decision','distance'})
        summary = replay.timing([row])
        self.assertEqual((summary['n'],summary['late'],summary['bound']),(1,1,0))

    def test_late_frame_poisoning_through_the_parent_bridge(self):
        bridge = sensor.bridge
        images = inputs()
        cam = bridge.Camera.__new__(bridge.Camera)
        cam.buffer = tuple(np.empty_like(x) for x in images)
        cam.fault = False
        def reply(_):
            return dict(bound=True,decision='TARGET_CANDIDATE',head='clean',candidate=True,
                        digest=bridge.optics.fingerprint(images))
        cam.proc = SimpleNamespace(stdin=None,stdout=None)
        with patch.object(bridge,'write'),patch.object(bridge,'receive',side_effect=reply), \
             patch.object(bridge,'perf_counter_ns',side_effect=[0,200000001,300000000,300000010]):
            late = cam.read(images)
            after = cam.read(images)
        self.assertTrue(late['late'])
        self.assertFalse(after['late'])
        for r in (late,after):
            self.assertFalse(r['result']['bound'] or r['result']['candidate'])
            self.assertEqual(r['result']['decision'],'UNKNOWN')


if __name__=='__main__':
    unittest.main()
