"""A real occluded edge may shift the sampled strip, never its central ray or depth checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_grasp_border as border
import phase4_angled_border as audit
from phase4_angled_border import HOME,ROOT,read,sha,check,SLOTS,exp,previous

FOLDER = HOME/audit.ID


class Axis:
    def pixels(self,x,y):
        return tuple(a.copy() for a in np.broadcast_arrays(320+x,100-y))


def frame(slanted):
    rgb = np.zeros((128,640,3),np.uint8)
    rgb[:,140:501] = [221,107,120]
    if slanted:
        for dy in range(-3,4):
            rgb[100-66-dy,:140+dy*6] = 0
    return rgb,np.full(rgb.shape[:2],.13),np.ones(rgb.shape[:2],bool),Axis()


class VisibleEdge(unittest.TestCase):
    def test_same_central_ray_and_depth(self):
        for angled in (False,True):
            xyz = frame(angled)
            evidence = []
            result = border.visible_span(*xyz,record=evidence)
            self.assertEqual(len(evidence),int(angled))
            if angled:
                self.assertLessEqual(evidence[0]['before'],95)
                self.assertEqual(evidence[0]['after'],112)
                with self.assertRaises(ValueError):
                    border.stage.visible_span(*xyz)
            else:
                np.testing.assert_array_equal(result,border.stage.visible_span(*xyz))
            np.testing.assert_array_equal(result,border.stage.visible_span(*frame(False)))
            fit,quality = border.planes(*xyz,result)
            self.assertEqual(len(quality),12)
            np.testing.assert_allclose(fit,result,rtol=0.,atol=1.e-12)

    def test_missing_rays_cannot_be_inferred(self):
        rgb,z,valid,axis = frame(False)
        valid[31:38,140:170] = False
        with self.assertRaises(ValueError):
            border.visible_span(rgb,z,valid,axis)
        rgb,z,valid,axis = frame(True)
        valid[34,153] = False
        with self.assertRaises(ValueError):
            border.visible_span(rgb,z,valid,axis)

    def test_locked_images(self):
        start = read(FOLDER/'start.json')
        self.assertEqual(sha(FOLDER/'summary.json'),'55c58292dc3db8262ed5af1bd79b6ebd0f38a26e4297e0b0a9e8ba6a0b61db4e')
        for f,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/f),pin)
        self.assertEqual(sha(HOME/previous.ID/'recovery/summary.json'),audit.PARENT)
        rows = read(FOLDER/'frames.json')
        report = audit.summary(rows)
        self.assertEqual(read(FOLDER/'summary.json'),dict(report,**{k:sha(FOLDER/(k+'.json'))
                                                    for k in ('start','inventory','frames')}))
        self.assertEqual(report['unchanged'],32)
        self.assertEqual(len(report['readable_first_frames']),3)
        self.assertFalse(report['online_completed'] or report['qualification'] or report['complete_batch'])
        rows[SLOTS[1]]['proposal'] = rows[SLOTS[0]]['proposal']
        with self.assertRaises(ValueError):
            audit.summary(rows)

    def test_incomplete_collection(self):
        fail = HOME/exp.ID
        install = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(install),audit.INSTALL)
        raw = read(FOLDER/'inventory.json')
        self.assertEqual(raw['registration.json'],sha(fail/'registration.json'))
        self.assertEqual(raw['registration.json'],read(install)['start'])
        self.assertEqual(raw['combined.lua'],read(install)['script'])
        self.assertEqual(raw['outcomes.json'],sha(fail/'outcomes.json'))
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        batch = read(fail/'registration.json')
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(batch['binding']['relax_protocol'],read(exp.SPEC))
        self.assertEqual(list(read(fail/'outcomes.json').values()),
                         ['rejected','infrastructure_error','rejected','rejected'])
        self.assertNotIn(SLOTS[1]+'/reference.npz',raw)
        self.assertFalse((fail/'lock.json').exists())


if __name__=='__main__':
    unittest.main()
