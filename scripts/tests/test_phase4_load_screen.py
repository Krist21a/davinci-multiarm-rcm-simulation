"""Physical displacement checks and optical refusal tests, no simulator required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('analysis','task','vision')]
import phase4_load_check as testbed
from phase4_load_check import live,score,span


class Phase4Loads(unittest.TestCase):
    def test_offsets_leave_the_transfer_probe_unchanged(self):
        for end in (165,180,199):
            self.assertEqual(live.offset(.05,end),0)
            for i in range(1,5):
                command = i*50+1e6*live.offset(i*.05,end)
                self.assertAlmostEqual(command,50+(i-1)*(end-50)/3)
        for value in (160,210,195.5):
            with self.assertRaises(ValueError):
                live.offset(.2,value)

    def test_audit_rejects_static_jaws_and_post_load_drift(self):
        loads = dict(psm1=175,psm3=190)
        u = np.array([0.,1.,0.])
        tcp = np.zeros((672,2,3,4))
        for i,(arm,sign) in enumerate(score.cut.SIDES.items()):
            tcp[:8,i,1,3] = -sign*1e-6*np.repeat(np.linspace(50,loads[arm],4),2)
            tcp[8:,i,1,3] = tcp[7,i,1,3]
        self.assertTrue(all(r['passed'] for r in testbed.measured(tcp,u,loads).values()))
        tcp[501,0,2,3] += .000003
        self.assertFalse(testbed.measured(tcp,u,loads)['psm1']['passed'])
        self.assertFalse(testbed.measured(tcp*0,u,loads)['psm3']['passed'])

    def test_no_measurement_without_bilateral_depth_and_matching_baseline(self):
        blank = np.zeros((32,32))
        self.assertEqual(span.observe(blank,blank,blank)['status'],'UNKNOWN')
        def view(a,b,x=0):
            return dict(banks=[dict(length_mm=a),dict(length_mm=b)],x=x,y=0,angle=0,z=.13)
        with patch.object(span,'measure',side_effect=[view(11,11),view(3.4,3.4),view(3.4,4),
                                                     view(3.4,3.4,10),view(3.4,3.4)]):
            ref = span.observe(None,None,None)
            self.assertEqual(ref['status'],'BASELINE')
            result = span.observe(None,None,None,ref)
            self.assertAlmostEqual(result['progress_mm'],13*(1-3.4/11))
            self.assertNotIn('certificate',result)
            for baseline in (ref,ref,result):
                self.assertEqual(span.observe(None,None,None,baseline)['status'],'UNKNOWN')


if __name__=='__main__':
    unittest.main()
