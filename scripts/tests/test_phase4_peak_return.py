"""The tapered rehearsal may neither add travel nor ignore a lost and regained contact."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_peak_return_v1 as exp
from run_phase4_peak_return_v1 import HOME,SLOTS,sha,read,live,study
import phase4_peak_return_audit as audit


class PeakReturn(unittest.TestCase):
    def test_masked_actuator_schedule(self):
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        cfg = read(exp.SPEC)
        self.assertEqual(cfg['orders'],[list(live.ORDER)]*4)
        self.assertFalse(cfg['qualification'])
        reference = read(HOME/study.ID/'summary.json')
        self.assertEqual(reference['selected'],'paired')
        self.assertEqual(sha(HOME/study.ID/'summary.json'),cfg['exploration'])
        grid = study.travel(reference['selected'])
        initial = np.stack([np.eye(3,4)]*2)
        initial[1,0,3] = .022
        u = np.array([1.,0.,0.])
        events = []
        for i,(j,t) in enumerate(live.trajectory(live.ORDER)):
            self.assertEqual(j,0)
            self.assertAlmostEqual(t[1],0.)
            np.testing.assert_allclose(np.array(t)*1000.,grid[1+i*2],atol=1.e-12)
            current = initial.copy()
            current[0,0,3] -= t[0]
            live.feedback(initial,u,t,current)
            current[1,2,3] += .00002
            with self.assertRaises(ValueError):
                live.feedback(initial,u,t,current)
            events.append(dict(index=j,target_m=t,start=354+i*2,readback=True))
        r = dict(events=events,complete=True)
        self.assertEqual(audit.commands(r,live.ORDER),dict(attempted=14,readbacks=14))
        for key,value in [('index',1),('target_m',[.000125,0.]),('start',356)]:
            broken = deepcopy(r)
            broken['events'][0][key] = value
            with self.assertRaises(ValueError):
                audit.commands(broken,live.ORDER)
        for invalid in (tuple(reversed(live.ORDER)),(1,)*14,(*live.ORDER[:-1],-2.)):
            with self.assertRaises(ValueError):
                list(live.trajectory(invalid))

    def test_failed_prefix_is_not_a_completed_return(self):
        row = deepcopy(audit.earlier()[SLOTS[0]])
        f = row['field']
        for j,sample in enumerate(f['deep_trace']):
            v = 0. if not j else audit.PEAK_MM[(j-1)//2]
            sample['error_mm'] = [abs(sample['outward_mm'][0]-v),0.]
        f['stress_prefix'] = dict(physical=True,optics=True)
        result = audit.outcome(row,audit.earlier()[SLOTS[0]])
        self.assertEqual(result['loss']['psm1'],[195])
        self.assertFalse(result['intact'])
        f['stress_prefix']['optics'] = False
        with self.assertRaises(ValueError):
            audit.outcome(row,audit.earlier()[SLOTS[0]])

    def test_locked_peak_return_and_optical_evidence(self):
        root = HOME/exp.ID
        f = root/'field'
        self.assertEqual(sha(root/'lock.json'),'0955e299524ed03137e410886cf1d70624e8a3af7703efd18f2752240e387629')
        self.assertEqual(sha(f/'lock.json'),'e6a7166481df279ef8950ca0b1edb66539b6e9fa19eb9c061423e24e7aa93d6e')
        self.assertEqual(sha(f/'summary.json'),'1a589d5f42426a706236a786499f9d3e1e9b36e617708a1a01307246d01a959d')
        rows = read(f/'scores.json')
        report = read(f/'summary.json')
        self.assertEqual(report,dict(audit.summarize(rows),lock=sha(f/'lock.json'),
            scores=sha(f/'scores.json'),physical=sha(root/'lock.json'),
            scorer=sha(Path(audit.prior.__file__)),parent=sha(Path(audit.prior.chain.__file__))))
        self.assertFalse(report['executed'] or report['authority'] or report['qualification']
                         or report['full_cuts'] or report['autonomous_recoveries'])
        row = deepcopy(rows[SLOTS[0]])
        source = audit.earlier()[SLOTS[0]]
        trace = row['field']['deep_trace']
        self.assertTrue(audit.outcome(row,source)['intact'])
        # A brief loss of a shallow contact cannot be concealed by its later return.
        shallow = next(k for k,v in trace[4]['psm1']['depths'].items() if v<1.)
        del trace[4]['psm1']['depths'][shallow]
        result = audit.outcome(row,source)
        self.assertFalse(result['intact'])
        self.assertIn(int(shallow),result['loss']['psm1'])
        trace[3]['outward_mm'][0] += .02
        with self.assertRaises(ValueError):
            audit.outcome(row,source)
