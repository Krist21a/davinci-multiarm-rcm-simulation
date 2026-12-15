"""Never substitute a stale iterate for a converged current measurement."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_open_convergence_replay as study
from phase4_open_convergence_replay import HOME, fit, camera, trial, read, sha

sensor = fit.sensor


class SameFrame(unittest.TestCase):
    def solve(self,changes):
        values = iter(changes)
        history = []
        def apply(height):
            history.append(height)
            return next(values),dict(reports=len(history))
        answer,report = sensor.solve(apply,.25)
        self.assertEqual(report['reports'],report['iterations'])
        self.assertEqual(report['last_changes_mm'],changes[len(history)-2:len(history)])
        self.assertAlmostEqual(answer,sum(changes[:len(history)]))
        return report['iterations']

    def test_at_least_three_updates_and_two_stable(self):
        self.assertEqual(self.solve([0.,0.,0.]),3)
        self.assertEqual(self.solve([.1,.01,.009,-.009]),4)
        self.assertEqual(self.solve([.1,.006,.03,.003,.002]),5)
        self.assertEqual(self.solve([-.2859,.09663,-.03089,.01089,-.00405,.00131]),6)
        self.assertEqual(self.solve([-.28479,.10007,-.0364,.01354,-.00584,.00261]),6)
        self.assertEqual(self.solve([.02,-.02]*3+[.001,.001]),8)

    def test_overshoot_or_exhaustion_cannot_return_last_height(self):
        for moves in ([.2,.26,-.20,.001,.001],[.01]*8,[.03,-.03]*4,[float('nan')]):
            with self.assertRaises(ValueError):
                self.solve(moves)

    def test_a_failed_support_check_is_not_retried(self):
        counter = []
        def lose_visibility(height):
            counter.append(height)
            if len(counter)==2:
                raise ValueError('no valid near support')
            return 0.,{}
        with self.assertRaises(ValueError):
            sensor.solve(lose_visibility,.25)
        self.assertEqual(len(counter),2)

    def test_intercept_and_earlier_failures_bound(self):
        self.assertEqual(read(HOME/'start.json'),fit.registration())
        self.assertEqual(sha(HOME/'fit.json'),camera.PIN)
        self.assertEqual(sha(HOME/'start.json'),read(camera.FIT)['start'])
        self.assertEqual(camera.calibration()[0],study.local.camera.calibration()[0])
        self.assertLess(read(camera.FIT)['worst_mm'],.05)
        with patch.object(camera,'PIN','0'*64), self.assertRaises(ValueError):
            camera.calibration()


class Transfer(unittest.TestCase):
    def test_every_shutter_is_bound_supported_and_converged(self):
        root = HOME.parent/'phase4_open_convergence_transfer_v1'
        self.assertEqual(sha(root/'summary.json'),'67d0ef77722cc64c7cc6f22b8fdc9aaf38158c70265790e5eaf57071cf128874')
        result = read(root/'summary.json')
        self.assertTrue(result['passed'] and result['posthoc'])
        self.assertFalse(result['online'] or result['closure_authority'] or result['qualification']
                         or result['new_families'])
        self.assertEqual(result['digests'],288)
        self.assertEqual(result['lock'],sha(root/'lock.json'))
        self.assertEqual(result['scores'],sha(root/'scores.json'))
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        start = read(root/'start.json')
        self.assertEqual(start['sources'],study.sources())
        self.assertEqual(start['previous'],read(fit.FAILED/'start.json'))
        groups = read(root/'scores.json')
        self.assertEqual(list(groups),trial.NAMES)
        for name,items in groups.items():
            n = 32 if name==trial.prior.off else 128
            self.assertEqual(len({(x['slot'],x['key']) for x in items}),n)
            self.assertEqual(result['groups'][name],trial.summary(items,n))
            for x in items:
                self.assertTrue(x['observed'] and x['passed'] and x['correct'] and x['ms']<=200.)
                self.assertEqual(set(x['errors_mm']),{'tip','relative','edge','diagonal','axial'})
                self.assertTrue(all(0.<=v<.05 for v in x['errors_mm'].values()))
                self.assertTrue(3<=x['iterations']<=8 and len(x['last_changes_mm'])==2)
                self.assertLess(max(map(abs,x['last_changes_mm'])),.010)
                self.assertTrue(min(x['near'])>=60 and sum(x['near'])>=240)
                self.assertTrue(min(x['inner'])>=500 and min(x['support'])>=1250)
                self.assertLess(max(x['local_scatter_mm']),.30)
        rows = sum(groups.values(),[])
        self.assertEqual(result['contrast'],trial.contrast(rows))
        self.assertTrue(all(x['n']==x['correct']==32 for x in result['contrast'].values()))
        self.assertEqual([x['iterations'] for x in groups['phase4_medial_pilot_v1']
                          if x['station']==3 and x['slot'].startswith('family_001/probe_0_')],[6,6])


if __name__=='__main__':
    unittest.main()
