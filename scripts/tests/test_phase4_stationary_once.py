"""Regression checks for aperture computation lifetime and paired noisy evidence."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_stationary_once_replay as study
from phase4_stationary_once_replay import camera, prior, old, read, sha


class ShutterLifetime(unittest.TestCase):
    def setUp(self):
        self.inputs = tuple(np.zeros(3) for _ in range(3))
        for a in self.inputs:
            a.flags.writeable = False

    def test_equal_parameters_on_different_buffers_cannot_borrow_results(self):
        state = []
        def original(*args):
            state.append(args[-1])
            return {'vec':[1,2,3]}
        cached = camera.local(self.inputs,original)
        token = {}
        one = cached(*self.inputs,token)
        one['vec'][0] = 8
        self.assertEqual(cached(*self.inputs,token),{'vec':[1,2,3]})
        self.assertEqual(len(state),1)
        with self.assertRaises(ValueError):
            cached(*self.inputs,{})
        with self.assertRaises(ValueError):
            cached(self.inputs[0].view(),*self.inputs[1:],token)

    def test_new_call_sees_updated_shared_memory_and_restores_aliases_on_error(self):
        before = camera.tip.datum
        seen = []
        def invoke(arrays,constants):
            seen.append(camera.tip.datum)
            self.assertIs(camera.tip.datum,camera.blade.datum)
            if len(seen)==1:
                raise ValueError('missing support')
            return arrays[0][0]
        with self.assertRaisesRegex(ValueError,'missing support'):
            camera.observe(invoke,self.inputs,None)
        self.assertIs(camera.tip.datum,before)
        self.inputs[0].flags.writeable = True
        self.inputs[0][0] = 7.
        with self.assertRaises(ValueError):
            camera.observe(invoke,self.inputs,None)
        self.inputs[0].flags.writeable = False
        self.assertEqual(camera.observe(invoke,self.inputs,None),7.)
        self.assertIsNot(seen[0],seen[1])
        self.assertIs(camera.tip.datum,before)

    def test_result_comparison_detects_failed_or_changed_observation(self):
        obs = dict(pins=['1','2'],issue=None,result=dict(mode='open'),noise=dict(samples=5100))
        self.assertEqual(study.compare(obs,obs),'unchanged')
        self.assertEqual(study.compare(obs,dict(obs,result={})), 'changed')
        self.assertEqual(study.compare(obs,dict(obs,noise={})), 'changed')
        self.assertEqual(study.compare(obs,dict(obs,issue='late')),'changed')
        self.assertEqual(study.compare(dict(obs,issue='late'),obs),'previously_late')
        with self.assertRaises(ValueError):
            study.compare(obs,dict(obs,pins=['2','1']))


class PairedHistory(unittest.TestCase):
    def test_preserve_rejections_and_deadlines_in_every_registered_run(self):
        for directory,pin,late,seen in [
                (prior.HOME,'e8f2fbe0715930b7f6056ee4198bf1c9d733efc0a62b7a5883b1ceb75bf17295',0,0),
                (old.previous.HOME,'55037db60dda8beebcc873dad614bd7fb3ba3eb70edfaf4a3488239a3cf26204',26,166),
                (old.HOME,'13f9b62d9d9e6babc239d83c08d58d4c5d690d7f39b7a531635b1cb4941c9b12',4,188)]:
            summary = read(directory/'summary.json')
            self.assertEqual(sha(directory/'summary.json'),pin)
            self.assertFalse(summary['measurement_passed'])
            self.assertEqual(summary['digests'],seen)
            self.assertEqual(sha(directory/'lock.json'),summary['lock'])
            self.assertEqual(sha(directory/'start.json'),read(directory/'lock.json')['start'])
            self.assertEqual(sha(directory/'scores.json'),summary['scores'])
            rows = read(directory/'scores.json')
            self.assertEqual(len(rows),240)
            self.assertEqual(sum(x['issue']=='late' for x in rows),late)
            self.assertTrue(all(x['physical_ok'] for x in rows))
            self.assertEqual(sum(x['role']=='moved' and x['issue']=='color' for x in rows),48)
            self.assertTrue(all(summary[k]==v for k,v in study.summarize(rows).items()))

    def test_native_pixels_and_refusals_match_the_reference_on_all_inputs(self):
        check = read(old.HOME/'equivalence.json')
        self.assertEqual(sha(old.HOME/'equivalence.json'),'bc351706049be2f2ce76ad8e62da3253161da69f75fcae26a940b4b51fb39441')
        self.assertEqual(sha(old.SOURCE),read(old.SPEC)['source'])
        self.assertEqual(check['lock'],sha(old.HOME/'lock.json'))
        self.assertTrue(check['passed'])
        flat = sum(check['results'].values(),[])
        self.assertEqual(len(flat),240)
        self.assertTrue(all(x['ok'] for x in flat))
        self.assertEqual(sum(x.get('refusal')=='color' for x in flat),48)


    def test_local_readouts_match_all_earlier_successes_and_rejections(self):
        run = study.HOME
        summary = read(run/'summary.json')
        self.assertEqual(sha(run/'summary.json'),'582402e93de7f92b92e39bfceb3e8d2985195bcd17e6a376ba3d3a69fbcf9608')
        self.assertEqual(sha(run/'equivalence.json'),'ecea60386b95f4ab939f60e538e2f3233b3a18cc9e1a646eb66beedd167d4045')
        evidence = read(run/'equivalence.json')
        self.assertEqual(sha(run/'lock.json'),summary['lock'])
        self.assertEqual(sha(run/'start.json'),read(run/'lock.json')['start'])
        self.assertEqual(sha(run/'scores.json'),summary['scores'])
        self.assertEqual(evidence['lock'],summary['lock'])
        self.assertEqual(evidence['previous'],sha(old.HOME/'lock.json'))
        self.assertTrue(evidence['passed'])
        self.assertEqual(evidence['counts'],dict(unchanged=188,same_refusal=48,previously_late=4))
        kinds = [k for group in evidence['results'].values() for row in group for k in row]
        self.assertEqual(len(kinds),240)
        self.assertEqual({k:kinds.count(k) for k in set(kinds)},evidence['counts'])
        rows = read(run/'scores.json')
        self.assertEqual(len(rows),240)
        self.assertTrue(all(x['physical_ok'] and x['ok'] and x['ms']<=200 for x in rows))
        self.assertEqual(sum(x['role']=='moved' and x['issue']=='color' for x in rows),48)
        stable = [x for x in rows if x['role']!='moved']
        self.assertEqual(len(stable),192)
        self.assertTrue(all(x['same'] and x['shift_mm']==0 and x['issue'] is None
                            and x['noise']['nearest_m']>0.295 for x in stable))
        self.assertTrue(summary['measurement_passed'])
        self.assertTrue(all(summary[k]==v for k,v in study.summarize(rows).items()))
        for key in ('closure_authority','online','qualification','new_families'):
            self.assertFalse(summary[key])

    def test_successful_measurements_do_not_establish_action_authority(self):
        diagnostic = read(study.HOME/'summary.json')['diagnostic']
        for results in diagnostic.values():
            self.assertEqual(set(results),{'0.0','0.025','0.0375','0.05'})
            for result in results.values():
                self.assertFalse(result['utility'])
                for step,counts in result['counts'].items():
                    self.assertEqual(sum(counts.values()),144 if step=='0.0' else 864)
        fused = diagnostic['combined']
        narrow = fused['0.025']['counts']
        self.assertEqual(narrow['0.0']['inside'],130)
        self.assertEqual(narrow['0.025']['false_inside'],2)
        self.assertEqual(narrow['0.075']['false_outside'],2)
        wide = fused['0.0375']['counts']
        self.assertEqual(wide['0.0']['inside'],28)
        self.assertTrue(all(c['false_inside']==c['false_outside']==0 for c in wide.values()))


if __name__=='__main__':
    unittest.main()
