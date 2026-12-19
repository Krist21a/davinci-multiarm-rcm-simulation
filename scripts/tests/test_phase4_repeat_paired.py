"""Keep paired re-executions separate from independent P1 trials."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_repeat_paired_v1 as exp
from run_phase4_repeat_paired_v1 import sha,read,HOME,previous,screen,evaluation,SLOTS


class Matched(unittest.TestCase):
    def test_protocol_scope(self):
        cfg = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(cfg['paired_score'],sha(HOME/previous.ID/'recovery/summary.json'))
        self.assertEqual(cfg['screen'],sha(HOME/screen.ID/'summary.json'))
        self.assertFalse(cfg['qualification'] or cfg['independent_trials'])
        self.assertEqual(cfg['slots'],read(previous.SPEC)['slots'])
        with exp.optics():
            self.assertIs(screen.optical.original.read,screen.optical.terminal.MEASURE)
            self.assertIsInstance(screen.optical.original.read,screen.optical.Sequence)
        self.assertIs(screen.optical.original.read,screen.optical.READ)

    def test_prior_decision_is_retained_even_when_remeasured(self):
        old = dict(reply=dict(current=dict(measurement=dict(action='missing'))),
                   ids=['a','b'],supplement=dict(accepted=False))
        new = dict(reply=dict(current=dict(measurement=dict(action='in_band'))),
                   ids=['a','b'],repeat=dict(accepted=True,rejected=old))
        def history(item):
            return dict(hold={},recovery=dict(observed=[]),cycles={'2':dict(hold=dict(third_confirm=item))})
        self.assertEqual(evaluation.decisions(history(new)),evaluation.decisions(history(old)))
        new['repeat']['rejected'] = dict(old,ids=['a','c'])
        self.assertNotEqual(evaluation.decisions(history(new)),evaluation.decisions(history(old)))

    def test_paired_evidence_and_matched_credit(self):
        p = HOME/exp.ID
        q = p/'recovery'
        self.assertEqual(sha(p/'lock.json'),'c4cca190682195f0219c98cb07d388e3bd0de0584d31eb2cc01db7c0cf33158e')
        self.assertEqual(sha(q/'lock.json'),'24b580250684f3129a9df95a2cdf89caffe358e01d780ad8431783ae356f771c')
        self.assertEqual(sha(q/'summary.json'),'87bafb025a05f937be91ac8c9e80cf612cce89c684eec6c31166fcb6394c059a')
        batch = read(p/'registration.json')
        self.assertEqual(sha(p/'registration.json'),read(p/'lock.json')['registration.json'])
        self.assertEqual(batch['binding']['relax_protocol']['paired'],read(exp.SPEC))
        self.assertEqual(batch['binding']['seed_base'],read(previous.SPEC)['seed_base'])
        for f in (exp.__file__,evaluation.__file__,screen.__file__,screen.optical.__file__):
            path = Path(f)
            self.assertEqual(sha(path),batch['acquisition_sources'][path.relative_to(exp.ROOT).as_posix()])
        rows = read(q/'scores.json')
        report = evaluation.summarize(rows,batch)
        self.assertEqual(read(q/'summary.json'),dict(report,scores=sha(q/'scores.json'),physical=sha(p/'lock.json'),
            lock=sha(q/'lock.json'),scorer=sha(Path(exp.independent.__file__)),
            timing=sha(Path(exp.independent.timing.__file__))))
        self.assertEqual([report[k] for k in ('matched','original_steps','original_images','steps','exact',
            'off_axis','incorrect_requests','verified','independent_trials')],[4,1899,137,1914,10,0,0,0,0])
        self.assertTrue(report['paired_effect'])
        self.assertFalse(report['passed'] or report['qualification'])
        self.assertEqual([rows[s]['prefix']['additional_steps'] for s in SLOTS],[0,0,0,15])
        trial = rows[SLOTS[-1]]
        t = trial['stationary']['third_confirm']
        self.assertEqual(t['tick'],500)
        self.assertTrue(t['verified'] and t['additional_motion'])
        self.assertEqual(trial['error'],'support refused at third_stage')
        self.assertEqual(trial['hold']['third_stage']['action'],'missing')
        self.assertFalse(trial['hold']['third_stage']['extra']['checks']['independent']['agrees'])
        t['additional_motion'] = False
        self.assertFalse(evaluation.summarize(rows,batch)['paired_effect'])
        t['additional_motion'] = True
        t['material']['second']['agrees'] = False
        with self.assertRaises(ValueError):
            evaluation.summarize(rows,batch)


if __name__=='__main__':
    unittest.main()
