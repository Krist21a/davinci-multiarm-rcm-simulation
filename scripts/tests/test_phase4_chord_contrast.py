"""History integrity, sensitivity ablations and locked optical development controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_chord_contrast_audit as study
from phase4_chord_contrast_audit import guard,prior,read,sha,ROOT,HOME


def fixture():
    return {k:[11.,12.,13.] for k in (*guard.BASES,'now')}


def width():
    return {k:dict(cur_mm=[11.,12.,13.],ref_mm=[11.,12.,13.],pair=[1,14],rows=[5,6,7],
                   usable=True,action='in_band') for k in guard.BASES}


class ChordTests(unittest.TestCase):
    def test_require_all_six_same_current_rows(self):
        x = width()
        self.assertEqual(guard.history.history(x,[5,6,7]),fixture())
        for k,v in [('cur_mm',[11.,12.,13.01]),('ref_mm',[11.,12.,float('nan')]),('rows',[4,5,6]),
                    ('pair',[2,14]),('usable',False),('action','would_pull'),('ref_mm',[8.,10.,18.01])]:
            z = deepcopy(x)
            z['third_park'][k] = v
            with self.assertRaisesRegex(Exception,'unsupported exposure'):
                guard.history.history(z,[5,6,7])
        x.pop('third_post')
        with self.assertRaisesRegex(Exception,'unsupported exposure'):
            guard.evaluate(guard.history.history(x,[5,6,7]))

    def test_cut_order_and_fixed_loading(self):
        a = fixture()
        a['third_arrival'][1] += .25
        self.assertTrue(guard.evaluate(a)['accepted'])
        a['third_arrival'][0] += .25
        self.assertFalse(guard.evaluate(a)['accepted'])
        b = prior.perturb(fixture(),'ramp',-1,175)
        self.assertTrue(guard.history.screen(b)['recent'])
        self.assertFalse(guard.evaluate(b)['original'])

    def test_independent_ablation(self):
        a = fixture()
        a['now'] = [10.92,12.,13.08]
        x = guard.evaluate(a)
        self.assertTrue(x['original'] and x['guarded'])
        self.assertFalse(x['contrast'] or x['accepted'])
        b = fixture()
        b['third_park'] = [11.07,12.07,13.07]
        y = guard.evaluate(b)
        self.assertTrue(y['original'] and y['contrast'])
        self.assertFalse(y['guarded'] or y['accepted'])
        self.assertTrue(guard.evaluate(fixture())['accepted'])

    def test_signed_controls(self):
        for m in (prior,study):
            p = HOME/m.ID
            s = read(p/'summary.json')
            lock = read(p/'lock.json')
            self.assertTrue(s['screen'])
            self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
            self.assertEqual(sha(p/'start.json'),lock['start'])
            for k in ('scores','lock'):
                self.assertEqual(s[k],sha(p/(k+'.json')))
            for key,digest in read(p/'start.json')['inputs'].items():
                self.assertEqual(sha(ROOT/key),digest)
        self.assertEqual(study.PIN,sha(HOME/prior.ID/'summary.json'))
        self.assertEqual(prior.summarize(read(HOME/prior.ID/'scores.json'))['groups']['park'],
                         dict(n=77,histories=57,adverse=37,surface=0,local=6,joint=5,errors=0))
        s = study.summarize(read(HOME/study.ID/'scores.json'))
        self.assertEqual(s['targets'],2)
        self.assertEqual(s['tests']['single']['above_120'],
                         dict(n=192,original=6,contrast=2,guarded=1,accepted=0))
        for field,count,passed in [('all',672,103),('above_120',448,0)]:
            self.assertEqual(sum(x[field]['n'] for x in s['tests'].values()),count)
            self.assertEqual(sum(x[field]['accepted'] for x in s['tests'].values()),passed)
        self.assertEqual(s['tests'],read(HOME/study.ID/'summary.json')['tests'])


if __name__=='__main__':
    unittest.main()
