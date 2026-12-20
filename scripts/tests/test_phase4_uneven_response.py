"""No fixture level, slot or material history enters the unequal optical forecast."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_uneven_response_audit as study
from phase4_uneven_response_audit import reader,trial,HOME,ROOT,sha,read


def pair(a,b):
    view = dict(estimate=[a,b],offsets=[a-b,a-b],side=reader.side(a-b))
    return dict(stable=True,views=[view,deepcopy(view)],side=view['side'],authority=False)


class UnevenResponseTests(unittest.TestCase):
    def test_continuous_distances(self):
        for a,b in [(1.54,1.01),(.89,1.21),(1.337,1.074)]:
            z = pair(a,b)
            p = reader.forecast(z)
            self.assertEqual(p['mm'],[min(a,1.5),b])
            self.assertFalse(p['authority'])
            self.assertEqual(p['moves']['independent'],[min(a,1.5),b-.1])
            for m,q in p['moves'].items():
                self.assertAlmostEqual(sum(q),sum(p['mm'])-.1)
                self.assertLessEqual(max(q),1.5)
                for k,err in study.ERR.items():
                    schedule = np.array(study.sequence(p,m,k))
                    delta = schedule[:,1:]
                    self.assertEqual(len(delta),33)
                    self.assertLessEqual(delta.max(),.05)
                    self.assertGreater(delta.min(),0.)
                    np.testing.assert_allclose(delta.sum(0),q+np.array(err)/1000.,atol=1.e-12)

    def test_refuse_inconsistent_views(self):
        for x in (None,pair(1.11,1.12),pair(1.5,.48),pair(1.8,1.48),
                  dict(pair(1.5,1.),stable=False),dict(pair(1.5,1.),side='unknown')):
            self.assertIsNone(reader.forecast(x))
        for change in ('opposed','moved','nonfinite','authority'):
            x = pair(1.5,1.)
            if change=='opposed':
                x['views'][0]['offsets'][1] = -.5
            elif change=='moved':
                x['views'][0] = pair(1.4,1.)['views'][0]
            elif change=='nonfinite':
                x['views'][1]['estimate'][0] = float('nan')
            else:
                x['authority'] = True
            with self.subTest(change=change),self.assertRaises(ValueError):
                reader.forecast(x)

    def test_keep_measured_prefix(self):
        w = SimpleNamespace(tcp=np.stack([np.stack([np.eye(3,4)]*2)]*415),u=np.array([1.,0.,0.]))
        w.tcp[353:,0,0,3] = np.linspace(0.,.0015,62)
        p = reader.forecast(pair(1.5,1.))
        steps = study.sequence(p,'independent','nominal')
        path = study.trajectory(w,steps)
        np.testing.assert_array_equal(path[:62],w.tcp[353:])
        self.assertEqual(path.shape,(234,2,3,4))
        self.assertAlmostEqual(path[62,0,0,3],.00145)
        self.assertAlmostEqual(path[-1,0,0,3],0.)
        self.assertAlmostEqual(path[-1,1,0,3],.0009)
        self.assertTrue((path[128:]==path[-1]).all())
        with self.assertRaises(Exception):
            study.trajectory(w,steps[::-1])
        with self.assertRaises(Exception):
            study.sequence(p,'independent','20_-20')


    def test_locked_evidence_and_counterfactuals(self):
        p = HOME/study.ID
        cfg = read(p/'start.json')
        s = read(p/'summary.json')
        rows = read(p/'scores.json')
        screen = HOME/trial.ID/'audit'
        self.assertEqual(sha(p/'start.json'),'967c397627c90440f860addb7267099c9e05fbf503fa962fa8896e17e75a9737')
        self.assertEqual(sha(p/'summary.json'),'751116d9a4cc7c228eecae7a3834e4b0dd131900f6949fba78cfc3c8ed1c7995')
        self.assertEqual(sha(p/'lock.json'),s['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(sha(p/'scores.json'),s['scores'])
        self.assertEqual(sha(screen/'summary.json'),s['screen'])
        self.assertEqual(sha(trial.SPEC),cfg['protocol'])
        self.assertEqual(cfg['modes'],list(reader.MODES))
        self.assertEqual(cfg['errors_um'],study.ERR)
        for k,v in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),v)
        a = read(screen/'summary.json')
        original = read(screen/'scores.json')
        for n,r in rows.items():
            self.assertEqual(r['prediction'],original[n]['observation']['prediction'])
            self.assertEqual(r['verified'],original[n]['verified'])
            self.assertEqual(r['plan'],reader.forecast(r['prediction']))
        report = study.summarize(rows,a)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertEqual(15*s['evaluated'],s['comparisons'])
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for n,row in rows.items():
            if 'profiles' not in row:
                continue
            for k,bad in [('travel_mm',[0.,0.]),('end',415),('exact',not row['profiles']['independent']['nominal']['exact'])]:
                changed = deepcopy(rows)
                changed[n]['profiles']['independent']['nominal'][k] = bad
                with self.subTest(field=k),self.assertRaises(Exception):
                    study.summarize(changed,a)
            break


if __name__=='__main__':
    unittest.main()
