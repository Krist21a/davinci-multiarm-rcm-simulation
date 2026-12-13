"""Development isolation, measured diversity, empirical calibration and denominators."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/learn'))
import phase4_narrow_models as models
from phase4_narrow_models import audit,blind,optics


def episode(band,partial):
    frames = []
    for i,n in enumerate((0,3,5,7,9)):
        residual = .01*(i-2)
        p = .95 if partial and i==4 else .05
        features = np.arange(16,dtype=float)-7.5
        mm = n+residual
        q = dict(initial=i==0,bound=True,previous_supported=i>1,prefix=n,
                 wall='FULL' if i else 'UNCUT',features=(features*p).tolist(),
                 probabilities={'current':p,'previous_current':.1+.8*p},
                 mm=mm if i else None,banks_mm=[mm-.03,mm+.03])
        if i==4 and partial:
            q.update(prefix=8,wall='PARTIAL')
        frames.append(dict(late=False,ms=50.,optical=q))
    return dict(key='synthetic',band=band,pair=True,actual='PARTIAL' if partial else 'FULL',sequence=frames)


def cases(n):
    return [episode(b,half) for b in range(4) for _ in range(n) for half in (False,True)]


class NarrowDevelopment(unittest.TestCase):
    def test_real_roster_has_no_known_loading_controls_or_split_leak(self):
        c = blind.cohorts()
        self.assertEqual([len(c[k]) for k in models.GROUP],[48,16,32])
        self.assertEqual(sorted(i for ids in c.values() for i in ids),list(range(96)))
        roster = blind.read(blind.PLAN)
        self.assertEqual(len(roster['jobs']),768)
        self.assertEqual(len({r['seed'] for r in roster['jobs']}),768)
        self.assertEqual(len({tuple(r['preload_um']) for r in roster['jobs']}),96)
        for cat in ('acquisition_sources','mechanical_sources'):
            for path,pin in roster[cat].items():
                self.assertEqual(blind.sha(ROOT/path),pin,path)

    def test_duplicates_compared_to_every_prior_cloud(self):
        a = np.zeros((14,24,3))
        b = a.copy()
        b[2,4,1] = .000002
        self.assertIsNone(audit.separation(b,[]))
        self.assertAlmostEqual(audit.separation(b,[a]),.002)
        self.assertEqual(audit.separation(b,[b,a]),0.)

    def test_train_both_contours_calibrate_and_replay(self):
        fit = models.fit(cases(48))
        for name,dim in zip(optics.NAMES,(16,48)):
            model = fit['models'][name]
            self.assertEqual(len(model['w']),dim)
            self.assertLess(optics.probability(model,np.zeros(dim)),.5)
        selected = models.select(cases(16),fit)
        self.assertTrue(selected['ready'])
        choice = selected['selection']
        self.assertEqual(choice['variant'],'current')
        rows = cases(32)
        for row in rows:
            for call in row['sequence']:
                q = call['optical']
                q.update(optics.decide(q,choice))
        self.assertTrue(models.validate(rows,choice,32,26,replay=True)['passed'])
        rows[-1]['sequence'][-1]['optical']['candidate'] = True
        with self.assertRaises(ValueError):
            models.validate(rows,choice,32,26,replay=True)

    def test_no_cherry_picked_eligibility_or_denominator(self):
        fit = dict(line=[1.,0.],models={})
        choice = models.select(cases(16),fit)['selection']
        for fault in ('timeout','partial','blind','history','missing','few_pairs','reference'):
            rows = cases(32)
            if fault=='timeout':
                rows[0]['sequence'][1].update(ms=200.001,late=True)
            elif fault=='partial':
                rows[1]['sequence'][-1]['optical']['probabilities']['current']=.01
            elif fault=='blind':
                for row in rows[:14:2]:
                    row['sequence'][-1]['optical']['bound']=False
            elif fault=='history':
                rows[0]['sequence'][3]['optical']['prefix']=5
            elif fault=='missing':
                rows.pop()
            elif fault=='few_pairs':
                for row in rows[:62]:
                    row['pair']=False
            else:
                rows[0]['sequence'][0]['optical']['bound']=False
            self.assertFalse(models.validate(rows,choice,32,26)['passed'],fault)
        rows = cases(16)
        rows[0]['sequence'][-1]['optical']['mm'] += .3
        self.assertFalse(models.select(rows,fit)['ready'])

    def test_head_recognition_separate_from_physical_veto(self):
        rows = cases(16)
        choice = models.select(rows,dict(line=[1.,0.],models={}))['selection']
        broken = deepcopy(rows[1])
        broken['sequence'][-1]['optical']['probabilities']['current']=.01
        report = models.classify(broken,choice,False)
        self.assertEqual(report['head'],'clean')
        self.assertFalse(report['candidate'])


if __name__=='__main__':
    unittest.main()
