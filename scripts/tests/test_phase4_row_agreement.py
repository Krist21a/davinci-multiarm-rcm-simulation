"""A shadow consistency check may abstain but must never imply a new motion."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_row_agreement as study
from phase4_row_agreement import HOME,sha,read


class Agreement(unittest.TestCase):
    def test_disjoint_missing_or_different_rows(self):
        point = dict(rows=[4,5,6])
        measures = {k:deepcopy(point) for k in study.MODES[1:4]}
        rays = {k:{str(r):[0.,float(r)] for r in point['rows']} for k in measures}
        full = [point,point]
        self.assertEqual(study.consensus(measures,rays,full),'supported')
        rays['earlier']['5'][0] = 1.
        rays['later']['5'][0] = -.5
        self.assertEqual(study.consensus(measures,rays,full),'rays')
        del rays['later']['5']
        self.assertEqual(study.consensus(measures,rays,full),'rays')
        measures['earlier']['rows'] = [4,6,7]
        self.assertEqual(study.consensus(measures,rays,full),'rows')

    def test_shift_direction_and_dispersion(self):
        m = dict(rows=[5,6,7],pair=[1,14],ref_mm=[10.,11.,12.],cur_mm=[10.,11.,12.])
        self.assertEqual(study.shifted(m,.15),'overstretch_veto')
        self.assertEqual(study.shifted(m,-.15),'would_pull')
        self.assertEqual(study.shifted(m,0.),'in_band')
        self.assertEqual(study.shifted(dict(m,cur_mm=[10.,10.,13.]),.15),'dispersion')
        self.assertEqual(study.shifted(dict(m,rows=[]),-.15),'missing')
        self.assertEqual(study.shifted(dict(m,cur_mm=[8.,11.,12.]),-.35),'missing')

    def test_shadow_cannot_promote_a_disagreement(self):
        p = HOME/study.ID
        self.assertEqual(sha(p/'summary.json'),'296ac77c790ae398bd2c7f9da1ca1441be2cb8913424f3eb8108149ca2eca9c2')
        self.assertEqual(sha(p/'lock.json'),'50d293de426f8066f0b77534cc9df29b59835c7a4e0aa2c8885039ee851c4ed1')
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(read(p/'start.json'),study.plan())
        rows = read(p/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(report,scores=sha(p/'scores.json'),lock=sha(p/'lock.json')))
        self.assertFalse(report['eligible'] or report['authority'] or report['qualification'])
        self.assertEqual(report['lost_correct'],[58,371])
        self.assertEqual(report['sections']['all']['count'],223)
        sample = rows[study.KEYS[-1]]['third_stage']
        self.assertFalse(sample['original'])
        self.assertGreater(sample['differences_px']['6'],2.5)
        case = sample['tests'][0]
        self.assertEqual(case['predicted']['self'],'would_pull')
        self.assertEqual(case['predicted']['agreement'],'in_band')
        self.assertEqual(set(case['actual'].values()),{'in_band'})
        case['predicted']['agreement'] = 'would_pull'
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
