"""Frozen PSM3 geometry is a proposal only. Validate inclusion, coordinates and ranking."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_right_footprint as study
import phase4_right_overlap_check as review
from phase4_right_footprint import sha,read


class RightFootprint(unittest.TestCase):
    def test_positions(self):
        grid = np.array(study.grid())
        self.assertEqual(len(grid),74)
        self.assertTrue(np.all(grid[:,0]>=2.5))
        self.assertLessEqual(np.max(np.linalg.norm(grid-study.CENTRE,axis=1)),.6+1.e-10)
        self.assertEqual(study.grid().count(study.CENTRE),1)

    def test_common_margin_requires_all_perturbations(self):
        def point(n):
            return dict(ids=list(range(n)),deep={str(i):.01 for i in range(n)})
        g = study.grid()
        data = {k:{s:[[point(2)]*len(study.SHIFTS) for _ in g] for s in study.PHASES}
                for k in study.CASES}
        self.assertIsNone(study.select(data)['alternative'])
        for group in data.values():
            for rows in group.values():
                rows[0] = [point(4)]*len(study.SHIFTS)
                rows[1] = [point(3)]*len(study.SHIFTS)
        data[study.CASES[-1]]['loaded'][0][-1] = point(2)
        selected = study.select(data)
        self.assertEqual((selected['eligible'],selected['alternative']['position_mm']),(1,g[1]))
        data[study.CASES[-1]]['loaded'][0].pop()
        with self.assertRaisesRegex(ValueError,'missing perturbations'):
            study.select(data)

    def test_right_inward_axis_and_footprint(self):
        u,v,n = np.eye(3)
        pose = np.column_stack((u,n,-v,np.zeros(3)))
        grid = np.array([[i*u+j*v for i in range(24)] for j in range(14)])*.001
        square = np.array([[19.8,5.8,0.],[20.2,5.8,0.],[20.2,6.2,0.],[19.8,6.2,0.]])*.001
        mesh = [(square+n*offset,np.array([[0,1,2],[0,2,3]])) for offset in (.0002,-.0002)]
        rows = study.footprint(grid,pose,mesh,u,v,np.array([[0.,0.],[1.,0.],[0.,1.],[-1.,0.]]))
        self.assertEqual([r['ids'] for r in rows],[[164],[163],[188],[165]])
        self.assertEqual(rows[-1]['deep'],{})
        self.assertAlmostEqual(rows[0]['deep']['164'],.0875)

    def test_projected_in_plane_drift(self):
        pose = np.eye(3,4)
        x = np.zeros((3,3))
        delta = np.array([.001,.002,.003])
        pose[:,3] = delta
        np.testing.assert_allclose(study.tangent(x+delta,pose),0.)
        np.testing.assert_allclose(study.tangent(x,pose),[[-1.,-3.]]*3)

    def test_per_snapshot_count_does_not_imply_continuity(self):
        def shifted(j):
            return dict(ids=[j,j+1,j+2],deep={str(k):.01 for k in range(j,j+3)})
        variants = [shifted(j) for j in range(len(study.SHIFTS))]
        data = {k:{s:[variants for _ in study.grid()] for s in study.PHASES} for k in study.CASES}
        replay = dict(choice=study.select(data),replay={'a':{'b':dict(terminal_mm=dict(
            original=.10,measured=.16))}})
        info = review.compare(data,replay)
        self.assertEqual(info['stages']['all']['common_three'],0)
        self.assertEqual(info['stages']['all']['each_three'],74)
        self.assertEqual(info['stages']['nominal']['common_three'],74)
        self.assertEqual(info['below_alarm'],1)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'03a5a04af1124808d22b782c5c9899b09fe75b4eac3ef4809b431932ec0f6e9c')
        self.assertEqual(sha(root/'lock.json'),'6878e86124315980a6701c36a7d2211ac080fa6b6d36920c3d469b49fdbd4344')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['tested'],report['eligible'],report['replays']),(74,0,16))
        self.assertIsNone(report['alternative'])
        self.assertFalse(report['authority'] or report['recommend_pilot'] or report['qualification'])
        self.assertEqual(sha(root/'sensitivity.json'),'3efac486430d81c7f48970d6ce2d500612ca76a158ca278480786faa44668743')
        counts = read(root/'sensitivity.json')
        self.assertEqual(counts['source'],sha(Path(review.__file__)))
        self.assertEqual(counts['parent'],sha(root/'summary.json'))
        self.assertEqual((counts['stages']['all']['best_common'],counts['stages']['all']['each_three']),(2,42))
        self.assertEqual(counts['below_alarm'],0)
