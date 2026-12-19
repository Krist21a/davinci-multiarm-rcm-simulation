"""Independent surface witnesses, negative examples and sealed numerical summaries."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_closed_surface_witness as closed
from phase4_closed_surface_witness import screen,challenge,vision,HOME,ROOT,read,sha,NEW,STAGE


class SurfaceTest(unittest.TestCase):
    def records(self,module):
        root = HOME/module.ID
        report = read(root/'summary.json')
        self.assertEqual(report['scores'],sha(root/'scores.json'))
        self.assertEqual(report['lock'],sha(root/'lock.json'))
        for k,pin in read(root/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/k),pin)
        return read(root/'scores.json'),report

    def test_native_depth_holes_and_wrong_side_are_never_filled(self):
        rgb = np.zeros((180,180,3),np.uint8)
        z = np.zeros((180,180),np.float32)
        p = np.zeros((4,2,3))
        p[:,:,2] = .14
        p[:,:,:2] = (vision.tracking.K[2:]-90.)*.14/vision.tracking.K[:2]
        u = np.array([1.,0.,0.])
        for depth in (0.,.14):
            z.fill(depth)
            self.assertFalse(vision.sample((rgb,z,z>0.),p,(0.,0.),u,[4,5,6,7]).any())
        self.assertFalse(vision.agreed(p,p,[4,5,6]))
        p[:,0,0] += np.arange(4)*.001
        p[:,1,0] -= np.arange(4)*.001
        self.assertTrue(vision.agreed(p,p,[4,5,6]))
        q = p.copy()
        q[0,1,2] = 0.
        self.assertFalse(vision.agreed(p,q,[4,5,6]))

    def test_first_screen_is_insufficient_and_includes_sidewalls(self):
        results,x = self.records(screen)
        self.assertEqual(x,dict(screen.summarize(results),lock=x['lock'],scores=x['scores']))
        self.assertEqual((x['exposures'],x['unsafe'],x['unsafe_matched']),(37,14,0))
        self.assertEqual((x['stage'][NEW],x['stage'][screen.OLD],x['agreement']),(6,6,2))
        self.assertFalse(x['screen'] or x['authority'] or x['qualification'])
        for row in results[screen.OLD].values():
            self.assertFalse(row[screen.POST]['views'][0]['usable'])
        sample = results[NEW][closed.SLOTS[0]][STAGE]['views'][0]
        sample['paths'].pop()
        with self.assertRaises(ValueError):
            screen.summarize(results)

    def test_normal_left_alone_does_not_establish_a_normal_global_width(self):
        rows,x = self.records(challenge)
        self.assertEqual(x,dict(challenge.summarize(rows),lock=x['lock'],scores=x['scores']))
        self.assertEqual((x['fixtures'],x['unsafe'],x['unsafe_measured'],x['measured_origins']),(60,30,13,2))
        self.assertEqual((x['surface_false'],x['joint_false'],x['target_quiet']),(3,0,12))
        self.assertTrue(x['screen'])
        self.assertFalse(x['authority'] or x['qualification'])
        target = rows[NEW][closed.SLOTS[0]][0]
        target['motion']['bracket'] = False
        with self.assertRaises(ValueError):
            challenge.summarize(rows)

    def test_repeats_separated_and_motion_still_blocks_surface(self):
        rows,x = self.records(closed)
        schedule = {g:{n:[(r['tag'],r['tick']) for r in seq] for n,seq in group.items()}
                    for g,group in rows.items()}
        self.assertEqual(x,dict(closed.summarize(rows,schedule),lock=x['lock'],scores=x['scores']))
        self.assertEqual((x['images'],x['pairs'],x['geometries']),(52,40,13))
        self.assertEqual((x['adverse'],x['surface_only'],x['both'],x['false']),(24,7,0,0))
        self.assertEqual((x['new'],x['primary'],x['with_repeat']),(6,2,2))
        self.assertTrue(x['passed'])
        self.assertFalse(x['authority'] or x['qualification'])
        bad = deepcopy(rows)
        bad[NEW][closed.SLOTS[0]][0]['wide']['direction'] = False
        with self.assertRaises(ValueError):
            closed.summarize(bad,schedule)
        rows[NEW][closed.SLOTS[-1]].pop()
        with self.assertRaises(ValueError):
            closed.summarize(rows,schedule)
