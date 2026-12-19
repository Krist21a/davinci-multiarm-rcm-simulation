"""Synthetic shifts are checks on feature matching, not physical recovery trials."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn')]
import phase4_shaft_range_audit as study
from phase4_shaft_range_audit import reader,read,sha,HOME


class ShaftRange(unittest.TestCase):
    def features(self):
        mask = np.zeros((200,300),bool)
        mask[60:130,85:220] = True
        rng = np.random.default_rng(971)
        return dict(mask=mask,gray=rng.random(mask.shape,dtype=np.float32)*255,
                    depth=.092,box=[73,48,232,142])

    def test_padding_and_edges(self):
        f = self.features()
        initial = f['gray'].copy()
        a = reader.translation(f,18)
        b = reader.translation(f,-18)
        self.assertFalse(a['gray'][:,:18].any() or b['gray'][:,-18:].any())
        np.testing.assert_array_equal(a['gray'][:,18:],initial[:,:-18])
        np.testing.assert_array_equal(b['gray'][:,:-18],initial[:,18:])
        np.testing.assert_array_equal(f['gray'],initial)
        self.assertIsNone(reader.translation(dict(f,box=[40,48,232,142]),-18))
        self.assertIsNone(reader.translation(None,0))
        with self.assertRaises(ValueError):
            reader.translation(f,19)

    def test_bidirectional_recovery_and_no_texture(self):
        f = self.features()
        axis = np.array([-1.,0.,0.])
        with patch.object(reader.eye,'RADIUS',24):
            for offset in (-15,15):
                other = reader.translation(f,offset)
                v = reader.estimate(f,other,axis)
                study.validate(v)
                self.assertAlmostEqual(v['mm'],-92.*offset/reader.eye.F,delta=.01)
                self.assertEqual(v['state'],'inward' if offset<0 else 'outward')
                self.assertLess(v['cycle_px'],.75)
            for target in (None,dict(f,gray=np.zeros_like(f['gray']))):
                self.assertEqual(reader.estimate(f,target,axis)['state'],'unresolved')
        self.assertEqual(reader.eye.RADIUS,9)

    def test_complete_natural_and_control_tables(self):
        p = HOME/study.ID
        self.assertEqual(sha(p/'summary.json'),'eb2bdf1a4e1ad6cf336152f37e996c3cc5b34d11420ccefd4068e54c74c5b9cd')
        self.assertEqual(sha(p/'lock.json'),'d75a78052580ccf3fce2b3273e980b4ff45314b54d1b89298d510a10ff80fb30')
        self.assertEqual(read(p/'start.json'),study.plan())
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        rows = read(p/'scores.json')
        s = study.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(s,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        for radius,v in s['results'].items():
            self.assertEqual((v['real'],v['pairs'],v['controls'],v['negatives']),(56,4,52,16))
            self.assertEqual(v['accepted'],0)
        self.assertEqual([v['correct'] for v in s['results'].values()],[55,55])
        self.assertEqual([v['accurate'] for v in s['results'].values()],[20,52])
        self.assertTrue(s['screen_for_large_motion'])
        self.assertEqual((s['lost'],s['new_wrong'],s['changed']),(0,0,0))
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        rows[study.SINGLE][study.SLOTS[0]]['results']['9']['shifted'].pop()
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
