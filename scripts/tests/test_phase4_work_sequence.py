"""One-use target agreement in the complete historical camera sequence."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_work_sequence_replay as trial
from phase4_work_sequence_replay import HOME, optics, read, sha


class Reader:
    def reset(self):
        self.late = False

    def read(self,item):
        return dict(result=dict(item,bound=True),late=self.late,ms=201. if self.late else 1.)


def closed(digest,prefix,point):
    return dict(digest=digest,mode='measured',jaw='closed',
                landmark=dict(prefix=prefix,point_m=point,cross_checked=False))


def review(digest,prefix):
    return dict(digest=digest,prefix=prefix,wall='FULL' if prefix else 'UNCUT',
                head='unknown',candidate=False,decision='UNKNOWN' if prefix else 'UNCUT')


def no_target(digest,mode):
    return dict(digest=digest,mode=mode,jaw='open' if mode=='open' else 'closed',landmark=None,chart=None)


class Agreement(unittest.TestCase):
    def setUp(self):
        self.reader = Reader()
        self.host = optics.Sequence(self.reader,Reader())
        self.host.reset()
        # Keep the real timestamp, latching and timeout logic. Substitute only image packing.
        self.enterContext(patch.object(optics.packet,'packet',side_effect=lambda role,item:item))
        self.start = closed('a',3,[1.,0.,0.])
        self.fresh = closed('c',3,[2.,0.,0.])
        self.assertFalse(self.host.read('work',0,self.start)['agreement'])

    def pair(self):
        self.assertFalse(self.host.read('review',1,review('b',3))['agreement'])
        call = self.host.read('work',2,self.fresh)
        self.assertTrue(call['agreement'])
        self.assertEqual(call['observation']['landmark']['point_m'],[2.,0.,0.])
        self.assertIsNone(self.host.reviewed)
        self.assertIsNone(self.host.parked)

    def rejected(self,role,stamp,item):
        with self.assertRaises(optics.packet.InvalidExposure):
            self.host.read(role,stamp,item)
        self.assertTrue(self.host.stopped)
        with self.assertRaises(optics.packet.InvalidExposure):
            self.host.read('work',stamp+1,self.fresh)

    def test_no_carry_to_open_after_bite_or_terminal(self):
        self.pair()
        for stamp,item in enumerate([no_target('d','open'),no_target('e','tracking'),
                                     no_target('f','tracking')],3):
            self.assertFalse(self.host.read('work',stamp,item)['agreement'])
        self.assertFalse(self.host.read('review',6,review('g',9))['agreement'])
        self.rejected('work',7,closed('h',7,[3.,0.,0.]))
        self.host.reset()
        self.assertFalse(self.host.read('work',0,self.start)['agreement'])

    def test_preopening_must_match_review(self):
        self.host.read('review',1,review('b',3))
        self.rejected('work',2,closed('c',5,[2.,0.,0.]))

    def test_parked_must_match_review(self):
        self.rejected('review',1,review('b',5))

    def test_cannot_repeat_or_skip_review(self):
        self.rejected('work',1,self.fresh)
        self.host.reset()
        self.host.read('work',0,self.start)
        self.host.read('review',1,review('b',3))
        self.rejected('review',2,review('c',3))

    def test_same_pixels_never_prove_a_fresh_target(self):
        self.host.read('review',1,review('b',3))
        self.rejected('work',2,self.start)

    def test_disagreement_and_endpoint_never_enable_another_target(self):
        for item in [dict(review('b',3),wall='PARTIAL'),dict(review('b',3),candidate=True),
                     dict(review('b',3),head='clean'),review('b',9),review('b',True)]:
            self.host.reset()
            self.host.read('work',0,self.start)
            self.rejected('review',1,item)

    def test_delayed_work_reply_stops_both_readers(self):
        self.host.read('review',1,review('b',3))
        self.reader.late = True
        reply = self.host.read('work',2,self.fresh)
        self.assertTrue(reply['late'] and self.host.stopped)
        self.assertFalse(reply['bound'] or reply['agreement'])
        self.assertIsNone(reply['observation'])
        self.rejected('review',3,review('d',5))

    def test_stale_landmark_on_open_is_invalid(self):
        self.pair()
        self.rejected('work',3,dict(no_target('d','open'),landmark=self.fresh['landmark']))


class Archive(unittest.TestCase):
    def test_locked_scores_have_no_dropped_shutters(self):
        self.assertEqual(sha(HOME/'summary.json'),'57a184161f7e136df4f223647142a36845005aca538221fa2d7d362c06b18ff0')
        report = read(HOME/'summary.json')
        self.assertEqual(report['lock'],sha(HOME/'lock.json'))
        self.assertEqual(report['scores'],sha(HOME/'scores.json'))
        lock = read(HOME/'lock.json')
        self.assertEqual(lock['negatives'],sha(HOME/'negatives.json'))
        self.assertEqual(lock['start'],sha(HOME/'start.json'))
        start = read(HOME/'start.json')
        self.assertEqual(start['sources'],trial.sources())
        self.assertEqual(start['protocol'],read(trial.SPEC))
        self.assertEqual(list(lock['files']),trial.SLOTS)
        self.assertEqual(start['frames'],trial.ORDER)
        self.assertEqual(report['digests'],176)
        self.assertTrue(report['posthoc'] and report['passed'])
        self.assertFalse(report['online'] or report['closure_authority'] or report['qualification'])
        self.assertEqual(report['new_families'],0)
        self.assertEqual(report['negatives'],dict(repeat=True,time=True,shape=True,opaque=True))
        for k,n in [('work',136),('review',40)]:
            self.assertEqual(report['timing'][k]['n'],n)
            self.assertEqual(report['timing'][k]['late'],0)
        scores = read(HOME/'scores.json')
        self.assertEqual(list(scores),trial.SLOTS)
        for name,rows in scores.items():
            self.assertEqual([x['key'] for x in rows],trial.ORDER)
            self.assertEqual(report['slots'][name],trial.stats(rows))
            self.assertTrue(trial.stats(rows)['passed'])
            self.assertEqual([x['prefix'] for x in rows if x['agreement']],[0,3,5,7])
            for x in rows:
                self.assertTrue(x['ok'] and x['issue'] is None and 0.<=x['ms']<=200.)
                if x.get('mode') in ('measured','open'):
                    self.assertLess(max(x['tip_mm'],x['vector_mm']),.05)
                if x.get('mode')=='measured':
                    self.assertLess(x['target_mm'],.05)
                else:
                    self.assertNotIn('target_mm',x)
                    self.assertFalse(x['agreement'])

    def test_missing_last_or_failed_middle_frame_invalidates_trial(self):
        rows = read(HOME/'scores.json')['view_0']
        self.assertFalse(trial.stats(rows[:-1])['passed'])
        rows[8]['ok'] = False
        self.assertFalse(trial.stats(rows)['passed'])


if __name__=='__main__':
    unittest.main()
