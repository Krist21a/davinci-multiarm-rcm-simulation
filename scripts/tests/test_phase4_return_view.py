"""Extra image order, fail-closed behavior and repeat-file verification."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_return_replay as study
from phase4_return_replay import fresh, capture, seq


class Reader:
    def reset(self):
        pass

    def read(self,item):
        return dict(late=False,result=dict(item,bound=True),ms=1.)


def measurement(digest,prefix=3):
    return dict(digest=digest,jaw='closed',mode='measured',
                landmark=dict(prefix=prefix,cross_checked=False,point_m=[0.,0.,.15]))


class ReturnEvidence(unittest.TestCase):
    def setUp(self):
        self.host = fresh.ReturnSequence(Reader(),Reader())
        self.host.reset()
        self.enterContext(patch.object(fresh.packet,'packet',side_effect=lambda role,item:item))
        self.review = dict(prefix=3,head='unknown',wall='FULL',candidate=False,decision='UNKNOWN',digest='b')
        self.host.read('work',0,measurement('a'))
        self.host.read('review',1,self.review)

    def refused(self,role,t,item):
        with self.assertRaises(fresh.packet.InvalidExposure):
            self.host.read(role,t,item)
        self.assertTrue(self.host.stopped)
        with self.assertRaises(fresh.packet.InvalidExposure):
            self.host.read('work',t+1,measurement('e'))

    def test_return_does_not_replace_the_preopening_view(self):
        current = measurement('c')
        call = self.host.read('return',2,current)
        self.assertTrue(call['matched_return'])
        self.assertFalse(call['agreement'])
        self.assertEqual(self.host.returned,3)
        current['landmark']['point_m'][0] = 10.
        after = self.host.read('work',3,measurement('d'))
        self.assertTrue(after['agreement'])
        self.assertEqual(after['observation']['landmark']['point_m'][0],0.)
        self.assertIsNone(self.host.returned)
        self.assertIsNone(self.host.parked)
        self.assertIsNone(self.host.reviewed)

    def test_no_skipped_return(self):
        self.refused('work',2,measurement('c'))

    def test_no_foreign_progress(self):
        self.refused('return',2,measurement('c',5))

    def test_old_frame_cannot_be_restamped(self):
        self.refused('return',2,measurement('a'))

    def test_fresh_frame_needs_a_later_timestamp(self):
        self.refused('return',1,measurement('c'))

    def test_cannot_repeat_return(self):
        self.host.read('return',2,measurement('c'))
        self.refused('return',3,measurement('d'))

    def test_cannot_open_early(self):
        self.host.read('return',2,measurement('c'))
        self.refused('work',3,dict(digest='d',mode='open',jaw='open',landmark=None,chart=None))

    def test_no_prefix_change_before_opening(self):
        self.host.read('return',2,measurement('c'))
        self.refused('work',3,measurement('d',5))

    def test_new_episode_drops_incomplete_measurements(self):
        self.host.read('return',2,measurement('c'))
        self.host.reset()
        self.assertIsNone(self.host.returned)
        self.refused('return',3,measurement('d'))

    def test_26_exposures_use_original_stamps_and_complete_order(self):
        self.assertEqual([x for x in study.ORDER if x not in study.NEW],seq.ORDER)
        self.assertEqual(len(set(study.ORDER)),26)
        for i,k in enumerate(study.NEW):
            self.assertEqual(study.ORDER[6*i:6*i+5],
                             [study.reach.GROUPS[i][0],f'{2*i+1:03}_review',k,*study.reach.GROUPS[i][1:]])
        self.assertEqual(study.ORDER[-1],'009_review')


class IndependentCopies(unittest.TestCase):
    def test_changed_byte_is_never_eligible_to_be_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old,new = root/'old',root/'new'
            log = {}
            for folder in (new,old):
                for sub,n in (('',10),('aux',12)):
                    (folder/sub/'scoring').mkdir(parents=True)
                    info = log if not sub else log.setdefault('aux',{})
                    info.update(captures={},scoring_sidecars={})
                    for j in range(n):
                        key = f'{j:03}_work'
                        for directory,group in (('','captures'),('scoring','scoring_sidecars')):
                            file = folder/sub/directory/(key+'.npz')
                            file.write_bytes((key+directory).encode('ascii'))
                            info[group][key] = dict(sha256=capture.sha(file))
            self.assertEqual(len(capture.duplicates(new,old,log)),44)
            with self.assertRaises(ValueError):
                capture.duplicates(old,old,log)
            changed = new/'aux/scoring/011_work.npz'
            changed.write_bytes(b'X'+changed.read_bytes()[1:])
            with self.assertRaises(ValueError):
                capture.duplicates(new,old,log)
            self.assertEqual(len(list(new.rglob('*.npz'))),44)
            self.assertEqual(len(list(old.rglob('*.npz'))),44)


if __name__=='__main__':
    unittest.main()
