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



class SealedReturnEvidence(unittest.TestCase):
    def setUp(self):
        self.home = study.HOME
        self.summary = study.read(self.home/'reach/summary.json')
        self.data = study.read(self.home/'reach/scores.json')

    def test_chain_from_mechanical_reproduction_to_final_estimates(self):
        home = self.home
        optical,reach = home/'optical',home/'reach'
        self.assertEqual(study.sha(home/'finish.json'),'4090048f31ab937d9b582bdec083ba3ee55f6fe2d7c62c4637343825494e4b51')
        done = study.read(home/'finish.json')
        self.assertEqual(done['start'],study.sha(home/'start.json'))
        self.assertEqual(list(done['matched']),seq.SLOTS)
        for slot,pin in done['matched'].items():
            p = home/slot/'matched.json'
            self.assertEqual(study.sha(p),pin)
            self.assertEqual(len(study.read(p)['originals']),44)
        self.assertEqual(study.read(optical/'start.json')['finish'],study.sha(home/'finish.json'))
        for folder,key in ((optical,'optical'),(reach,'lock')):
            lock = study.read(folder/'lock.json')
            self.assertEqual(study.sha(folder/'lock.json'),self.summary[key])
            self.assertEqual(study.sha(folder/'start.json'),lock['start'])
            self.assertEqual(list(lock['files']),seq.SLOTS)
        self.assertEqual(study.read(reach/'start.json')['optical'],self.summary['optical'])
        self.assertEqual(study.read(optical/'lock.json')['negatives'],study.sha(optical/'negatives.json'))
        self.assertEqual(study.sha(reach/'scores.json'),self.summary['scores'])
        self.assertEqual(study.sha(reach/'summary.json'),'7ec242ecfc83e2eb8549ae93948caeb6b2c925b241c9ce404eb955b963e1560a')
        self.assertFalse(any(self.summary[k] for k in ('online','qualification','closure_authority','new_families')))

    def test_complete_exposures_reproduce_result_without_dropping_worse_estimates(self):
        controls = study.read(self.home/'optical/negatives.json')
        computed = study.summarize(self.data,controls)
        self.assertTrue(all(self.summary[k]==v for k,v in computed.items()))
        self.assertEqual(self.data['digests'],208)
        self.assertTrue(computed['passed'] and all(computed['negatives'].values()))
        self.assertEqual((computed['matched'],computed['ok'],computed['improved']),(32,32,17))
        rows = self.data['new']
        for row in rows:
            self.assertTrue(row['same_joints'] and row['agreement'] and row['ok'])
            self.assertLessEqual(row['ms'],200.)
            self.assertLess(row['estimate']['error_mm'],.05)
            self.assertLess(max(row['measurement'][k+'_mm'] for k in ('tip','target','vector')),.05)
        missed, = [x for x in rows if not x['previous_ok']]
        self.assertEqual((missed['slot'],missed['station']),('view_5',7))
        self.assertGreater(missed['previous_mm'],.05)
        self.assertLess(missed['estimate']['error_mm'],.024)
        worst = max(rows,key=lambda x:x['estimate']['error_mm'])
        self.assertEqual((worst['slot'],worst['station']),('view_0',5))
        self.assertGreater(worst['estimate']['error_mm'],worst['previous_mm'])
        self.data['new'].pop()
        with self.assertRaises(ValueError):
            study.summarize(self.data,controls)

    def test_posthoc_material_changes_match_both_exposures(self):
        import phase4_return_drift as drift
        p = self.home/'reach/drift.json'
        self.assertEqual(study.sha(p),'b65d08f8ca91c37390251f9c425f22e0114eab21e9674ded6f2301256c89bb1e')
        report = study.read(p)
        self.assertEqual(report['source'],study.sha(Path(drift.__file__)))
        self.assertEqual(report['summary'],study.sha(self.home/'reach/summary.json'))
        self.assertEqual(report['stats'],drift.summarize(report['rows']))
        self.assertEqual(report['stats']['reduced_drift'],31)
        for item,x in zip(self.data['new'],report['rows'],strict=True):
            self.assertEqual(x['error_mm'],item['estimate']['error_mm'])
            self.assertAlmostEqual(x['new_age_s'],.75)
            # The uncut baseline precedes the five post-closure hold steps.
            self.assertAlmostEqual(x['old_age_s'],3.25 if x['station']==3 else 3.5)
        report['rows'][0]['optical'][0] += .5
        with self.assertRaises(ValueError):
            drift.summarize(report['rows'])


if __name__=='__main__':
    unittest.main()
