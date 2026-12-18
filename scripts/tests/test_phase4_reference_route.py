"""Exercise the live and independent inner process selection, not only the outer wrapper."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_reference_route as study
from phase4_reference_route import route,paused,read,sha


class IntegratedRoute(unittest.TestCase):
    def test_inner_path_and_scope(self):
        before = paused.WORKER
        self.assertEqual(study.paths(),dict(v13=['phase4_paused_review_worker.py']*2,
                         combined=['phase4_reference_route_worker.py']*2))
        with route.development(),paused.development(),paused.distal.optical():
            self.assertEqual(study.channel()[1],route.WORKER)
        self.assertEqual(paused.WORKER,before)

    def test_sampling_evidence(self):
        good = dict(mode='axis',calls=1,rays=8,changed=6)
        reference = dict(reference=True,raw_action='UNCUT')
        route.verify(dict(reference,sampling=good))
        route.verify(dict(reference=False))
        for invalid in (None,dict(good,calls=2),dict(good,changed=9),dict(good,mode='nearest'),
                        dict(good,calls=0),dict(good,rays=True)):
            with self.assertRaises(paused.fsm.Stop):
                route.verify(dict(reference,sampling=invalid))
        with self.assertRaises(paused.fsm.Stop):
            route.verify(dict(reference=False,sampling=good))

    def test_original_lock(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'lock.json'),'910beaf61cdb162fc9233cee26082836f12ac6fd6b473a915bc64401e0f5450a')
        self.assertEqual(read(root/'start.json'),study.plan())
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
