"""The deployable camera reader must match both frozen optical conditions."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_entry_occlusion_worker as study
from phase4_entry_occlusion_worker import HOME,sha,read

P = HOME/study.ID
PIN = '6b625c5ceb15e20fade252c3af9601f6a69ea68bb8778d6cc01fcd248ad66b4a'


class SinglePass(unittest.TestCase):
    def test_images(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        self.assertEqual(study.plan(study.PIN),read(P/'start.json'))
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=sha(P/'scores.json')))
        rows = read(P/'scores.json')['rows']
        s = study.summarize(rows)
        self.assertEqual(read(P/'summary.json'),dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
                                                    parent=sha(HOME/study.controls.ID/'summary.json')))
        self.assertEqual(s['samples'],234)
        self.assertEqual(s['pairs'],468)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        k = next(iter(rows))
        for tag in ('open','advanced'):
            bad = deepcopy(rows[k])
            bad[tag]['outputs'][1] = 'x'*64
            result = study.summarize({**rows,k:bad})
            self.assertFalse(result['passed'])
            self.assertIn([k,tag],result['errors'])
