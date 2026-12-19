"""The shadow studies must retain false quiet counterexamples, vetoes and interval misses."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_signed_approach as study
from phase4_signed_approach import original,eye,read,sha,HOME,ROOT,NEW

RADII = read(HOME/original.ID/'start.json')['radii']


def measured(a,b,c):
    return dict(zip(eye.interval.SOURCES,[a,b,c],strict=True))


class Intervals(unittest.TestCase):
    def test_conditional_only_no_motion_authority(self):
        start = measured(.5,.5,.5)
        now = measured(.07,.07,.075)
        candidate = study.classify(start,now,RADII,[-.06,.04])
        self.assertTrue(candidate['changed'])
        self.assertFalse(candidate['authority'])
        self.assertEqual(candidate['original'],'unresolved')
        self.assertFalse(eye.classify(start,now,RADII,.06)['changed'])
        for before,current in ((None,now),(measured(-.2,-.2,-.2),now),
                               (measured(.5,.04,.5),now),(start,measured(None,.07,.07)),
                               (start,measured(.07,.07,.13)),(start,measured(.24,.3,.3))):
            self.assertFalse(study.classify(before,current,RADII,[-.06,.04])['changed'])
        for bad in ([-.03,-.01],[.01,.03],[float('nan'),.01],[-.01,float('inf')]):
            with self.assertRaises(ValueError):
                study.classify(start,now,RADII,bad)

    def test_archived_ablation(self):
        for module,pin in ((original,study.PIN),(study,'9fbb18150caf3edd4d83220034bc8534498d30d183aa9c8f8e7583ec6f1ed0ff')):
            root = HOME/module.ID
            self.assertEqual(sha(root/'summary.json'),pin)
            report = read(root/'summary.json')
            rows = read(root/'scores.json')
            self.assertEqual(report,dict(module.summarize(rows),scores=sha(root/'scores.json'),
                                        lock=sha(root/'lock.json')))
            self.assertFalse(report['authority'] or report['qualification'])
        self.assertFalse(report['stable'])
        for path,pin in read(HOME/original.ID/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/path),pin)
        self.assertEqual(sha(Path(study.__file__)),read(root/'start.json')['program'])
        all_rows = rows['all']
        self.assertEqual(sum(r['missed'] for r in all_rows),1)
        self.assertEqual(sum(r['changed'] and r['local']=='in_band' for r in all_rows),2)
        traps = [r for r in all_rows if r['agreement'] and r['label']!='quiet']
        self.assertEqual(len(traps),2)
        self.assertTrue(all(not r['changed'] and not r['returning'] for r in traps))
        for variant in rows.values():
            current = [r for r in variant if r['changed'] and r['series']==NEW]
            self.assertEqual(len(current),3)
            self.assertEqual(len({r['geometry'] for r in current}),2)
            self.assertEqual(sum(r['local']=='overstretch_veto' for r in current),1)
        altered = deepcopy(rows)
        next(r for r in altered['all'] if r['missed'])['missed'] = False
        with self.assertRaises(ValueError):
            study.summarize(altered)

    def test_recompute_without_using_current_geometry_to_predict(self):
        cfg = read(HOME/original.ID/'start.json')
        data = study.cohorts()
        trials = study.predict(data,cfg)
        for _,_,row in study.stream(data[NEW]):
            row['truth']['mm'] += 10.
        self.assertEqual(trials[NEW],study.predict(data,cfg)[NEW])
        self.assertEqual(read(HOME/study.ID/'scores.json')['all'],
                         study.grade(study.cohorts(),trials))


if __name__=='__main__':
    unittest.main()
