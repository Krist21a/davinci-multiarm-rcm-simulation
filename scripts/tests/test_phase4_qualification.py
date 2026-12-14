"""Q4 fixed enrollment, per-family denominators and conservative refusal."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_narrow_qualification as q


def cases():
    def example(i,partial):
        return dict(key=f'{i}/{partial}',family=i,band=0,actual='PARTIAL' if partial else 'FULL',
                    matched=i<100,history=True,head='partial' if partial else 'clean',candidate=not partial,
                    terminal='UNKNOWN' if partial else 'TARGET_CANDIDATE',calls=5,worst_ms=200.)
    return [example(i,True) for i in range(300)]+[example(i,False) for i in range(100)]


class Qualification(unittest.TestCase):
    def test_failed_qualification_is_retained(self):
        d = q.HOME
        s = q.read(d/'summary.json')
        self.assertEqual(q.sha(d/'summary.json'),'4f11f4727b64ef307bbb4c7babfc9d2b673c6b91fe3563d05318d12f6da70c86')
        self.assertEqual(s['status'],'FAIL')
        self.assertTrue(s['physical_coverage'] and not s['qualification'] and not s['online'])
        self.assertEqual(s['schedule'],q.sha(d/'schedule.json'))
        self.assertEqual(s['scoring'],q.sha(d/'audit.json'))
        self.assertEqual(s['predictions'],q.sha(d/'lock.json'))
        self.assertEqual(q.read(d/'finish.json')['start'],q.sha(d/'start.json'))
        self.assertEqual(s['bands'],[q.scoring.band_result(s['cases'],j) for j in range(4)])
        self.assertEqual([b['misses'] for b in s['bands']],[1,2,3,0])
        self.assertEqual(s['mechanical']['support_steps'],1075200)
        self.assertEqual(q.sha(d/'refusals.json'),'d0bdb6acb7b369185d6150fce73e84e2c66dd5ec5588fa83e39941bbc6ea35a1')
        report = q.read(d/'refusals.json')
        self.assertEqual(report['source'],q.sha(ROOT/'scripts/analysis/phase4_qualification_refusals.py'))
        self.assertEqual(report['summary'],q.sha(d/'summary.json'))
        self.assertEqual(sum(x.get('difference_mm',0)>.45 for x in report['rows']),6)
        self.assertEqual(sum(x.get('bounds_mm',[0,10])[1]<9 for x in report['rows']),2)

    def test_registered_run(self):
        self.assertEqual(q.sha(q.PLAN),'74cad9c834751e9c26a72470a11104ddcb1b724d366547edc8f8a6c7fb11ca65')
        reg = q.read(q.PLAN)
        for path,pin in reg['sources'].items():
            self.assertEqual(q.sha(ROOT/path),pin,path)
        self.assertEqual(reg['jobs'],q.roster()['jobs'])

    def test_inventory(self):
        reg = q.roster()
        self.assertEqual([x['seed'] for x in reg['jobs']],list(range(4120000,4121600)))
        groups = [q.slots(reg,i) for i in range(300)]
        self.assertEqual(sum(len(g)==8 for g in groups),100)
        history = q.dev.history()[2]
        history.update(tuple(x['preload_um']) for x in q.read(q.dev.PLAN)['jobs'])
        used = set()
        for jobs in groups:
            point, = {tuple(r['preload_um']) for r in jobs.values()}
            self.assertNotIn(point,history|used)
            used.add(point)
            for band in q.BANDS:
                self.assertEqual(sorted(x['offset_mm'] for x in jobs.values() if x['band_m']==band),
                                 [.36,.5] if len(jobs)==8 else [.5])
        self.assertEqual(q.sha(q.dev.MODEL),reg['protocol']['model'])
        self.assertEqual(q.sha(q.PILOT/'summary.json'),reg['protocol']['shear'])

    def test_missing_partial_or_duplicated_physics_invalidates_bound(self):
        data = cases()
        decision = q.scoring.band_result(data,0)
        self.assertTrue(decision['passed'])
        self.assertAlmostEqual(decision['conditional_upper_95'],1-.05**(1/300))
        self.assertLess(decision['conditional_upper_95'],.01)
        for change in [dict(head='clean'),dict(head='unknown'),dict(family=157)]:
            sample = deepcopy(data)
            sample[200].update(change)
            report = q.scoring.band_result(sample,0)
            self.assertFalse(report['passed'])
            self.assertIsNone(report['conditional_upper_95'])
        self.assertFalse(q.scoring.band_result(data[1:],0)['passed'])

    def test_availability_latency_veto_and_clean_controls(self):
        data = cases()
        for change in [dict(candidate=True),dict(history=False),dict(worst_ms=200.01),dict(matched=False)]:
            sample = deepcopy(data)
            sample[1].update(change)
            self.assertFalse(q.scoring.band_result(sample,0)['passed'])
        for i in range(21):
            data[300+i].update(head='unknown',candidate=False,terminal='UNKNOWN')
            self.assertEqual(q.scoring.band_result(data,0)['passed'],i<20)


if __name__=='__main__':
    unittest.main()
