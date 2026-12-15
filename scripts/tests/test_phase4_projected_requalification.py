"""Receipts and design checks without opening any unreleased scene or label."""
from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_projected_requalification as study
from phase4_projected_requalification import closed,read,sha,development,PART,experiment


class ProjectedInterruption(unittest.TestCase):
    def test_partial_group_is_never_in_the_denominator(self):
        note = read(study.NOTE)
        self.assertEqual(sha(study.NOTE),'039bd1b0d8bc2686d428bbef858b7047b341def0552ad72e30c3b10fc425e114')
        self.assertEqual(note['schedule'],sha(closed.PLAN))
        self.assertEqual(note['model'],sha(closed.MODEL))
        self.assertEqual(note['accounting'],sha(study.ACCOUNT))
        self.assertEqual(note['status'],'INCONCLUSIVE')
        self.assertFalse(any(note[k] for k in ('predicted','scored','qualified','retry','online','motion_authority')))
        self.assertEqual(note['stop']['phase'],'error')
        self.assertEqual(note['stop']['action'],'acquire')
        self.assertEqual(note['partial']['counted'],0)
        self.assertEqual(Counter(note['partial']['states'].values()),dict(completed=2,infrastructure_error=2))
        schedule = read(closed.PLAN)['groups'][PART]
        prefix = schedule[:note['partial']['family']]
        n = sum(len(r['jobs']) for r in prefix)
        pairs = sum(len(r['jobs']) == 8 for r in prefix)
        self.assertEqual((len(prefix),n,pairs),(138,744,48))
        self.assertEqual(note['sealed'],dict(families=138,paired=pairs,episodes=n,images=10*n,
                                             archives=276,bytes=10882578302))
        self.assertEqual(len(schedule)-len(prefix)-1,note['unattempted'])
        self.assertEqual(set(note['partial']['states']),set(schedule[138]['jobs']))

    def test_no_transfer_of_attempted_commands_or_adjustment_of_limits(self):
        spec = study.protocol()
        old = read(closed.PLAN)
        groups = read(development.PLAN)['groups']
        previous = old['groups'][PART]
        for k in ('criteria','stopping','allocation','scope','unchanged_qualification_rule','pilot_schedule'):
            self.assertEqual(spec[k],old['protocol'][k])
        rows = study.design(spec,previous,groups)
        actual = study.points(rows)
        original = study.points(previous)
        prior = development.pilot_points() | study.points([r for block in groups.values() for r in block])
        self.assertEqual(len(actual),300)
        self.assertFalse(actual & (prior | study.points(previous[:139])))
        self.assertEqual(len(actual-original),254)
        self.assertEqual(len(actual & study.points(previous[139:])),46)
        self.assertEqual(Counter(experiment.tangent(p) for p in actual|prior),
                         dict.fromkeys(experiment.modes().values(),50))
        self.assertEqual([r['family'] for r in rows],list(range(300)))
        self.assertEqual(Counter(len(r['jobs']) for r in rows),{4:200,8:100})
        self.assertEqual([j['seed'] for r in rows for j in r['jobs'].values()],list(range(4224000,4225600)))
        for j in range(4):
            values = [job['offset_mm'] for r in rows for k,job in r['jobs'].items() if k.startswith(f'probe_{j}_')]
            self.assertEqual(Counter(values),{.50:300,.36:100})
        self.assertEqual(len(old['sources']),144)
        self.assertTrue(all(sha(ROOT/k) == v for k,v in old['sources'].items()))

    def test_wait_before_starting_two_workers(self):
        n = study.LIMIT
        with (patch.object(study,'available',side_effect=[(n-1,n),(n,n-1),(n,n)]),
              patch.object(study.time,'sleep') as wait,patch.object(study,'ProcessPoolExecutor') as pool):
            study.limited_pool(4)
            pool.assert_called_once_with(max_workers=2)
            self.assertEqual(wait.call_count,2)
        with self.assertRaises(ValueError):
            study.limited_pool(3)


class RegisteredCohort(unittest.TestCase):
    def test_schedule_preserves_all_old_sources_and_the_same_classifier(self):
        import run_phase4_requalification as runner
        pin = 'd49a0a8227b3a4a7375419810cee50ec317edfabd20afd31832427b3dc36ee57'
        runner.verify(pin)
        old = read(closed.PLAN)
        reg = read(study.PLAN)
        self.assertEqual(len(reg['sources']),151)
        self.assertEqual(study.protocol(),reg['protocol'])
        self.assertTrue(all(reg['sources'][k] == h for k,h in old['sources'].items()))
        self.assertEqual(reg['sources'][closed.PLAN.relative_to(ROOT).as_posix()],sha(closed.PLAN))
        self.assertEqual(reg['sources'][study.NOTE.relative_to(ROOT).as_posix()],sha(study.NOTE))
        self.assertEqual(reg['protocol']['model'],sha(closed.MODEL))
        for k in set(old)-{'sources','groups','protocol'}:
            self.assertEqual(reg[k],old[k])
        self.assertEqual(list(reg['groups']),[PART])
        self.assertEqual(reg['groups'][PART],study.design(study.protocol(),old['groups'][PART],
                                                          read(development.PLAN)['groups']))
        with self.assertRaises(ValueError):
            runner.verify(sha(closed.PLAN))


class StagingPreflight(unittest.TestCase):
    def test_reserved_substring_is_rejected_before_scene_start(self):
        import phase4_projected_cohort as cohort
        import run_phase4_projected_cohort as runner
        base = Path('isolated')
        with patch.object(Path,'resolve',lambda p,**kwargs:p):
            with self.assertRaisesRegex(ValueError,'unexpected projection staging'):
                cohort.preflight(base/(study.ID+'_stage'))
            args = runner.paths(base,Path('build'),Path('height'))
            path = Path(args[args.index('--stage-dir')+1])
            self.assertEqual(path,base/cohort.protocol()['staging'])
            cohort.preflight(path)
        note = read(cohort.NOTE)
        self.assertFalse(any(note[k] for k in ('sealed','images','predicted','scored','qualified','retry')))
        self.assertEqual(set(note['empty_runs']),set(read(study.PLAN)['groups'][PART][0]['jobs']))

    def test_disjoint_commands_after_scene_staging_error(self):
        import phase4_projected_cohort as cohort
        import run_phase4_projected_cohort as runner
        runner.verify('191db84e3564658c2eefd3999449b47c21683d6a70c12f9ee5c5373fe90f976b')
        reg = read(cohort.PLAN)
        spec = cohort.protocol()
        self.assertEqual(reg['protocol'],spec)
        self.assertEqual(reg['groups'],{PART:cohort.design(spec)})
        self.assertEqual(len(reg['sources']),158)
        self.assertTrue(all(reg['sources'][k] == h for k,h in read(study.PLAN)['sources'].items()))
        previous = read(closed.PLAN)['groups'][PART]
        empty = read(study.PLAN)['groups'][PART][:1]
        current = study.points(reg['groups'][PART])
        self.assertFalse(current & (study.points(previous[:139]) | study.points(empty)))
        self.assertEqual(len(current-study.points(previous)),253)
        self.assertEqual(len(current & study.points(previous[139:])),47)
        self.assertEqual(sum(len(r['jobs']) == 8 for r in reg['groups'][PART]),100)
        self.assertEqual(spec['model'],sha(closed.MODEL))
        self.assertEqual(spec['criteria'],read(closed.SPEC)['criteria'])
        self.assertEqual(spec['stopping'],read(closed.SPEC)['stopping'])


if __name__ == '__main__':
    unittest.main()
