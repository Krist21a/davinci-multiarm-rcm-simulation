"""Verify occupied public intervals, the four quarantined seeds and paired live accounting."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_guard_cost as live
from run_phase4_guard_cost import read,sha,grade,ranges


class GuardCosts(unittest.TestCase):
    def test_numeric_ranges(self):
        current = ranges.check_registration(live.SPEC)
        self.assertEqual(len(current),13)
        explicit = ranges.explicit(current)
        self.assertEqual(explicit['config/learn/phase4_narrow_development_v1.json'],(4150000,4150768))
        self.assertEqual(explicit['config/learn/phase4_projected_qualification_v3.json'],(4234000,4235600))
        for lo,hi in explicit.values():
            for start in (lo-3,lo,hi-1,hi-4):
                with self.assertRaisesRegex(ValueError,'explicit range'):
                    ranges.validate(start,4,{start},[(start,start+4)],explicit)
        for start in (99,113):
            ranges.validate(start,4,{start},[(start,start+4)],{'other':(103,113)})
        for seeds,spans in [({11,13},[(11,15)]),({11},[(11,15),(11,15)]),
                            ({11},[(11,15),(14,19)]),({11},[])]:
            with self.assertRaisesRegex(ValueError,'public stream'):
                ranges.validate(11,4,seeds,spans,{})
        with self.assertRaisesRegex(ValueError,'explicit range'):
            ranges.check_registration(ranges.REVIEW_SPEC)

    def test_monitor_costs(self):
        item = read(live.BASE/'audit/scores.json')[live.SLOTS[0]]['binding']['timing']
        count = len(item['station_reads'])
        total = round(item['account_ms']['monitor']*1.e6)
        names = ['phase4Snapshot','getRCMStats','tissueStats','tissueNodes',
                 'tissueConstraints','tissueConstraints']
        guards = [dict(sample=dict(calls=[[k,100] for k in names],ns=total//count+int(i<total%count)))
                  for i in range(count)]
        parts = live.costs(item,guards)
        self.assertAlmostEqual(sum(parts.values()),item['wall'])
        self.assertAlmostEqual(parts['snapshot'],count*100.e-6)
        for change in (lambda a:a.pop(),lambda a:a[1]['sample']['calls'].pop(),
                       lambda a:a[0]['sample']['calls'][0].__setitem__(1,-1),
                       lambda a:a[0]['sample']['calls'][0].__setitem__(1,total+1),
                       lambda a:a[1]['sample']['calls'].reverse()):
            variant = deepcopy(guards)
            change(variant)
            with self.assertRaises(ValueError):
                live.costs(item,variant)
        with self.assertRaises(ValueError):
            live.costs(dict(item,render_ms=item['wall']),guards)

    def test_published_costs(self):
        folder = live.HOME/live.ID
        audit = folder/'audit'
        batch,raw = (read(folder/(k+'.json')) for k in ('registration','lock'))
        plan,lock,scores,report = (read(audit/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(sha(audit/'summary.json'),'9a5d906f59161b1aa84a35d65bb81c88f3d4ce8418af1b4651e6af55baf7654e')
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(batch['explicit_ranges'],ranges.check_registration(live.SPEC))
        self.assertEqual(batch['prior_overlap'],ranges.quarantine())
        self.assertEqual(batch['binding'],read(live.SPEC))
        self.assertEqual(batch['binding'],plan['protocol'])
        self.assertEqual(batch['closed_stage']['seed_base'],4241000)
        self.assertEqual(batch['binding']['group_report'],sha(live.GROUP))
        self.assertEqual(batch['binding']['prior_review'],sha(live.BASE/'audit/summary.json'))
        self.assertEqual(plan['sources'],batch['acquisition_sources'])
        for key,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/key),pin,key)
        parent = read(live.BASE/'registration.json')
        for key in ('controllers','station','review','shutter','module'):
            self.assertEqual(batch[key],parent[key])
        for key,value in parent['binding'].items():
            if key not in ('id','seed_base'):
                self.assertEqual(batch['binding'][key],value,key)
        for k in ('registration.json','outcomes.json'):
            self.assertEqual(sha(folder/k),raw[k])
        self.assertEqual(sha(folder/'lock.json'),plan['lock'])
        self.assertEqual(sha(audit/'start.json'),lock['start'])
        self.assertEqual(report['physical'],plan['lock'])
        self.assertEqual(report['lock'],sha(audit/'lock.json'))
        self.assertEqual(report['scores'],sha(audit/'scores.json'))
        self.assertEqual(list(scores),live.SLOTS)
        for k,v in grade.surface.summarize(scores).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(live.statistics(scores,read(live.CLOCKS/'summary.json')),report['pipeline'])
        self.assertFalse(any(report[k] for k in ('qualification','new_families','cut_authority','advance_authority')))
        for slot in scores.values():
            for role,key in grade.ROLES:
                if not slot[key]:
                    continue
                t = slot[key]['timing']
                live.prior.assert_account(t)
                detail = t['detail_ms']
                self.assertAlmostEqual(sum(detail.values()),t['wall'])
                self.assertTrue(all(v>=0. for v in detail.values()))
                self.assertAlmostEqual(detail['render']+detail['other_exposure'],t['account_ms']['exposure'])
                self.assertAlmostEqual(sum(detail[k] for k in ('snapshot','rcm','monitor_reads','monitor_rest')),
                                       t['account_ms']['monitor'])
                self.assertEqual(len(t['station_reads']),5+int(slot[key]['accepted']))
            if slot['bite']:
                self.assertEqual(slot['support']['steps'],249)
                for arm in ('psm1','psm3'):
                    self.assertGreaterEqual(slot['support'][arm]['deepest_mm'],2.5)
        self.assertTrue(report['bite_passed'] and report['review_passed'])
        self.assertFalse(report['passed'])
        self.assertEqual(report['pipeline']['timely'],0)
        self.assertEqual(report['pipeline']['matched'],8)
        self.assertEqual(report['verified'],4)
        self.assertEqual(report['arrived'],4)
        self.assertEqual(report['verified_bites'],4)
        self.assertEqual(report['second_verified'],4)
        self.assertEqual(report['retraced'],12)
        for slot in scores.values():
            self.assertLess(slot['opening']['tip_mm'],.05)
            self.assertLess(slot['arrival']['tip_mm'],.05)
            self.assertTrue(slot['bite']['exact_three'] and slot['bite']['passed'])
            self.assertEqual(slot['bite']['edges']['newly_dead_edges'],6)
            self.assertEqual(slot['second']['prefix'],3)
            self.assertTrue(slot['second']['matched'] and slot['second']['accepted'])
            self.assertLessEqual(slot['second']['interval_mm'][0],3.)
            self.assertGreaterEqual(slot['second']['interval_mm'][1],3.)


if __name__=='__main__':
    unittest.main()
