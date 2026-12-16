"""Preserve optical switching, measured controller times and every paired decision."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_joint_review as live
from run_phase4_joint_review import read,sha,grade


class JointReview(unittest.TestCase):
    def test_bindings_are_scoped(self):
        def state():
            return live.prior.OUT,live.prior.LUA,live.station.visit,live.optical.channel
        before = state()
        def fail(*args):
            self.assertIs(live.station.AFTER.optical.channel,live.pooled.channel)
            self.assertIs(live.grade.surface.audit.optical.channel,live.pooled.channel)
            if args[0]=='live':
                self.assertEqual(state(),(live.OUT,live.LUA,live.visit,live.pooled.channel))
            raise ValueError('injected')
        for key,mode in (('worker','live'),('predict','replay')):
            with patch.object(live.prior,key,fail),self.assertRaisesRegex(ValueError,'injected'):
                getattr(live,key)(mode,None)
            self.assertEqual(state(),before)

    def test_timer_slice(self):
        trial = SimpleNamespace(w=SimpleNamespace(timing={live.MOTION:[7.]}),data={})
        def sample(trial,records):
            trial.data['pair' if records is not None else 'second'] = {}
            trial.w.timing[live.MOTION].extend([.05,.06])
            if records is None:
                raise ValueError('refused')
        with patch.object(live,'VISIT',sample):
            live.visit(trial,[])
            with self.assertRaisesRegex(ValueError,'refused'):
                live.visit(trial)
        for key in ('pair','second'):
            self.assertEqual(trial.data[key]['ecm_seconds'],[.05,.06])

    def test_shortened_clock(self):
        timing = read(live.HOME/live.ID/'audit/scores.json')[live.SLOTS[0]]['binding']['timing']
        for key in ('controller','exposure','narrow','monitor','station','other'):
            bad = deepcopy(timing)
            bad['account_ms'][key] -= .01
            with self.assertRaisesRegex(ValueError,'different timing'):
                live.assert_account(bad)
        bad = deepcopy(timing)
        bad['ecm_seconds'][0] = 0.
        with self.assertRaisesRegex(ValueError,'different timing'):
            live.assert_account(bad)

    def test_published_transactions(self):
        folder = live.HOME/live.ID
        audit = folder/'audit'
        plan,lock,scores,report = (read(audit/(name+'.json')) for name in ('start','lock','scores','summary'))
        batch = read(folder/'registration.json')
        raw = read(folder/'lock.json')
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(sha(live.prior.SPEC),batch['binding']['aligned_source'])
        self.assertEqual(sha(live.BASE/'audit/summary.json'),batch['binding']['aligned_report'])
        self.assertEqual(read(live.SPEC),batch['binding'])
        self.assertEqual(plan['protocol'],batch['binding'])
        self.assertEqual(plan['sources'],batch['acquisition_sources'])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(len(plan['sources']),881)
        self.assertEqual(sha(live.HOME/live.prior.candidate.ID/'summary.json'),batch['binding']['replay'])
        self.assertEqual(batch['binding']['post_response'],dict(gain_rgb=[.41,.41,.37],far=.20,phase='p11'))
        self.assertEqual(sha(live.pooled.PROFILE),batch['binding']['pooled_profile'])
        self.assertEqual(sha(live.HOME/live.transfer.ID/'summary.json'),batch['binding']['projection'])
        self.assertEqual(sha(live.transfer.PROOF/'summary.json'),batch['binding']['transfer'])
        parent = read(live.BASE/'registration.json')
        compiled = live.HOME/live.prior.prior.wide.ID/'build/summary.json'
        self.assertEqual(sha(compiled),batch['binding']['build'])
        self.assertEqual(read(compiled)['binary'],batch['module'])
        self.assertEqual(read(compiled)['script'],batch['shutter'])
        self.assertEqual(batch['binding']['views'],{k:list(v) for k,v in live.camera.VIEWS.items()})
        for k in ('controllers','station','review','shutter','module'):
            self.assertEqual(batch[k],parent[k],k)
        for k,v in parent['binding'].items():
            if k not in ('id','seed_base'):
                self.assertEqual(batch['binding'][k],v,k)
        self.assertEqual(sha(folder/'registration.json'),raw['registration.json'])
        self.assertEqual(sha(folder/'outcomes.json'),raw['outcomes.json'])
        self.assertEqual(sha(folder/'lock.json'),plan['lock'])
        self.assertEqual(plan['lock'],report['physical'])
        self.assertEqual(sha(audit/'start.json'),lock['start'])
        self.assertEqual(sha(audit/'lock.json'),report['lock'])
        self.assertEqual(sha(audit/'scores.json'),report['scores'])
        self.assertEqual(list(scores),live.SLOTS)
        self.assertFalse(any(report[k] for k in ('qualification','new_families','cut_authority','advance_authority')))
        for k,v in grade.surface.summarize(scores).items():
            self.assertEqual(report[k],v,k)
        baseline = read(live.CLOCKS/'summary.json')
        self.assertEqual(live.statistics(scores,baseline),report['pipeline'])
        for slot in scores.values():
            for role,key in grade.ROLES:
                if not slot[key]:
                    continue
                row = slot[key]
                timing = row['timing']
                packets = timing['station_reads']
                self.assertEqual(len(packets),5+int(row['accepted']))
                self.assertEqual(live.station.receipts([dict(packet=r) for r in packets],row.get('stamp',packets[0]['stamp'])),packets)
                main = timing['main_ms']
                self.assertAlmostEqual(sum(main.values()),timing['wall'])
                live.assert_account(timing)
                self.assertLessEqual(sum(r['total_ns'] for r in packets)*1.e-6+sum(row['acquisition_ms']),
                                     timing['wall'])
        self.assertEqual(sha(audit/'summary.json'),'2027e9a48375deaab1675bff58691e2ec40a96e5219b242290e9290f85ea6c37')
        self.assertEqual(report['closed_prefix']['support_steps'],996)
        self.assertEqual(report['closed_prefix']['replayed'],32)
        self.assertEqual(report['verified_bites'],4)
        self.assertEqual(report['retraced'],12)
        self.assertEqual(report['second_matched'],4)
        self.assertEqual(report['second_accepted'],4)
        self.assertEqual(report['second_verified'],4)
        self.assertEqual(report['verified'],4)
        self.assertEqual(report['arrived'],4)
        self.assertTrue(report['bite_passed'] and report['review_passed'])
        self.assertFalse(report['passed'])
        for slot in scores.values():
            opening = slot['opening']
            self.assertTrue(opening['matched'] and opening['accepted'] and opening['observed'])
            self.assertLessEqual(opening['coarse_mm'],.4)
            self.assertEqual(opening['passed'],opening['tip_mm']<.05)
        self.assertEqual(report['pipeline']['timely'],0)
        station = report['pipeline']['station']
        self.assertEqual(station['guards'],48)
        self.assertEqual(station['compared'],16)
        self.assertTrue(station['verified'])
        windows = report['pipeline']['windows']
        self.assertTrue(windows['matched'])
        self.assertEqual(windows['current']['visits'],8)
        self.assertEqual(windows['current']['wall'],report['pipeline']['wall'])
        self.assertGreater(windows['current']['wall']['min'],200.)
        for row in scores.values():
            self.assertTrue(row['bite']['exact_three'] and row['bite']['passed'])
            result = row['second']
            self.assertEqual(result['wide'],'BELOW_CERT')
            self.assertEqual(result['narrow'],'BELOW')
            self.assertTrue(result['accepted'] and result['passed'] and result['matched'])
            self.assertEqual(result['prefix'],3)
            self.assertLessEqual(result['interval_mm'][0],3.)
            self.assertGreaterEqual(result['interval_mm'][1],3.)
            self.assertLessEqual(max(abs(result[k]-3.) for k in ('wide_mm','narrow_mm')),.8)
            self.assertEqual(row['bite']['edges']['newly_dead_edges'],6)
            self.assertEqual(row['support']['steps'],249)
            for arm,minimum in (('psm1',2),('psm3',4)):
                self.assertGreaterEqual(row['support'][arm]['min_deep_nodes'],minimum)
                self.assertGreaterEqual(row['support'][arm]['deepest_mm'],2.5)
        tampered = deepcopy(scores)
        first,second = (tampered[n]['binding']['timing']['station_reads'][0] for n in live.SLOTS[:2])
        second['nonce'] = first['nonce']
        with self.assertRaisesRegex(ValueError,'reused transaction'):
            live.statistics(tampered,baseline)


if __name__=='__main__':
    unittest.main()
