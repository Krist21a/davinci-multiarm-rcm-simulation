"""Keep the dual-window transport scoped and verify the independent first-stroke replay."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_dual_window as live
from run_phase4_dual_window import read,sha,grade


class DualWindow(unittest.TestCase):
    def test_restore_on_failure(self):
        entry = live.prior.entry
        other = live.prior.AFTER
        channel = live.sensor.ADAPTER.run.__globals__
        def current():
            return (entry.roi,entry.camera,entry.build.BUILD,entry.build.SIZES,
                    other.script,other.camera,channel['channel'],live.prior.OUT)
        previous = current()
        def run(*args):
            self.assertEqual(current(),(live.narrow.shared,live.camera,live.build.BUILD,live.build.SIZES,
                             live.script,live.camera,live.CHANNEL,live.OUT))
            raise ValueError('injected')
        with patch.object(live.prior,'worker',run),self.assertRaisesRegex(ValueError,'injected'):
            live.worker(None,None)
        self.assertEqual(current(),previous)

    def test_published_transactions(self):
        folder = live.HOME/live.ID
        audit = folder/'audit'
        plan,lock,scores,report = (read(audit/(name+'.json')) for name in ('start','lock','scores','summary'))
        batch = read(folder/'registration.json')
        raw = read(folder/'lock.json')
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(sha(live.prior.SPEC),batch['binding']['station_source'])
        self.assertEqual(sha(live.BASE/'audit/summary.json'),batch['binding']['station_report'])
        self.assertEqual(read(live.SPEC),batch['binding'])
        self.assertEqual(plan['protocol'],batch['binding'])
        self.assertEqual(plan['sources'],batch['acquisition_sources'])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        parent = read(live.BASE/'registration.json')
        compiled = live.HOME/live.wide.ID/'build/summary.json'
        self.assertEqual(sha(compiled),batch['binding']['build'])
        self.assertEqual(read(compiled)['binary'],batch['module'])
        self.assertEqual(read(compiled)['script'],batch['shutter'])
        self.assertEqual(batch['binding']['views'],{k:list(v) for k,v in live.camera.VIEWS.items()})
        for k in ('controllers','station','review'):
            self.assertEqual(batch[k],parent[k],k)
        for k,v in parent['binding'].items():
            if k not in ('id','seed_base','views','build'):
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
                self.assertEqual(live.prior.receipts([dict(packet=r) for r in packets],row.get('stamp',packets[0]['stamp'])),packets)
                self.assertAlmostEqual(sum(timing['main_ms'].values()),timing['wall'])
                self.assertLessEqual(sum(r['total_ns'] for r in packets)*1.e-6+sum(row['acquisition_ms']),
                                     timing['wall'])
        self.assertEqual(sha(audit/'summary.json'),'a30be0fa5749143924ab8c63e327a5076ae44c747dfca244ee1a22537e6787bc')
        self.assertEqual(report['closed_prefix']['support_steps'],996)
        self.assertEqual(report['closed_prefix']['replayed'],32)
        self.assertEqual(report['verified_bites'],4)
        self.assertEqual(report['retraced'],12)
        self.assertEqual(report['second_matched'],4)
        self.assertEqual(report['second_accepted'],0)
        self.assertFalse(report['passed'] or report['review_passed'])
        self.assertEqual(report['pipeline']['timely'],0)
        station = report['pipeline']['station']
        self.assertEqual(station['guards'],44)
        self.assertEqual(station['compared'],16)
        self.assertTrue(station['verified'])
        windows = report['pipeline']['windows']
        self.assertTrue(windows['matched'])
        self.assertEqual(windows['current']['visits'],8)
        self.assertEqual(windows['current']['render_motion_late'],4)
        self.assertLess(windows['delta_ms'],0.)
        self.assertGreater(windows['current']['wall']['min'],200.)
        for row in scores.values():
            self.assertTrue(row['bite']['exact_three'] and row['bite']['passed'])
            self.assertEqual(row['second']['wide'],'UNKNOWN')
            self.assertEqual(row['second']['narrow'],'BELOW')
            self.assertFalse(row['second']['accepted'])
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
