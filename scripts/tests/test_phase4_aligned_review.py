"""Check the post-bite camera response and the independent paired review."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_aligned_review as live
from run_phase4_aligned_review import read,sha,grade


class AlignedReview(unittest.TestCase):
    def test_restore_on_failure(self):
        def state():
            return live.prior.OUT,live.prior.LUA,live.prior.CHANNEL,live.pipeline.wide_read
        initial = state()
        def fail(port,jobs):
            self.assertEqual(state(),(live.OUT,live.LUA,live.CHANNEL,live.wide_read))
            raise ValueError('injected')
        with patch.object(live.prior,'worker',fail),self.assertRaisesRegex(ValueError,'injected'):
            live.worker(None,None)
        self.assertEqual(state(),initial)
        self.assertEqual(live.POST.__globals__['K'],live.K)
        self.assertEqual(live.bind.host.K[:3],live.K[:3])
        self.assertEqual((live.bind.host.K[3],live.K[3]),(.30,.20))

    @staticmethod
    def packet():
        rgb = np.arange(512*512*3,dtype=np.uint8).reshape(512,512,3)
        z = np.linspace(0.,.299,512*512,dtype=np.float32).reshape(512,512)
        z[0,:3] = [.19999,.20,.20001]
        rgb.flags.writeable = z.flags.writeable = False
        return rgb,z

    def test_distinct_conversions(self):
        rgb,z = self.packet()
        result = live.replay_pixels(rgb,z)
        np.testing.assert_array_equal(result[1][0,:3],np.array([.19999,0.,0.],np.float32))
        with patch.object(live,'ORIGINAL',return_value='reference') as ref,patch.object(live,'POST') as post:
            self.assertEqual(live.wide_read(None,(rgb,z),(0,4),True,None),'reference')
            ref.assert_called_once_with(None,(rgb,z),(0,4),True,None)
            post.assert_not_called()
            _,digest,start,end = live.wide_read(None,(rgb,z),(1,13),False,None)
            self.assertLessEqual(start,end)
            self.assertEqual(digest,live.bind.host.optics.fingerprint(result))
            for a,b in zip(post.call_args.args[1],result,strict=True):
                np.testing.assert_array_equal(a,b)
                self.assertFalse(b.flags.writeable)
            for inputs,token in [((rgb,z),(1,12)),((rgb.copy(),z),(1,13))]:
                with self.assertRaisesRegex(ValueError,'unexpected post image'):
                    live.wide_read(None,inputs,token,False,None)
            post.assert_called_once()

    def test_replay_consumes_only_its_shutter(self):
        rgb,z = self.packet()
        packet = rgb,z,z>0.
        host = live.bind.host
        before = host.K
        def read_post(*args):
            self.assertEqual(host.K,live.K)
            return 'post'
        def exercise(exp,mode):
            self.assertIs(live.prior.CHANNEL,live.CHANNEL)
            self.assertIs(live.sensor.load(None,'park',1,'narrow',None,None),packet)
            self.assertIs(live.sensor.load(None,'entry',0,'wide',None,None),packet)
            color,depth,valid = live.sensor.load(None,'park',1,'wide',None,None)
            np.testing.assert_array_equal(valid,depth>0.)
            if mode=='unconsumed':
                return
            if mode=='duplicate':
                live.sensor.load(None,'park',1,'wide',None,None)
            mapped = live.bind.response.mapped(color.copy() if mode=='unbound' else color)
            inputs = mapped,depth.copy() if mode=='post image' else depth
            self.assertEqual(host.wide_read(None,inputs,(1,13),False,None),'post')
        with (patch.object(live.prior,'predict',exercise),patch.object(live.sensor,'load',return_value=packet),
              patch.object(host,'wide_read',read_post)):
            previous = live.prior.CHANNEL,live.sensor.load,live.bind.response.mapped,host.wide_read
            live.predict(None,'valid')
            for issue in ('unconsumed','duplicate','unbound','post image'):
                with self.subTest(issue=issue),self.assertRaisesRegex(ValueError,issue):
                    live.predict(None,issue)
                self.assertIs(host.K,before)
                self.assertEqual(previous,(live.prior.CHANNEL,live.sensor.load,live.bind.response.mapped,host.wide_read))

    def test_published_transactions(self):
        folder = live.HOME/live.ID
        audit = folder/'audit'
        plan,lock,scores,report = (read(audit/(name+'.json')) for name in ('start','lock','scores','summary'))
        batch = read(folder/'registration.json')
        raw = read(folder/'lock.json')
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(sha(live.prior.SPEC),batch['binding']['dual_source'])
        self.assertEqual(sha(live.BASE/'audit/summary.json'),batch['binding']['dual_report'])
        self.assertEqual(read(live.SPEC),batch['binding'])
        self.assertEqual(plan['protocol'],batch['binding'])
        self.assertEqual(plan['sources'],batch['acquisition_sources'])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(len(plan['sources']),854)
        self.assertEqual(sha(live.HOME/live.candidate.ID/'summary.json'),batch['binding']['replay'])
        self.assertEqual(batch['binding']['post_response'],dict(gain_rgb=[.41,.41,.37],far=.20,phase='p11'))
        parent = read(live.BASE/'registration.json')
        compiled = live.HOME/live.prior.wide.ID/'build/summary.json'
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
                self.assertEqual(live.prior.prior.receipts([dict(packet=r) for r in packets],row.get('stamp',packets[0]['stamp'])),packets)
                main = timing['main_ms']
                self.assertAlmostEqual(sum(main.values()),timing['wall'])
                motion = main['outbound']+main['returning']
                self.assertGreater(motion+main['expose'],200.)
                self.assertGreater(timing['wall']-main['expose'],200.)
                self.assertGreater(timing['wall']-motion,200.)
                self.assertLessEqual(sum(r['total_ns'] for r in packets)*1.e-6+sum(row['acquisition_ms']),
                                     timing['wall'])
        self.assertEqual(sha(audit/'summary.json'),'c7f52e5053d2985bc454c0d35777a289b00f74eea0483199861f4d6741713368')
        self.assertEqual(report['closed_prefix']['support_steps'],996)
        self.assertEqual(report['closed_prefix']['replayed'],32)
        self.assertEqual(report['verified_bites'],4)
        self.assertEqual(report['retraced'],12)
        self.assertEqual(report['second_matched'],4)
        self.assertEqual(report['second_accepted'],4)
        self.assertEqual(report['second_verified'],4)
        self.assertEqual(report['verified'],3)
        self.assertEqual(report['arrived'],4)
        self.assertFalse(report['bite_passed'] or report['review_passed'] or report['passed'])
        failed = [k for k,v in scores.items() if not v['opening']['passed']]
        self.assertEqual(failed,['probe_2_0'])
        for slot in scores.values():
            opening = slot['opening']
            self.assertTrue(opening['matched'] and opening['accepted'] and opening['observed'])
            self.assertLessEqual(opening['coarse_mm'],.4)
            self.assertEqual(opening['passed'],opening['tip_mm']<.05)
        self.assertAlmostEqual(scores[failed[0]]['opening']['tip_mm'],.05614567)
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
