"""Check the optical worker identity, unchanged task and independent physical audit."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_canonical_review as live
from run_phase4_canonical_review import read,sha,grade


class CanonicalReview(unittest.TestCase):
    def test_scoped_camera_worker(self):
        saved = live.ALIGNED.CHANNEL,live.ALIGNED.candidate.WORKER,live.prior.OUT,live.prior.LUA
        def verify(*args):
            self.assertEqual(live.ALIGNED.CHANNEL.__wrapped__.__globals__['W'],live.candidate.WORKER)
            self.assertEqual(live.ALIGNED.candidate.WORKER,saved[1])
            self.assertEqual((live.prior.OUT,live.prior.LUA),(live.OUT,live.LUA) if args[0]==24780 else saved[2:])
            raise RuntimeError('abort')
        with patch.multiple(live.prior,worker=verify,predict=verify):
            for f,args in ((live.worker,(24780,[])),(live.predict,(live,'pin'))):
                with self.assertRaisesRegex(RuntimeError,'abort'):
                    f(*args)
                self.assertEqual((live.ALIGNED.CHANNEL,live.ALIGNED.candidate.WORKER,
                                  live.prior.OUT,live.prior.LUA),saved)

    def test_registered_batch(self):
        folder = live.HOME/live.ID
        audit = folder/'audit'
        install = live.HOME/(live.ID+'_install')/'check.json'
        batch,raw = [read(folder/(k+'.json')) for k in ('registration','lock')]
        plan,lock,scores,report = [read(audit/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(audit/'summary.json'),'85d65c75a57166b21620b45a4582c62cbdb16fac32a6360400e03c5856677d99')
        self.assertEqual(sha(install),'dd707511fa521f71d8aa195ee5eff55c1f93b73c14eecdcca073f3c48d0184b5')
        self.assertTrue(read(install)['exited'])
        self.assertEqual(read(install)['start'],sha(folder/'registration.json'))
        self.assertEqual(read(install)['script'],raw['combined.lua'])
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        self.assertEqual(batch['shutter'],raw['combined.lua'])
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(batch['explicit_ranges'],live.ranges.check_registration(live.SPEC))
        self.assertEqual(batch['prior_overlap'],live.ranges.quarantine())
        self.assertEqual(batch['binding'],read(live.SPEC))
        self.assertEqual(batch['binding'],plan['protocol'])
        self.assertEqual(batch['closed_stage']['seed_base'],4241008)
        self.assertEqual(batch['binding']['camera_probe'],sha(live.prior.PROBE/'summary.json'))
        self.assertEqual(batch['binding']['control'],sha(live.prior.BASE/'audit/summary.json'))
        self.assertEqual(batch['binding']['resident_report'],sha(live.BASE/'audit/summary.json'))
        self.assertEqual(batch['binding']['calibration_report'],sha(live.REPLAY/'summary.json'))
        self.assertEqual(plan['sources'],batch['acquisition_sources'])
        for key,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/key),pin,key)
        parent = read(live.BASE/'registration.json')
        for key in ('controllers','station','review','module'):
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
                live.prior.JOINT.assert_account(t)
                self.assertAlmostEqual(sum(t['detail_ms'].values()),t['wall'])
                targets = t['targets']
                self.assertEqual(len(targets['proofs']),2)
                for i,kind in enumerate(live.KINDS):
                    item = targets['proofs'][i]
                    self.assertEqual(item['kind'],kind)
                    self.assertEqual(item['serial'],i+(1 if role=='pair' else 3))
                    live.prior.validate(item['proof'],targets['head'],targets['ids'][kind])
                self.assertEqual(len(t['station_reads']),5+int(slot[key]['accepted']))
            if slot.get('bite'):
                self.assertEqual(slot['support']['steps'],249)
                for arm in ('psm1','psm3'):
                    self.assertGreaterEqual(slot['support'][arm]['deepest_mm'],2.5)
        self.assertTrue(report['bite_passed'] and report['review_passed'])
        self.assertFalse(report['passed'])
        self.assertEqual(report['closed_prefix']['support_steps'],996)
        self.assertEqual(report['closed_prefix']['closures'],4)
        self.assertEqual(report['pipeline']['timely'],0)
        self.assertEqual(report['pipeline']['matched'],8)
        self.assertEqual(report['pipeline']['render_targets'],16)
        self.assertEqual(report['retraced'],12)
        for key in ('verified','arrived','verified_bites','second_verified','second_accepted'):
            self.assertEqual(report[key],4,key)
        for slot in scores.values():
            self.assertLess(slot['opening']['tip_mm'],.05)
            self.assertLess(slot['arrival']['tip_mm'],.05)
            self.assertTrue(slot['bite']['exact_three'] and slot['bite']['passed'])
            self.assertEqual(slot['bite']['edges']['newly_dead_edges'],6)
            self.assertEqual(slot['second']['prefix'],3)
            for role in ('binding','second'):
                self.assertTrue(slot[role]['matched'] and slot[role]['accepted'])
                t = slot[role]['timing']
                self.assertGreater(t['wall']-t['account_ms']['exposure'],200.)

    def test_no_attribution_from_live_success(self):
        import phase4_canonical_transfer as paired
        folder = live.HOME/paired.ID
        plan,lock,rows,scores,report = [read(folder/(k+'.json'))
                                      for k in ('start','lock','observations','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'2c4f3d927876ddd24a022b5ce4a610b215206028c0efbe374c65e7be815aa874')
        self.assertEqual(plan['simulation'],sha(live.HOME/live.ID/'audit/summary.json'))
        self.assertEqual(report['scores'],sha(folder/'scores.json'))
        self.assertEqual(report['lock'],sha(folder/'lock.json'))
        for k,v in lock.items():
            self.assertEqual(sha(folder/(k+'.json')),v)
        for key,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/key),pin,key)
        actual = {k:v['actual'] for k,v in scores.items()}
        self.assertEqual(paired.compare(plan,rows,actual),scores)
        for k,v in paired.summary(scores).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual([r['seed'] for r in actual.values()],list(range(4241008,4241012)))
        self.assertEqual(report['changed'],2)
        self.assertEqual(report['uncorrected'],4)
        self.assertEqual(report['corrected'],4)
        self.assertEqual(report['recovered'],0)
        self.assertEqual(report['lost'],0)
        self.assertFalse(scores[live.SLOTS[-1]]['shift'])
        actual[live.SLOTS[-1]]['action'] = 'UNKNOWN'
        with self.assertRaises(ValueError):
            paired.compare(plan,rows,actual)


if __name__=='__main__':
    unittest.main()
