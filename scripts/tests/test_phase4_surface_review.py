"""Check that one reference worker receives both live and independent review requests."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_surface_review as live
from run_phase4_surface_review import read,sha,grade


class SurfaceReview(unittest.TestCase):
    def test_reader_and_replay_routes(self):
        prev,wide = live.previous,live.WIDE
        def state():
            return (prev.OUT,prev.LUA,wide.channel,wide.ALIGNED.CHANNEL,wide.ALIGNED.candidate.WORKER)
        saved = state()
        def verify(*args):
            self.assertEqual(wide.ALIGNED.CHANNEL.__wrapped__.__globals__['W'],live.optics.WORKER)
            self.assertIs(wide.channel,live.channel)
            self.assertEqual(wide.ALIGNED.candidate.WORKER,saved[-1])
            self.assertEqual((prev.OUT,prev.LUA),(live.OUT,live.LUA) if args[0]==24780 else saved[:2])
            raise RuntimeError('stop here')
        with patch.multiple(live.RESIDENT,worker=verify,predict=verify):
            for fn,args in ((live.worker,(24780,[])),(live.predict,(live,'reset'))):
                with self.assertRaisesRegex(RuntimeError,'stop here'):
                    fn(*args)
                self.assertEqual(state(),saved)

    def test_new_stream_and_closed_trials(self):
        cfg = read(live.SPEC)
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(cfg['seed_base'],4241016)
        self.assertEqual(cfg['n'],4)
        self.assertEqual(cfg['parent_score'],sha(live.BASE/'audit/summary.json'))
        self.assertEqual(cfg['surface_replay'],sha(live.REPLAY/'summary.json'))
        self.assertEqual(cfg['parent_protocol'],sha(live.previous.SPEC))
        self.assertEqual(live.ranges.check_registration(live.SPEC),
                         read(live.BASE/'registration.json')['explicit_ranges'])
        proof = read(live.REPLAY/'start.json')
        self.assertEqual(proof['sources'][live.optics.WORKER.relative_to(ROOT).as_posix()],
                         sha(live.optics.WORKER))
        self.assertIs(live.timing,live.previous.timing)
        self.assertIs(live.statistics,live.previous.statistics)
        self.assertIs(live.script,live.previous.script)

    def test_archive(self):
        base = live.HOME/live.ID
        audit = base/'audit'
        setup = live.HOME/(live.ID+'_install')/'check.json'
        b,lock,results = [read(base/(k+'.json')) for k in ('registration','lock','outcomes')]
        plan,scores,r = [read(audit/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(audit/'summary.json'),'5061c7803adc269ba3f31b0b4dcbca884e9642e6466c707a0dbf35cf5d89e70c')
        self.assertEqual(sha(setup),'269ace387bb47e71c96788f5b8b20100cfb7433f204ce5ab6a061cf8cd305cae')
        self.assertTrue(read(setup)['exited'])
        self.assertEqual(read(setup)['start'],sha(base/'registration.json'))
        self.assertEqual(read(setup)['script'],lock['combined.lua'])
        self.assertEqual(b['shutter'],lock['combined.lua'])
        self.assertEqual(r['physical'],sha(base/'lock.json'))
        self.assertEqual(r['lock'],sha(audit/'lock.json'))
        self.assertEqual(r['scores'],sha(audit/'scores.json'))
        self.assertEqual(read(audit/'lock.json')['start'],sha(audit/'start.json'))
        for k in ('registration.json','outcomes.json'):
            self.assertEqual(sha(base/k),lock[k])
        parent = read(live.BASE/'registration.json')
        self.assertEqual(b['binding'],dict(parent['binding'],**read(live.SPEC)))
        self.assertEqual(b['binding'],plan['protocol'])
        self.assertEqual(b['controllers'],parent['controllers'])
        self.assertEqual(b['shutter'],parent['shutter'])
        self.assertEqual(b['explicit_ranges'],live.ranges.check_registration(live.SPEC))
        self.assertEqual(b['closed_stage']['seed_base'],4241016)
        self.assertEqual(plan['sources'],b['acquisition_sources'])
        for f,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(list(scores),live.SLOTS)
        self.assertEqual([results[k] for k in live.SLOTS],['completed','rejected','completed','completed'])
        self.assertFalse(r['passed'] or r['qualification'] or r['cut_authority'] or r['advance_authority'])
        self.assertEqual((r['closed_prefix']['support_steps'],r['closed_prefix']['closures']),(996,4))
        self.assertEqual((r['matched'],r['verified_bites'],r['retraced'],r['second_verified']),(4,4,12,3))
        self.assertEqual((r['pipeline']['visits'],r['pipeline']['matched'],r['pipeline']['timely']),(8,8,0))
        times = []
        for i,slot in enumerate(scores.values()):
            self.assertEqual(slot['support']['steps'],249)
            for arm in ('psm1','psm3'):
                self.assertGreaterEqual(slot['support'][arm]['deepest_mm'],2.5)
            for role,key in grade.ROLES:
                visit = slot[key]
                self.assertTrue(visit['matched'])
                t = visit['timing']
                self.assertEqual((len(t['retained']),sum(t['retained'])),(18,1061))
                self.assertTrue(all(10<=n<=779 for n in t['retained']))
                self.assertAlmostEqual(t['wall'],sum(t['detail_ms'].values()))
                self.assertGreater(t['wall'],200.)
                times.append(t['wall'])
            self.assertTrue(slot['binding']['accepted'] and slot['bite']['exact_three'] and slot['bite']['passed'])
            self.assertEqual(slot['bite']['edges']['newly_dead_edges'],6)
            second = slot['second']
            self.assertEqual(second['prefix'],3)
            self.assertEqual(second['accepted'],i!=1)
            self.assertEqual(second['passed'],i!=1)
            self.assertEqual(second['refusal'],'inconsistent review readings' if i==1 else None)
        self.assertEqual(r['pipeline']['wall'],grade.describe(times))


if __name__=='__main__':
    unittest.main()
