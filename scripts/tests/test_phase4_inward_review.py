"""Both development readers must be selected during live and independent optical decisions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_inward_review as live
from run_phase4_inward_review import read,sha,grade


class InwardReview(unittest.TestCase):
    def test_scoped_readers(self):
        prev,wide = live.previous,live.WIDE
        def state():
            return (prev.OUT,prev.LUA,prev.channel,wide.channel,wide.ALIGNED.CHANNEL,
                    wide.ALIGNED.candidate.WORKER,live.entry.roi.channel)
        saved = state()
        def verify(*args):
            self.assertEqual(wide.ALIGNED.CHANNEL.__wrapped__.__globals__['W'],live.candidate.WORKER)
            self.assertIs(prev.channel,live.channel)
            self.assertIs(wide.channel,live.channel)
            self.assertIs(live.entry.roi.channel,prev.narrow.candidate.channel)
            self.assertIs(live.RESIDENT.DUAL.narrow.shared.channel,prev.narrow.candidate.channel)
            self.assertEqual(wide.ALIGNED.candidate.WORKER,saved[-2])
            self.assertEqual((prev.OUT,prev.LUA),(live.OUT,live.LUA) if args[0]==24780 else saved[:2])
            raise RuntimeError('tested route')
        with patch.multiple(live.RESIDENT,worker=verify,predict=verify):
            for fn,args in ((live.worker,(24780,[])),(live.predict,(live,'reset'))):
                with self.assertRaisesRegex(RuntimeError,'tested route'):
                    fn(*args)
                self.assertEqual(state(),saved)

    def test_new_stream_and_pinned_replays(self):
        cfg = read(live.SPEC)
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual((cfg['seed_base'],cfg['n']),(4241024,4))
        self.assertEqual(cfg['inward_parent_score'],sha(live.BASE/'audit/summary.json'))
        self.assertEqual(cfg['inward_parent_protocol'],sha(live.previous.SPEC))
        self.assertEqual(live.ranges.check_registration(live.SPEC),
                         read(live.BASE/'registration.json')['explicit_ranges'])
        self.assertEqual(cfg['entry_raster'],sha(live.REPLAY/'summary.json'))
        self.assertTrue(read(live.REPLAY/'summary.json')['passed'])
        worker = live.candidate.WORKER
        self.assertEqual(read(live.REPLAY/'start.json')['sources'][worker.relative_to(ROOT).as_posix()],sha(worker))
        self.assertNotEqual(worker,live.candidate.TAP)
        self.assertIs(live.timing,live.previous.timing)
        self.assertIs(live.statistics,live.previous.statistics)
        self.assertIs(live.script,live.previous.script)

    def test_archive(self):
        base = live.HOME/live.ID
        audit = base/'audit'
        setup = live.HOME/(live.ID+'_install')/'check.json'
        b,lock,results = [read(base/(k+'.json')) for k in ('registration','lock','outcomes')]
        plan,scores,r = [read(audit/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(audit/'summary.json'),'b74a687b93bef56136d0ef4bb8e1af46fd1a7fcb1fcebd2e8c701adb0085bdf5')
        self.assertEqual(sha(setup),'c99588e0df8541ceaf79e5f35914eac2e3b537d3901ec9cb843d520ceceec91b')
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
        self.assertEqual(b['closed_stage']['seed_base'],4241024)
        self.assertEqual(plan['sources'],b['acquisition_sources'])
        for f,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(list(scores),live.SLOTS)
        self.assertEqual([results[k] for k in live.SLOTS],['rejected','completed']*2)
        self.assertFalse(r['passed'] or r['qualification'] or r['cut_authority'] or r['advance_authority'])
        self.assertEqual((r['closed_prefix']['support_steps'],r['closed_prefix']['closures']),(822,2))
        self.assertEqual((r['matched'],r['verified_bites'],r['retraced'],r['second_verified']),(4,2,6,2))
        self.assertEqual((r['pipeline']['visits'],r['pipeline']['matched'],r['pipeline']['timely']),(6,6,0))
        times = []
        for i,slot in enumerate(scores.values()):
            self.assertEqual(slot['support']['steps'],[180,249,144,249][i])
            for arm in ('psm1','psm3'):
                self.assertGreaterEqual(slot['support'][arm]['deepest_mm'],2.5)
            for role,key in grade.ROLES:
                if not slot[key]:
                    self.assertIn((i,key),((0,'second'),(2,'second')))
                    continue
                visit = slot[key]
                self.assertTrue(visit['matched'])
                t = visit['timing']
                self.assertEqual((len(t['retained']),sum(t['retained'])),(18,1061))
                self.assertTrue(all(10<=n<=779 for n in t['retained']))
                self.assertAlmostEqual(t['wall'],sum(t['detail_ms'].values()))
                self.assertGreater(t['wall'],200.)
                times.append(t['wall'])
            if i in (1,3):
                self.assertTrue(slot['bite']['exact_three'] and slot['bite']['passed'] and slot['second']['accepted'])
                self.assertEqual(slot['bite']['edges']['newly_dead_edges'],6)
                self.assertEqual(slot['second']['prefix'],3)
            elif i==0:
                opening = slot['opening']
                self.assertTrue(slot['binding']['accepted'] and opening['matched'])
                self.assertFalse(opening['accepted'] or slot['stroke'] or slot['bite'] or slot['second'])
                self.assertEqual(slot['closures'],0)
                self.assertGreater(opening['ms'],200.)
                self.assertTrue(live.gate.valid(opening['decision'],200.))
                self.assertFalse(live.gate.valid(opening['decision'],opening['ms']))
            else:
                self.assertEqual(slot['closures'],0)
                q = slot['binding']
                self.assertEqual((q['wide'],q['reason'],q['narrow']),('UNKNOWN','no_aperture','UNCUT'))
                self.assertFalse(q['accepted'] or slot['opening'] or slot['bite'] or slot['second'])
        self.assertEqual(r['pipeline']['wall'],grade.describe(times))


if __name__=='__main__':
    unittest.main()
