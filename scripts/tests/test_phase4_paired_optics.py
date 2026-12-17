"""Both development readers must be selected during live and independent optical decisions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_paired_optics as live
from run_phase4_paired_optics import read,sha,grade


class PairedOptics(unittest.TestCase):
    def test_scoped_readers(self):
        prev,wide = live.previous,live.WIDE
        def state():
            return (prev.OUT,prev.LUA,prev.channel,wide.channel,wide.ALIGNED.CHANNEL,
                    wide.ALIGNED.candidate.WORKER,live.entry.roi.channel)
        saved = state()
        def verify(*args):
            self.assertEqual(wide.ALIGNED.CHANNEL.__wrapped__.__globals__['W'],live.vertical.WORKER)
            self.assertIs(prev.channel,live.channel)
            self.assertIs(wide.channel,live.channel)
            self.assertIs(live.entry.roi.channel,live.narrow.candidate.channel)
            self.assertIs(live.RESIDENT.DUAL.narrow.shared.channel,live.narrow.candidate.channel)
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
        self.assertEqual((cfg['seed_base'],cfg['n']),(4241020,4))
        self.assertEqual(cfg['optics_parent_score'],sha(live.BASE/'audit/summary.json'))
        self.assertEqual(cfg['optics_parent_protocol'],sha(live.previous.SPEC))
        self.assertEqual(live.ranges.check_registration(live.SPEC),
                         read(live.BASE/'registration.json')['explicit_ranges'])
        for module,key,worker in ((live.vertical,'vertical_tie',live.vertical.WORKER),
                                  (live.narrow,'narrow_overlap',Path(live.narrow.candidate.__file__))):
            folder = live.HOME/module.ID
            self.assertEqual(cfg[key],sha(folder/'summary.json'))
            self.assertTrue(read(folder/'summary.json')['passed'])
            self.assertEqual(read(folder/'start.json')['sources'][worker.relative_to(ROOT).as_posix()],sha(worker))
        self.assertIs(live.timing,live.previous.timing)
        self.assertIs(live.statistics,live.previous.statistics)
        self.assertIs(live.script,live.previous.script)

    def test_archive(self):
        base = live.HOME/live.ID
        audit = base/'audit'
        setup = live.HOME/(live.ID+'_install')/'check.json'
        b,lock,results = [read(base/(k+'.json')) for k in ('registration','lock','outcomes')]
        plan,scores,r = [read(audit/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(audit/'summary.json'),'bd5b4dae4e79e1c83ed35783fee32813d9f7010873dbc96aa84dda0b8783232d')
        self.assertEqual(sha(setup),'5ce4fad74289486087310b81922b7cac2aa687daf27195d9aba74739a0755d85')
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
        self.assertEqual(b['closed_stage']['seed_base'],4241020)
        self.assertEqual(plan['sources'],b['acquisition_sources'])
        for f,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(list(scores),live.SLOTS)
        self.assertEqual([results[k] for k in live.SLOTS],['completed']*3+['rejected'])
        self.assertFalse(r['passed'] or r['qualification'] or r['cut_authority'] or r['advance_authority'])
        self.assertEqual((r['closed_prefix']['support_steps'],r['closed_prefix']['closures']),(891,3))
        self.assertEqual((r['matched'],r['verified_bites'],r['retraced'],r['second_verified']),(4,3,9,3))
        self.assertEqual((r['pipeline']['visits'],r['pipeline']['matched'],r['pipeline']['timely']),(7,7,0))
        times = []
        for i,slot in enumerate(scores.values()):
            self.assertEqual(slot['support']['steps'],249 if i<3 else 144)
            for arm in ('psm1','psm3'):
                self.assertGreaterEqual(slot['support'][arm]['deepest_mm'],2.5)
            for role,key in grade.ROLES:
                if not slot[key]:
                    self.assertEqual((i,key),(3,'second'))
                    continue
                visit = slot[key]
                self.assertTrue(visit['matched'])
                t = visit['timing']
                self.assertEqual((len(t['retained']),sum(t['retained'])),(18,1061))
                self.assertTrue(all(10<=n<=779 for n in t['retained']))
                self.assertAlmostEqual(t['wall'],sum(t['detail_ms'].values()))
                self.assertGreater(t['wall'],200.)
                times.append(t['wall'])
            if i<3:
                self.assertTrue(slot['bite']['exact_three'] and slot['bite']['passed'] and slot['second']['accepted'])
                self.assertEqual(slot['bite']['edges']['newly_dead_edges'],6)
                self.assertEqual(slot['second']['prefix'],3)
            else:
                q = slot['binding']
                self.assertEqual((q['wide'],q['reason'],q['narrow']),('UNKNOWN','no_aperture','UNCUT'))
                self.assertFalse(q['accepted'] or slot['opening'] or slot['bite'] or slot['second'])
        self.assertEqual(r['pipeline']['wall'],grade.describe(times))


if __name__=='__main__':
    unittest.main()
