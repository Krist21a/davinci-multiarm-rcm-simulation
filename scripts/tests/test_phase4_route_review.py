"""Bind filtered-controller changes to two full first-stroke review visits."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
from test_lua_safety import LuaRuntime
import run_phase4_route_review as live
from run_phase4_route_review import route,read,sha


class RouteReview(unittest.TestCase):
    def test_same_optical_channel_and_scoped_controller(self):
        prev = live.previous
        old = prev.OUT,prev.LUA,live.RESIDENT.VISIT,live.sync.monitor.plain.stage,prev.ALIGNED.CHANNEL
        def verify(*args):
            self.assertEqual(prev.ALIGNED.CHANNEL.__wrapped__.__globals__['W'],prev.candidate.WORKER)
            self.assertEqual((prev.OUT,prev.LUA),(live.OUT,live.LUA))
            self.assertIs(live.RESIDENT.VISIT,live.visit)
            self.assertIs(live.sync.monitor.plain.stage,live.staged)
            raise RuntimeError('abort')
        with patch.object(live.RESIDENT,'worker',verify):
            with self.assertRaisesRegex(RuntimeError,'abort'):
                live.worker(24780,[])
        self.assertEqual(old,(prev.OUT,prev.LUA,live.RESIDENT.VISIT,live.sync.monitor.plain.stage,
                              prev.ALIGNED.CHANNEL))

    def test_compiled_controller(self):
        proof = read(route.PROOF)
        native = route.scene.simtools.refreshed_controller_source(proof['prefix']+route.source.MARK,tissue=True)
        code = live.staged(native,'stock')+'\n'+route.source.SNAP.read_text(encoding='ascii')
        LuaRuntime().run('assert(load([======['+code+']======]))')
        self.assertEqual(code.count('receipts[number]=last'),1)
        self.assertEqual(route.source.digest(code),'83d85565dc288c8119252f50f691e8c2649d28635e0dc2ef30bb6e855abbfb93')
        self.assertIn(route.PLAIN(native,'stock'),code)

    def test_audit_integrity(self):
        matrix = np.tile(np.eye(3,4).ravel(),(79,1))
        direct = [i for i,e in enumerate(route.parent.catalog()[1],1) if 'Patient_Skin' in e]
        hits = route.parent.selection(matrix,route.parent.topology())+direct
        row = dict(selection=hits,matrices=matrix.tolist(),accepted=True)
        proofs = [dict(forward=j==0,filtered=True,serial=j+1,stamp=3.,accepted=True,rows=[row]*9)
                  for j in range(2)]
        data = dict(route_audit=proofs,stamp=3.)
        self.assertEqual(live.verify_route(data,'pair'),[len(hits)]*18)
        with self.assertRaises(ValueError):
            live.verify_route(data,'second')
        for j,p in enumerate(proofs):
            p['serial'] += 2
        self.assertEqual(live.verify_route(data,'second'),[len(hits)]*18)
        for key,value in (('stamp',4.),('accepted',False),('serial',3),('fault','bad'),
                          ('filtered',False),('forward',True),('rows',[row]*8)):
            broken = deepcopy(data)
            broken['route_audit'][1][key] = value
            with self.assertRaises(ValueError):
                live.verify_route(broken,'second')
        row['selection'].pop()
        with self.assertRaises(ValueError):
            live.verify_route(data,'second')

    def test_archive(self):
        base = live.HOME/live.ID
        audit = base/'audit'
        setup = live.HOME/(live.ID+'_install')/'check.json'
        b,lock,results = [read(base/(k+'.json')) for k in ('registration','lock','outcomes')]
        plan,scores,r = [read(audit/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(audit/'summary.json'),'7408ae751c28763f274b67fe08e19d9f9800869e9f1f2ac2652a87774e093e80')
        self.assertEqual(sha(setup),'db0a453dd29e70e70884c8dc2166c4e44f6af2b007a490259547c9a822811b2f')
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
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(b['binding'],dict(read(live.previous.SPEC),**read(live.SPEC)))
        self.assertEqual(b['binding'],plan['protocol'])
        self.assertEqual(b['binding']['route'],sha(live.CLOSED/'summary.json'))
        self.assertEqual(b['binding']['report'],sha(live.BASE/'audit/summary.json'))
        self.assertEqual(b['explicit_ranges'],live.ranges.check_registration(live.SPEC))
        self.assertEqual(b['closed_stage']['seed_base'],4241012)
        self.assertEqual(plan['sources'],b['acquisition_sources'])
        for f,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(b['controllers']['monitored'],'83d85565dc288c8119252f50f691e8c2649d28635e0dc2ef30bb6e855abbfb93')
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
            for role,key in live.grade.ROLES:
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
        self.assertEqual(r['pipeline']['wall'],live.grade.describe(times))


if __name__=='__main__':
    unittest.main()
