"""A station packet may supply only the same-instant static guard inputs."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
from test_lua_safety import LuaRuntime
import run_phase4_station_packet as live
from run_phase4_station_packet import packet,read,sha,grade


class StationTransport(unittest.TestCase):
    def test_lua_only_senses(self):
        LuaRuntime().run("""
local calls,clock = {},5
local sim = {handle_world=-1,objintparam_visibility_layer=9}
package.loaded['sim']=sim
function sim.getSimulationTime() return clock end
function sim.getObjectMatrix(h,ref) assert(h==11 and ref==-1) return {42} end
function sim.getObjectInt32Param(h,p) assert(p==9) return 0 end
function sim.getObjectSpecialProperty(h) return h end
function sim.getJointPosition(h) return h/10 end
function sim.callScriptFunction(k,h,i)
    assert(h==10)
    calls[#calls+1] = k
    return i or k
end
"""+packet.SOURCE.read_text(encoding='ascii')+"""
local function request()
    return stationPacket(10,11,5,string.rep('a',32),{2,1,3},{4,5,6,7,8,9},{15,16,17})
end
local row = request()
assert(stationReady() and row.cam==11 and row.stamp==5 and row.wrist[1]==2 and row.wrist[2]==1)
assert(row.joints[6]==.9 and row.properties[3]==17 and row.layer[2]==0)
assert(table.concat(calls,',')=='getRCMStats,getWristState,getWristState,getWristState,phase4SkinCounts')
clock=6
assert(not pcall(request))
clock=5
function sim.getJointPosition(h) clock=6 return 0 end
assert(not pcall(request))
""")

    def test_reject_substitution_and_restore_real_transport(self):
        ids = dict(psm1=1,psm2=3,psm3=4)
        req = dict(ctrl=10,cam=11,stamp=5.,nonce='b'*32,ids=list(ids.values()),
                   grip=list(range(4,10)),tips=[15,16,17])
        row = dict(req,stats=[dict(arm=a) for a in ('psm1','ecm','psm2','psm3')],
                   wrist=[dict(available=True) for _ in ids],joints=[0.]*6,layer=[0]*3,
                   properties=[0]*3,skins=[1196,144],matrix=[0.]*12)
        sim = SimpleNamespace(objintparam_visibility_layer=9,objectspecialproperty_renderable=512,
                              getSimulationTime=lambda:5.,callScriptFunction=lambda *args:row)
        w = SimpleNamespace(active=None,monitor_steps=False,truth=SimpleNamespace(strict=True),
                            receiver=SimpleNamespace(failed=False,sim=sim,station_handle=12),sim=sim,call=None)
        with patch.object(packet,'request',return_value=req),patch.object(packet,'ordinary',return_value=deepcopy(row)):
            with packet.readback(w,5.,True) as info:
                self.assertEqual(w.call('getWristState',1),row['wrist'][0])
                self.assertEqual(w.sim.getJointPosition(4),0.)
                self.assertEqual(w.sim.getObjectMatrix(11,-1),row['matrix'])
                for call in ('setRCMTarget','phase4Snapshot','tissueNodes','setGrip','tissueConstraints'):
                    with self.assertRaises(ValueError):
                        w.call(call)
                with self.assertRaises(ValueError):
                    w.sim.getObjectMatrix(10,-1)
            self.assertIs(w.sim,sim)
            self.assertIsNone(w.call)
            self.assertEqual(info['digest'],info['reference'])
            with self.assertRaisesRegex(ValueError,'injected'):
                with packet.readback(w,5.,False):
                    raise ValueError('injected')
            self.assertIs(w.sim,sim)
            self.assertIsNone(w.call)
            row['joints'][0] = .01
            with self.assertRaisesRegex(ValueError,'mismatch'),packet.readback(w,5.,True):
                self.fail()
        for key,value in [('cam',5),('stamp',4.9),('ctrl',0),('nonce','a'*32),('ids',[2,3,4]),
                          ('matrix',[0.]*11),('joints',[float('nan')]*6),('layer',[0,1,0])]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                packet.validate(req,dict(row,**{key:value}))

    def test_no_stale_receipts(self):
        good = [dict(packet=dict(nonce=('%032x'%i),stamp=1.,digest='d'*64,packet_ns=20,
                                 reference='d'*64 if i<2 else None,reference_ns=60 if i<2 else 0,total_ns=90))
                for i in range(5)]
        self.assertEqual(len(live.receipts(good,1.)),5)
        for i,k,v in [(1,'reference',None),(0,'total_ns',79),(2,'nonce','0'*32),(4,'stamp',2.),
                      (2,'reference_ns',1),(1,'packet_ns',0),(3,'digest','not-a-hash')]:
            rows = deepcopy(good)
            rows[i]['packet'][k] = v
            with self.subTest(key=k),self.assertRaises(ValueError):
                live.receipts(rows,1.)

    def test_visit_scopes(self):
        before,after,channel = live.BEFORE.visit,live.AFTER.visit,live.first.shutter.channel
        def run(*a):
            self.assertIs(live.BEFORE.visit,live.visit)
            self.assertIs(live.AFTER.visit,live.visit)
            self.assertIs(live.first.shutter.channel.func,packet.channel)
            raise ValueError('injected')
        with patch.object(live.prior,'worker',run),self.assertRaisesRegex(ValueError,'injected'):
            live.worker(None,None)
        self.assertIs(live.BEFORE.visit,before)
        self.assertIs(live.AFTER.visit,after)
        self.assertIs(live.first.shutter.channel,channel)


    def test_published_transactions(self):
        folder = live.HOME/live.ID
        audit = folder/'audit'
        plan,lock,scores,report = (read(audit/(name+'.json')) for name in ('start','lock','scores','summary'))
        batch = read(folder/'registration.json')
        raw = read(folder/'lock.json')
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(sha(live.prior.SPEC),batch['binding']['packet_parent'])
        self.assertEqual(sha(live.BASE/'audit/summary.json'),batch['binding']['packet_baseline'])
        self.assertEqual(read(live.SPEC),batch['binding'])
        self.assertEqual(plan['protocol'],batch['binding'])
        self.assertEqual(plan['sources'],batch['acquisition_sources'])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        parent = read(live.BASE/'registration.json')
        for k in ('controllers','shutter','station','review','module'):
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
                self.assertEqual(live.receipts([dict(packet=r) for r in packets],row.get('stamp',packets[0]['stamp'])),packets)
                self.assertAlmostEqual(sum(timing['main_ms'].values()),timing['wall'])
                self.assertLessEqual(sum(r['total_ns'] for r in packets)*1.e-6+sum(row['acquisition_ms']),
                                     timing['wall'])
        self.assertEqual(sha(audit/'summary.json'),'c1bf70b009a233e21b841063e613255377a97af73dfa3efaaf2e571fbd6fe3e2')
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
        self.assertGreater(station['paired_saving_ms']['min'],0.)
        tampered = deepcopy(scores)
        first,second = (tampered[n]['binding']['timing']['station_reads'][0] for n in live.SLOTS[:2])
        second['nonce'] = first['nonce']
        with self.assertRaisesRegex(ValueError,'reused transaction'):
            live.statistics(tampered,baseline)


if __name__=='__main__':
    unittest.main()
