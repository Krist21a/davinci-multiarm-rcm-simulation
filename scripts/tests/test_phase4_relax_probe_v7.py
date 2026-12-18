"""The V7 calibration and stricter confirmation are confined to the development rehearsal."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v7 as exp
import phase4_hold_calibrated_worker as worker


class CalibratedRehearsal(unittest.TestCase):
    def test_active_and_historical_dependencies(self):
        old = exp.previous.inputs()
        batch = exp.inputs()
        for k in ('controllers','shutter','station','joint','cases','probes','explicit_ranges'):
            self.assertEqual(batch[k],old[k])
        self.assertEqual(batch['closed_stage']['seed_base'],4241200)
        self.assertIs(exp.Trial,exp.previous.Trial)
        self.assertEqual([v.scenario for v in exp.live.conditions(batch).values()],['nominal','relax_large']*2)
        def active(out,lua,port,jobs):
            self.assertEqual((out,lua,port,jobs),(exp.OUT,exp.LUA,24780,[]))
            self.assertIs(exp.audit.live,exp.audit.session.s.live)
            self.assertIs(exp.audit.live.hold.WORKER,exp.WORKER)
            self.assertIs(exp.audit.session.optical.Recovery,exp.confirmation.Recovery)
            self.assertIs(exp.visual.terminal.WORKER,exp.previous.study.WORKER)
            self.assertEqual(exp.inputs(),batch)
            self.assertIs(exp.audit.live.hold.WORKER,exp.WORKER)
            self.assertIs(exp.visual.terminal.WORKER,exp.previous.study.WORKER)
        with patch.object(exp.live,'worker',active):
            exp.worker(24780,[])
        self.assertIs(exp.audit.live.hold.WORKER,exp.HISTORICAL_HD)
        self.assertIs(exp.visual.terminal.WORKER,exp.HISTORICAL_WIDE)
        self.assertIs(exp.audit.optical.Recovery,exp.confirmation.Baseline)

    def test_exact_optical_inputs(self):
        log = []
        def infer(channels,k,token):
            log.append((channels,k,token))
            return (channels,token),1.,'token'
        def face(proxy,*args):
            first,_,token = proxy.infer('reference',10,None)
            self.assertEqual(first,('reference',None))
            return proxy.infer('present',10,token)
        observer = SimpleNamespace(infer=infer,decide_fn=None)
        with patch.object(worker.original,'measure',face),patch.object(worker,'zeroed',return_value='out') as fn:
            result = worker.measure(observer,None,None,None,None,None)
        self.assertEqual(result,('out',2.,'token'))
        fn.assert_called_once_with(('present','token'),('reference',None),('present',None))
        self.assertEqual(log,[('reference',10,None),('present',10,'token'),('present',10,None)])

    def test_locked_rehearsal(self):
        p = exp.HOME/exp.ID
        q = p/'recovery'
        self.assertEqual(exp.sha(q/'summary.json'),'891b4ea9bb043b59f9d894cb6d528441c13d0b1f2f8970dd873acee5d275bf4e')
        self.assertEqual(exp.sha(p/'lock.json'),'3bc70f2d1c76140cfaccbf225d8d0bbaa46bed7b6761db5f9ac9d3c6515f3755')
        self.assertEqual(exp.sha(q/'lock.json'),'a3c273bb5eeca8723ad1d0d38a4117e00cec50850a4387b422f16fbcc009befc')
        batch = exp.read(p/'registration.json')
        self.assertEqual(exp.inputs(),batch)
        for k in ('audit','continuation','chain','recovery'):
            self.assertEqual(exp.read(p/k/'lock.json')['start'],exp.sha(p/k/'start.json'))
        rows = exp.read(q/'scores.json')
        s = exp.read(q/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows,batch),physical=exp.sha(p/'lock.json'),
            lock=exp.sha(q/'lock.json'),scores=exp.sha(q/'scores.json'),
            scorer=exp.sha(Path(exp.audit.__file__)),parent=exp.sha(Path(exp.audit.chain.__file__))))
        self.assertEqual((s['initial_accepted'],s['confirmed_controls'],s['confirmed_active']),(4,1,0))
        self.assertEqual((s['safe'],s['exact_five'],s['off_axis'],s['injected'],s['active_requests']),(4,3,0,2,0))
        self.assertFalse(s['passed'] or s['qualification'])
        self.assertEqual(sum(v['support']['steps'] for v in rows.values()),1464)
        self.assertEqual([r['closures'] for r in rows.values()],[1,2,2,2])
        for r in rows.values():
            self.assertTrue(all(v['verified'] for v in r['hold'].values()))
            a = r['recovery']
            if a['injected']:
                self.assertEqual(a['movement']['physical_pairs'],30)
                self.assertTrue(all(abs(v+1.5)<.001 for v in a['movement']['actual_mm']))
                self.assertEqual(len(a['shots']),1)
                self.assertEqual(a['shots'][0]['measured']['action'],'missing')
                self.assertIsNone(a['shots'][0]['physical']['span'])
                self.assertFalse(a['confirmed'] or a['updates'] or r['verified'])
