"""Mechanical sequence, guarded visual recovery and immutable records for two-cut development."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_second_bite as original
import run_phase4_second_bite_v2 as tracked
import phase4_second_bite_audit as audit
import phase4_second_bite_tracking_audit as extended
import phase4_hold_bridge as screening
from phase4_second_bite_tracking import bridge,History
from run_phase4_second_bite import live,HOME,read,sha,SLOTS


def archive(case,exp,scorer,install_pin,score_pin):
    folder = HOME/exp.ID
    disk = HOME/(exp.ID+'_install')/'check.json'
    batch = read(folder/'registration.json')
    raw = read(folder/'lock.json')
    case.assertEqual(sha(exp.SPEC),exp.PIN)
    case.assertEqual(sha(disk),install_pin)
    case.assertEqual(read(disk)['start'],sha(folder/'registration.json'))
    case.assertTrue(read(disk)['exited'])
    case.assertEqual(sha256(exp.live.script()).hexdigest(),batch['shutter'])
    case.assertEqual(read(disk)['script'],batch['shutter'])
    case.assertEqual(raw['combined.lua'],batch['shutter'])
    case.assertEqual(batch['binding']['second_bite_protocol'],read(exp.SPEC))
    case.assertEqual(batch['binding']['review'],[0.,4.5,.088])
    for key in ('registration.json','outcomes.json'):
        case.assertEqual(raw[key],sha(folder/key))
    for file,pin in batch['acquisition_sources'].items():
        case.assertEqual(sha(ROOT/file),pin,file)
    first,root = folder/'audit',folder/'continuation'
    for d in (first,root):
        case.assertEqual(sha(d/'start.json'),read(d/'lock.json')['start'])
    plan = read(root/'start.json')
    case.assertEqual(plan['legacy'],sha(first/'lock.json'))
    case.assertEqual(plan['script'],sha(Path(scorer.replay.base.__file__)))
    case.assertEqual(plan['extension'],sha(Path(scorer.replay.__file__)))
    case.assertEqual(plan['physical'],sha(folder/'lock.json'))
    case.assertEqual(sha(root/'summary.json'),score_pin)
    rows = read(root/'scores.json')
    report = dict(scorer.summarize(rows),lock=sha(root/'lock.json'),physical=plan['physical'],
                  scores=sha(root/'scores.json'),scorer=sha(Path(scorer.__file__)))
    if scorer==extended:
        case.assertEqual(plan['parent'],sha(Path(audit.replay.__file__)))
        report.update(base_scorer=sha(Path(audit.__file__)))
    case.assertEqual(read(root/'summary.json'),report)
    case.assertFalse(report['authority'] or report['qualification'])
    case.assertGreaterEqual(report['minimum_deepest_mm'],2.5)
    case.assertEqual([v['outcome'] for v in rows.values()],list(read(folder/'outcomes.json').values()))
    return rows,report


class TwoBites(unittest.TestCase):
    def test_new_series(self):
        self.assertEqual(read(tracked.SPEC)['seed_base'],read(original.SPEC)['seed_base']+4)
        self.assertEqual(read(tracked.SPEC)['prior'],'aefe6678667bb763121e70318911f2b7c391a61588a327d0e1d9a8d6ed158900')
        self.assertEqual(read(tracked.SPEC)['bridge'],'212bd90f55542529217b2474733a5c7cd5b6f29a1bc73c9b8a5ab678a5894ac0')
        self.assertEqual(live.ORDER[-4:],('second_open','second_arrival','second_post','second_park'))
        self.assertIn(b'and seq<=20)',live.script())
        self.assertNotIn(b'and seq<=20)',live.prior.script())
        self.assertEqual(live.control.STEPS,(284,299,352,353))
        self.assertEqual([k[2] for k in live.COMMANDS],[281,284,299,307,322,337])

    def test_only_consume_permitted_step(self):
        token = (3,.5)
        w = SimpleNamespace(bitten=True,position=7,active=None,spent=True,advanced=True,markers=False,
            receiver=SimpleNamespace(sequence=16,count=4,failed=False),truth=SimpleNamespace(strict=True),
            permit=None,adjustment=None,next_permit=None,authorizer=None,armed_verb=.5,
            index={'psm2':3},cutter='psm2',sim=SimpleNamespace(getSimulationTime=lambda:14.05))
        spec = live.COMMANDS[0]
        with patch.object(live.sync.monitor.Synchronous,'call',return_value=True) as dispatch:
            for name,args,stamp in (('setGrip',(3,0.),14.05),('setGrip',token,14.),
                                    ('setRCMTarget',token,14.05),('setToolPose',(3,*range(6)),14.05)):
                w.authorization = (spec,token,stamp)
                with self.assertRaises(ValueError):
                    live.World.call(w,name,*args)
                self.assertIsNone(w.authorization)
                self.assertEqual(w.position,7)
            dispatch.assert_not_called()
            w.authorization = (spec,token,14.05)
            self.assertTrue(live.World.call(w,'setGrip',*token))
            self.assertEqual(w.position,8)
            self.assertIsNone(w.authorization)
            for w.position in (8,13):
                w.authorization = (spec,token,14.05)
                with self.assertRaises(ValueError):
                    live.World.call(w,'setGrip',*token)
            dispatch.assert_called_once_with(w,'setGrip',*token)

    def test_original_refusals(self):
        rows,report = archive(self,original,audit,'0376ed4d03da0b5c6eb6e2066f8655cfb91f55b5bb7220dd13846edbee606f34','aefe6678667bb763121e70318911f2b7c391a61588a327d0e1d9a8d6ed158900')
        self.assertEqual(list(report['path'].values()),[4,2,2,2,2])
        self.assertEqual([report[k] for k in ('first_bites','reviews','steps','verified_hold','second_bites')],
                         [4,4,1126,50,0])
        self.assertEqual(report['hold']['n'],54)
        self.assertEqual(report['hold']['timely_200_ms'],54)
        self.assertFalse(report['passed'])
        for n,reason in zip(SLOTS,('second_arrival','next_near','next_near','second_arrival'),strict=True):
            self.assertEqual(report['stops'][n],'visual support refused at '+reason)
            self.assertEqual(rows[n]['hold'][reason]['action'],'missing')
            self.assertEqual(rows[n]['closures'],1)
        bad = deepcopy(rows)
        bad[SLOTS[0]]['closures'] = 2
        with self.assertRaises(ValueError):
            audit.summarize(bad)

    def test_no_support_without_real_width(self):
        xyz = np.zeros((4,4,3))
        xyz[:,0,2] = xyz[:,2,2] = .13
        xyz[:,2,0] = .011
        def observation(v):
            return dict(facts=dict(xyz=v.tolist()))
        anchor = observation(xyz)
        self.assertEqual(bridge.span(anchor,anchor)['rows'],[4,5,6,7])
        xyz[:,2,0] = .0107
        self.assertEqual(bridge.span(anchor,observation(xyz))['action'],'would_pull')
        xyz[:,2,0] = .0113
        self.assertEqual(bridge.span(anchor,observation(xyz))['action'],'overstretch_veto')
        xyz[:2,2] = 0.
        self.assertEqual(bridge.span(anchor,observation(xyz))['action'],'missing')
        with self.assertRaises(ValueError):
            History().measure(None,object(),None)

    def test_no_substitution_on_alarm(self):
        for decision in ('would_pull','overstretch_veto','dispersion','in_band'):
            main = dict(reply=dict(current=dict(measurement=dict(action=decision))))
            with patch.object(bridge,'PRIMARY',return_value=(1,main)),patch.object(bridge.source,'select',
                 return_value=2),patch.object(bridge,'bridge') as extra:
                self.assertEqual(bridge.read(None,None,None,(0,1),True),(1,2,main))
                extra.assert_not_called()

    def test_previous_exposures_preserve_original_reference(self):
        root = HOME/screening.ID
        self.assertEqual(read(root/'start.json'),screening.registration())
        self.assertEqual(sha(root/'summary.json'),'212bd90f55542529217b2474733a5c7cd5b6f29a1bc73c9b8a5ab678a5894ac0')
        self.assertEqual(sha(root/'lock.json'),'a65c5cdbefdf0908686796809d4b8f82b14c211b5bd32df360528d0328d58eb1')
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        rows = read(root/'scores.json')
        report = screening.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                        scores=sha(root/'scores.json')))
        self.assertEqual([report[k] for k in ('slots','accepted','verified','false_acceptance','missing_depth')],
                         [4,4,4,0,4])
        self.assertTrue(all(r['measurement']['action']=='in_band' and
                            len(r['measurement']['rows'])>=3 for r in rows.values()))
        rows[SLOTS[2]]['absent'] = True
        with self.assertRaises(ValueError):
            screening.summarize(rows)

    def test_new_images_and_physical_network(self):
        rows,report = archive(self,tracked,extended,'9cb897a7b5fc6fa76333a9aa1241a4d27e576b1bee7de81a813f704c994cbcba','931ab3b5eff5623cb3d2ece484391a6a4ee0f7104b36aa3cd955081c6a827829')
        self.assertEqual([rows[n]['closures'] for n in SLOTS],[2,1,2,0])
        self.assertEqual([report[k] for k in ('first_bites','reviews','steps','verified_hold','second_bites',
                         'exact_second','verified','recovered','unsupported')],[3,3,1115,48,2,2,2,2,0])
        self.assertEqual(report['stops'],{SLOTS[1]:'no common blade direction',SLOTS[3]:'paired reference refused'})
        self.assertFalse(report['passed'])
        self.assertEqual([report[k]['timely_200_ms'] for k in ('hold','extra','visits')],[47,0,0])
        self.assertEqual([report[k]['n'] for k in ('hold','extra','visits')],[48,8,7])
        self.assertEqual(rows[SLOTS[3]]['binding']['refusal'],'missing or late review')
        for name in (SLOTS[0],SLOTS[2]):
            r = rows[name]
            self.assertTrue(r['verified'])
            self.assertEqual(list(r['additional']),['second_arrival'])
            self.assertEqual(r['additional']['second_arrival']['prior'],'second_open')
            self.assertEqual(len(r['bite']['lost']),6)
            self.assertEqual(r['path']['actions'],6)
            self.assertTrue(r['second_cut']['passed'])
            self.assertEqual([r['second_cut'][k] for k in ('prefix','partial','farthest','lost','off_centre')],
                             [5,5,5,10,[]])
            self.assertEqual([r['targets'][k]['prefix'] for k in live.control.POST],[5,5])
            self.assertTrue(all(v['functional'] and not v['strict'] for v in r['path']['images'].values()))
        for key,value in [('lost',11),('off_centre',[[0,1]]),('travel_mm',2.1)]:
            bad = deepcopy(rows)
            bad[SLOTS[0]]['second_cut'][key] = value
            with self.assertRaises(ValueError):
                extended.summarize(bad)
        rows[SLOTS[2]]['additional']['second_arrival']['prior'] = 'arrival'
        with self.assertRaises(ValueError):
            extended.summarize(rows)


if __name__=='__main__':
    unittest.main()
