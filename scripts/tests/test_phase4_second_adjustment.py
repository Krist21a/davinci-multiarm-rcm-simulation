"""Installation, registration and complete sealed progression checks for both fresh batches."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_second_adjustment as failed
import run_phase4_second_adjustment_v2 as current
import phase4_second_adjustment_audit as audit
from run_phase4_second_adjustment import HOME,SLOTS,live,read,sha


def archive(case,experiment,setup_pin,score_pin):
    folder = HOME/experiment.ID
    install = HOME/(experiment.ID+'_install')/'check.json'
    registered = read(folder/'registration.json')
    physical = read(folder/'lock.json')
    case.assertEqual(sha(experiment.SPEC),experiment.PIN)
    case.assertEqual(sha(install),setup_pin)
    case.assertTrue(read(install)['exited'])
    case.assertEqual(read(install)['start'],sha(folder/'registration.json'))
    case.assertEqual(registered['shutter'],read(install)['script'])
    case.assertEqual(sha256(live.script()).hexdigest(),physical['combined.lua'])
    for k in ('registration','outcomes'):
        case.assertEqual(physical[k+'.json'],sha(folder/(k+'.json')))
    for file,pin in registered['acquisition_sources'].items():
        case.assertEqual(sha(ROOT/file),pin,file)
    first,out = folder/'audit',folder/'continuation'
    for directory in (first,out):
        case.assertEqual(read(directory/'lock.json')['start'],sha(directory/'start.json'))
    plan,rows,summary = [read(out/(k+'.json')) for k in ('start','scores','summary')]
    case.assertEqual(plan['physical'],sha(folder/'lock.json'))
    case.assertEqual(plan['script'],sha(Path(audit.replay.base.__file__)))
    case.assertEqual(plan['extension'],sha(Path(audit.replay.__file__)))
    case.assertEqual(plan['legacy'],sha(first/'lock.json'))
    case.assertEqual(read(first/'start.json')['sources'],registered['acquisition_sources'])
    case.assertEqual(sha(out/'summary.json'),score_pin)
    case.assertEqual(summary,dict(audit.summarize(rows),lock=sha(out/'lock.json'),physical=plan['physical'],
                                  scores=sha(out/'scores.json'),scorer=sha(Path(audit.__file__))))
    case.assertFalse(summary['actual_second_bites'] or summary['authority'] or summary['qualification'])
    case.assertGreaterEqual(summary['minimum_deepest_mm'],2.5)
    return registered,rows,summary


class FixedPose(unittest.TestCase):
    def test_namespaced_settings(self):
        original = read(failed.BASE/'registration.json')['binding']
        cfg = read(current.SPEC)
        settings = read(HOME/current.study.prior.ID/'start.json')['settings']
        new = current.binding(original,cfg,settings)
        self.assertEqual(new['review'],list(current.bind.host.fsm.REVIEW))
        self.assertEqual(new['camera'],original['camera'])
        self.assertEqual(new['adjustment_protocol'],cfg)
        for key in ('review','camera'):
            with self.assertRaises(ValueError):
                current.binding(original,dict(cfg,**{key:'a'*64}),settings)
        with self.assertRaises(ValueError):
            current.binding(original,read(failed.SPEC),settings)
        with self.assertRaises(ValueError):
            current.binding(dict(original,review=[0,4.5,.08]),cfg,settings)
        self.assertEqual(live.ORDER[-2:],('staged','staged_confirm'))
        self.assertIn(b'and seq<=16)',live.script())
        self.assertNotIn(b'and seq<=16)',live.SHUTTER())
        self.assertEqual(cfg['seed_base'],read(failed.SPEC)['seed_base']+len(SLOTS))

    def test_no_second_opening_or_repeated_command(self):
        from types import SimpleNamespace as Sample
        from unittest.mock import patch
        token = ((7,1.,2.,3.,4.,5.,6.),14.)
        w = Sample(bitten=True,position=6,active=None,permit=None,armed_verb=None,next_permit=None,
                   authorizer=None,index={'psm2':7},cutter='psm2',receiver=Sample(failed=False,sequence=14,count=4),
                   truth=Sample(strict=True),markers=False,spent=True,advanced=True,sim=Sample(getSimulationTime=lambda:14.))
        with patch.object(live.sync.monitor.Synchronous,'call',return_value=True) as send:
            for name,args in (('setGrip',(7,.5)),('setRCMTarget',token[0]),('setToolPose',(7,1.))):
                w.adjustment = token
                with self.assertRaises(ValueError):
                    live.World.call(w,name,*args)
                self.assertIsNone(w.adjustment)
                self.assertEqual(w.position,6)
            w.adjustment = (token[0],13.95)
            with self.assertRaises(ValueError):
                live.World.call(w,'setToolPose',*token[0])
            send.assert_not_called()
            w.adjustment = token
            self.assertTrue(live.World.call(w,'setToolPose',*token[0]))
            self.assertIsNone(w.adjustment)
            self.assertEqual(w.position,7)
            w.adjustment = token
            with self.assertRaises(ValueError):
                live.World.call(w,'setToolPose',*token[0])
            send.assert_called_once_with(w,'setToolPose',*token[0])

    def test_optical_residuals_and_separate_clocks(self):
        import phase4_adjustment_stops as stops
        folder = HOME/stops.ID
        rows = read(folder/'scores.json')
        self.assertEqual(stops.registration(),read(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'f59e89305dc1f1a44f68e695bba394dcf83594006ba112ded50fe9c6b73bfc0a')
        report = stops.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,start=sha(folder/'start.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertEqual([report[k] for k in ('pairs','over_limit','over_limit_depth_alone',
                                              'visits','timely_200_ms','second_bites')],[8,2,1,114,0,0])
        self.assertLess(rows[SLOTS[0]]['pairs']['park']['midpoint']['xyz_mm'][2],-.049)
        self.assertLess(rows[SLOTS[1]]['pairs']['near']['midpoint']['xyz_mm'][2],-.12)
        self.assertTrue(all(v>.05 for v in rows[SLOTS[2]]['proposals'].values()))
        staged = rows[SLOTS[3]]['adjusted']
        self.assertEqual([v['stable'] for v in staged.values()],[True,False])
        for record in staged.values():
            for k,check in record['checks'].items():
                self.assertGreaterEqual(check['clearance_mm'],.40)
                self.assertEqual(check['geometry'],k.startswith('uncut_'))
                self.assertEqual(check['aligned'],k.startswith('uncut_'))
        self.assertGreater(report['max_angle_deg'],5.)
        self.assertFalse(report['authority'] or report['qualification'])
        rows[SLOTS[0]]['pairs']['park']['midpoint']['norm_mm'] = .049
        with self.assertRaisesRegex(ValueError,'wrong camera distance'):
            stops.summarize(rows)

    def test_aborted_configuration(self):
        registered,rows,report = archive(self,failed,'ddaec4c1645656db2510ba28152471387218b6502b2198f356cd415cc0d389e6','49825d2f7b8dece65b361e99c0c661e8c408c136c32043951e5dea8aa4a2458a')
        self.assertEqual(registered['binding']['review'],sha(failed.BASE/'continuation/summary.json'))
        self.assertEqual([report[k] for k in ('native_bites','verified_bites','approached','adjusted','verified')],
                         [0]*5)
        self.assertEqual(report['stops'],dict.fromkeys(SLOTS,'different review station'))
        self.assertFalse(report['passed'])
        for row in rows.values():
            self.assertEqual(list(row['observations']),['reference','stage','arrival'])
            self.assertEqual(row['support']['steps'],144)
            self.assertFalse(row['binding'] or row['bite'] or row['adjustment']['issued'])

    def test_new_optical_stops(self):
        registered,rows,report = archive(self,current,'8f294df0ddecb4d2a74bfb57f334647871e372abc68a4b3f77c923bad2eb8a2d','651187c7443a167f5aa907ce65854eb951c8d143ab1486b401543166b6217df8')
        self.assertEqual(registered['binding']['review'],[0,4.5,.088])
        self.assertEqual(registered['binding']['adjustment_protocol'],read(current.SPEC))
        self.assertEqual([report[k] for k in ('verified_bites','reviews','approached','adjusted',
                                               'confirmed','verified','verified_hold','steps')],
                         [4,4,2,1,0,0,48,1060])
        self.assertFalse(report['passed'])
        self.assertEqual([r['support']['steps'] for r in rows.values()],[249,265,265,281])
        self.assertEqual([r['continuation']['issued'] for r in rows.values()],[False,True,True,True])
        self.assertEqual([r['continuation']['confirmed'] for r in rows.values()],[False,False,True,True])
        self.assertEqual([r['adjustment']['issued'] for r in rows.values()],[False,False,False,True])
        adjustment = rows[SLOTS[-1]]['adjustment']
        self.assertEqual(adjustment['poses'],[True,True])
        self.assertAlmostEqual(adjustment['closed_mm'],.05983454,places=6)
        self.assertEqual(report['visits']['n'],8)
        self.assertEqual(report['visits']['timely_200_ms'],0)
        self.assertEqual(report['opened']['timely_200_ms'],6)
        for i,key,ms in ((1,'open',210.2757),(3,'advanced',215.9714)):
            event = rows[SLOTS[i]]['stationary'][key]
            self.assertEqual(event,dict(ms=ms,functional=True,timely_200_ms=False,strict=False))
            self.assertTrue(rows[SLOTS[i]]['bite']['passed'])
        changed = deepcopy(rows)
        changed[SLOTS[1]]['stationary']['open']['timely_200_ms'] = True
        with self.assertRaisesRegex(ValueError,'unverified clock'):
            audit.summarize(changed)


if __name__=='__main__':
    unittest.main()
