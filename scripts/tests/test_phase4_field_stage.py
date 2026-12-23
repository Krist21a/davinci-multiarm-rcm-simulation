"""The camera step must be attributable to a fresh decision and a verified physical arrival."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_field_stage_v1 as exp
import phase4_field_stage_audit as audit
from run_phase4_field_stage_v1 import ROOT,HOME,live,sha,read


class StagedAfterRotation(unittest.TestCase):
    def test_registration(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        folder = root/'field'
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241232)
        self.assertEqual(read(exp.SPEC)['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(read(exp.SPEC)['inherit'],exp.previous.ID)
        self.assertEqual(read(exp.SPEC)['authority'],'closed_approach_and_placement_only')
        self.assertEqual(exp.transfer.NOISE,read(exp.SPEC)['noise_family'])
        self.assertFalse(read(exp.SPEC)['qualification'])
        for k,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),pin,k)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'2baf9520e3c5ff2b5eeddbd91d34c9f8d561e69076e1e4c63438130af1bfb8b5')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'952c1d9cc7bb19db91c53d058719f0c6a787f9a9b9d11dc89b5eecde2176353b')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        for name in ('audit','continuation','chain','field'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(folder/'start.json')
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)
        self.assertEqual(sha(folder/'lock.json'),'ef832b404576510199cbfebde400cdba29b72b512dd6a97e254c195895e575c4')

        self.assertEqual(sha(folder/'summary.json'),'bd5bb4422ab59c076fcdede2cb29d161d88d15b84c0170b014147468652c72f6')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows,batch)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.audit.__file__)),
            parent=sha(Path(audit.audit.chain.__file__))))
        self.assertFalse(report['complete_cuts'] or report['active_recovery'] or report['authority']
                         or report['qualification'])
        self.assertEqual(report['passed'],report['verified']==4)
        self.assertEqual([r['outcome'] for r in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['observations'],report['restored'])
        self.assertEqual(report['off_axis'],0)
        self.assertEqual(report['extra'],sum('extra' in r['field'] for r in rows.values()))
        self.assertEqual(report['extension'],sha(Path(audit.parked.__file__)))
        self.assertEqual(report['stage_audit'],sha(Path(audit.__file__)))
        self.assertEqual(report['worker'],sha(exp.task.WORKER))
        for slot,r in rows.items():
            extra = r['field'].get('extra')
            for tag in ('field_3','field_3_window','field_3_native'):
                self.assertEqual(slot+'/'+tag+'.npz' in raw,extra is not None)
            if extra:
                self.assertEqual(extra['tick'],r['field']['shots'][2]['tick']+1)
                self.assertTrue(extra['restored'])
                self.assertNotEqual(r['field']['scenario'],'view_bias')
                for move in r['field']['moves']:
                    if move['kind']=='restore':
                        self.assertEqual(move['start'],extra['tick'])
                        self.assertEqual(move['end'],r['support']['steps'])
                if 'depth' in extra:
                    self.assertTrue(extra['depth']['visible'])
                    moving = r['field']['scenario']=='occlusion_moving'
                    self.assertAlmostEqual(extra['offset_m'],.0012 if moving else 0.)
            if r['verified']:
                for key in exp.paired.KEYS:
                    for kind,_ in exp.paired.VIEWS:
                        self.assertIn(slot+'/'+key+'_'+kind+'.npz',raw)
                self.assertEqual(r['closures'],2)
                self.assertTrue(r['support']['safe'] and r['damage']['exact'])
                self.assertEqual(r['damage']['lost'],10)
            field = r['field']
            if field['complete'] and field['decision']['status']=='REQUEST':
                bad = deepcopy(field)
                bad['decision']['target'][0] += 1.
                with self.assertRaises(ValueError):
                    audit.base.confirm(bad)
        copy = deepcopy(rows)
        item = next(v for r in copy.values() for v in r['visits'].values())
        item['performance']['individual_200_ms'] = not item['performance']['individual_200_ms']
        with self.assertRaises(ValueError):
            audit.summarize(copy,batch)

    def test_staged_receipts(self):
        root = HOME/exp.ID
        files = read(root/'lock.json')
        rows = read(root/'field/scores.json')
        batch = read(root/'registration.json')
        staged = []
        for n,r in rows.items():
            info = r['field'].get('approach')
            if not info or not info['issued']:
                self.assertLessEqual(r['support']['steps'],357)
                continue
            detail = info['correction']
            tags = exp.transfer.SHOTS if detail else exp.transfer.TAGS
            for j,key in enumerate(tags):
                proof = info['frames'][j]['witness']
                self.assertEqual(proof['serial'],21+j)
                self.assertNotEqual(proof['work'],proof['window'])
                for label in ('','_window','_native','_work'):
                    self.assertIn(n+'/'+key+label+'.npz',files)
            self.assertEqual(len(info['after']),r['support']['steps']-372)
            if not detail:
                continue
            staged.append(n)
            self.assertEqual(detail['min_gap_mm'],min(detail['gap_mm']))
            self.assertEqual(len(detail['gap_mm']),16+int(info['restore'] is not None))
            for item in ('serial','work','frames','travel','reach'):
                bad = deepcopy(rows)
                case = bad[n]['field']['approach']
                if item=='serial':
                    case['frames'][2]['witness']['serial'] = 22
                if item=='work':
                    case['frames'][1]['witness']['work'] = case['frames'][0]['witness']['work']
                if item=='frames':
                    case['frames'].pop()
                if item=='travel':
                    case['correction']['travel_mm'] = .41
                if item=='reach':
                    case['correction']['remaining_mm'][-1] = .2
                with self.assertRaises(ValueError):
                    audit.summarize(bad,batch)
        self.assertTrue(staged)
        self.assertEqual(len(staged),read(root/'field/summary.json')['adjustments'])

    def test_wrong_shutter_or_move(self):
        from types import SimpleNamespace
        world = dict(transfer=None,position=16,ticket=object(),locked=False,
                     sim=SimpleNamespace(getSimulationTime=lambda:18.),
                     receiver=SimpleNamespace(count=6,sequence=22),
                     adjustment_ticket=('setToolPose',(2,1.),18.))
        for tag,value in [('position',15),('locked',True),('ticket',None),
                          ('receiver',SimpleNamespace(count=6,sequence=21)),
                          ('receiver',SimpleNamespace(count=8,sequence=22)),
                          ('adjustment_ticket',('setToolPose',(2,1.),17.))]:
            fake = SimpleNamespace(**dict(world,**{tag:value}))
            with self.assertRaisesRegex(ValueError,'unauthorized placement'):
                exp.transfer.World.call(fake,'setToolPose',2,1.)
        for name in ('setGrip','setToolTarget','setRCMTarget','homeRCM'):
            with self.assertRaisesRegex(ValueError,'unauthorized placement'):
                exp.transfer.World.call(SimpleNamespace(**world),name,2,1.)
