"""The camera step must be attributable to a fresh decision and a verified physical arrival."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_field_approach_v1 as exp
import phase4_field_approach_audit as audit
from run_phase4_field_approach_v1 import ROOT,HOME,live,sha,read


class ClosedAfterRotation(unittest.TestCase):
    def test_registration(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        folder = root/'field'
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241232)
        self.assertEqual(read(exp.SPEC)['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(read(exp.SPEC)['inherit'],exp.previous.ID)
        self.assertEqual(read(exp.SPEC)['authority'],'one_closed_approach_only')
        self.assertEqual(exp.transfer.NOISE,read(exp.SPEC)['noise_family'])
        self.assertFalse(read(exp.SPEC)['qualification'])
        for k,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),pin,k)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'6a2c9f64b11770d948e1640ec57640f5d733ccb57864feb00fd371be3c14b71e')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'5b363802cd4a135020330be4b8fd771b09d618feb7e0bff35898a50b6f2806ff')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        for name in ('audit','continuation','chain','field'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(folder/'start.json')
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)
        self.assertEqual(sha(folder/'lock.json'),'c6b6e441a914b7d723bc9bb7c5b98091c2d56200b469c1890d988a585a90ae71')

        self.assertEqual(sha(folder/'summary.json'),'86f9b1d56f45b1a3eabc15c08485335135c4f3f1cc07a8221ca5ac3e1264c02f')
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
        self.assertEqual(report['transfer_audit'],sha(Path(audit.__file__)))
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

    def test_observed_closed_motion(self):
        folder = HOME/exp.ID/'field'
        rows = read(folder/'scores.json')
        reg = read(folder.parent/'registration.json')
        data = read(folder.parent/'lock.json')
        reviewed = []
        for slot,episode in rows.items():
            field = episode['field']
            motion = field.get('approach')
            sent = bool(motion and motion['issued'])
            steps = episode['support']['steps']
            for tag in exp.transfer.TAGS:
                for suffix in ('','_window','_native'):
                    self.assertEqual(slot+'/'+tag+suffix+'.npz' in data,sent)
            if not sent:
                self.assertLessEqual(steps,357)
                continue
            reviewed.append(slot)
            self.assertEqual(steps,372+int(field['scenario']!='nominal'))
            self.assertEqual(motion['samples'],steps-356)
            self.assertEqual(motion['min_gap_mm'],min(motion['gap_mm']))
            self.assertLess(motion['travel_mm'],13.)
            self.assertLess(max(motion['remaining_mm'][14:]),.001)
            self.assertEqual([frame['step'] for frame in motion['frames']],[371,372])
            if motion['restore']:
                self.assertEqual(motion['restore']['target'],list(exp.transfer.HOME))
                self.assertGreater(motion['restore']['end'],motion['frames'][-1]['stamp'])
            if field['scenario'].startswith('occlusion_'):
                self.assertTrue(all(p['depth']['visible'] for p in motion['frames']))
            for key in ('gap_mm','frames','remaining_mm'):
                wrong = deepcopy(rows)
                wrong[slot]['field']['approach'][key].pop()
                with self.assertRaises(ValueError):
                    audit.summarize(wrong,reg)
        self.assertEqual(len(reviewed),read(folder/'summary.json')['transfers'])
        self.assertTrue(reviewed)

    def test_one_use_command(self):
        from types import SimpleNamespace
        call = ('setToolPose',(2,1.),17.)
        world = SimpleNamespace(transfer=call,position=15,locked=False,
                                ticket=object(),sim=SimpleNamespace(getSimulationTime=lambda:17.))
        for name,args in [('setGrip',(2,1.)),('setToolTarget',(2,1.)),('setRCMTarget',(2,1.)),
                          ('homeRCM',(2,1.)),('setToolPose',(2,2.))]:
            with self.assertRaisesRegex(ValueError,'one closed approach'):
                exp.transfer.World.call(world,name,*args)
        for tag,value in [('position',16),('locked',True),('ticket',None),
                          ('transfer',('setToolPose',(2,1.),12.))]:
            fake = SimpleNamespace(**dict(vars(world),**{tag:value}))
            with self.assertRaisesRegex(ValueError,'one closed approach'):
                exp.transfer.World.call(fake,call[0],*call[1])
