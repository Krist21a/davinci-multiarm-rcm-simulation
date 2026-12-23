"""The camera step must be attributable to a fresh decision and a verified physical arrival."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_field_recheck_v2 as exp
import phase4_field_recheck_audit as audit
from run_phase4_field_recheck_v2 import ROOT,HOME,live,sha,read


class NativeAfterPark(unittest.TestCase):
    def test_registration(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        folder = root/'field'
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241232)
        self.assertEqual(read(exp.SPEC)['rejection'],sha(HOME/exp.rejected.ID/'field/summary.json'))
        self.assertEqual(read(exp.SPEC)['inherit'],exp.rejected.ID)
        for k,v in read(exp.rejected.SPEC).items():
            if k not in ('inherit','id'):
                self.assertEqual(read(exp.SPEC)[k],v,k)
        for k,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),pin,k)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'32f7ff9cdac92e0cf36c6a04833ce7f57f919c12bdc906f211319fab95da8df1')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'47d738b86b81842efb70af2c744dadb3cb2250ddf6e5f1bffb6be93bb17bd805')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        for name in ('audit','continuation','chain','field'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(folder/'start.json')
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)
        self.assertEqual(sha(folder/'lock.json'),'d4546eef9efeae532e749c1a7c174c215e5530a30bc0b2f5d980356de71dc521')

        self.assertEqual(sha(folder/'summary.json'),'ed1392d5869cb2f065ffc1f14f2b2afc1c8cfa04b105d90541a78b00dd06b642')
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
        self.assertEqual(report['extension'],sha(Path(audit.__file__)))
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


    def test_isolated_when_resident(self):
        from unittest.mock import patch
        work = exp.task.eyes.work
        original = (work.SHAPE,work.__file__)
        with patch.multiple(work,SHAPE=(1088,1152),__file__=exp.candidate.__file__):
            other = exp.isolated.native()
            self.assertIsNot(other,work)
            self.assertEqual(other.SHAPE,(1440,1920))
            self.assertEqual(other.CALIBRATION,work.CALIBRATION)
            self.assertEqual(Path(other.__file__),exp.isolated.SOURCE)
            self.assertEqual(work.SHAPE,(1088,1152))
            self.assertEqual(work.__file__,exp.candidate.__file__)
        self.assertEqual((work.SHAPE,work.__file__),original)
