"""The camera step must be attributable to a fresh decision and a verified physical arrival."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_field_step_v2 as exp
import phase4_field_step_paused_audit as audit
from run_phase4_field_step_v2 import ROOT,HOME,live,sha,read


class FirstVisualStep(unittest.TestCase):
    def test_evidence(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        folder = root/'field'
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241124)
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'2aed06084aed86adb3745d4889c0cedf806eec81a5dde5d0cc554252d5fa52a9')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'c8863e390848504bc524a731770a308b33d7cfd5951ba300b665711a9a8680b3')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        for name in ('audit','continuation','chain','field'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(folder/'start.json')
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)
        self.assertEqual(sha(folder/'lock.json'),'f8fde095503b93c562c0d403e33464c8585cb6234e72b798dddfee83c7cdd452')
        self.assertEqual(sha(folder/'summary.json'),'2b708bb93406a6698c2656d7d757af4a76f4c79b15e84a299269d0687279c34c')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows,batch)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.chain.__file__))))
        self.assertFalse(report['complete_cuts'] or report['active_recovery'] or report['authority']
                         or report['qualification'])
        self.assertEqual(report['passed'],report['verified']==4)
        self.assertEqual([r['outcome'] for r in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['observations'],report['restored'])
        self.assertEqual(report['off_axis'],0)
        for r in rows.values():
            if r['verified']:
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
