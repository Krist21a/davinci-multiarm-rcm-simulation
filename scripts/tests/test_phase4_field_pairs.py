"""The camera step must be attributable to a fresh decision and a verified physical arrival."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_field_pairs_v1 as exp
import phase4_field_step_paused_audit as audit
from run_phase4_field_pairs_v1 import ROOT,HOME,live,sha,read


class PairedFieldStep(unittest.TestCase):
    def test_evidence(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        folder = root/'field'
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241232)
        self.assertEqual(batch['binding']['field_protocol']['sensor'],
                         sha(HOME/'phase4_parked_sensor_v1/summary.json'))
        self.assertEqual(read(exp.SPEC)['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'fdb75a45180438903f4f518f91efbf1aef80a960a218ba534056489a94b76bb0')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'d8cb88c5ffa12f690b228508d8890f89301818f2c8674d525c0ca14881680c98')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        for name in ('audit','continuation','chain','field'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(folder/'start.json')
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)
        self.assertEqual(sha(folder/'lock.json'),'b050e733028f6a3357c6e9afd586cac2a4c0fc9d40ca36ffa789b78645657268')
        self.assertEqual(sha(folder/'summary.json'),'b81cd386eec289904e5302494147426b10e8e596c27e200e1cfa2c34afd7d3a9')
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
        for slot,r in rows.items():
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
