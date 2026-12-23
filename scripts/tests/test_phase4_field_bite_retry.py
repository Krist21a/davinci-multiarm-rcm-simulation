"""The camera step must be attributable to a fresh decision and a verified physical arrival."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_field_bite_v2 as exp
import phase4_field_bite_retry_audit as audit
from run_phase4_field_bite_v2 import ROOT,HOME,live,sha,read


class ThirdStrokeReceipts(unittest.TestCase):
    def test_registration(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        folder = root/'field'
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241232)
        self.assertEqual(read(exp.SPEC)['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(read(exp.SPEC)['inherit'],exp.previous.ID)
        self.assertEqual(read(exp.SPEC)['authority'],'one_third_stroke')
        self.assertEqual(exp.transfer.NOISE,read(exp.SPEC)['noise_family'])
        self.assertFalse(read(exp.SPEC)['qualification'])
        for k,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),pin,k)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'45c91c1fcf2f9bdb7bfb0c4fa0a6dfe69713ac5ee91815a85cebeefc66db0131')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'9413187a40807f4d5f2abb9d6612c31e5909fdb31fdd44547e2015e4343e5273')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        for name in ('audit','continuation','chain','field'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(folder/'start.json')
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)
        self.assertEqual(sha(folder/'lock.json'),'24fc55cc8aa068c2cac120192ed75a21a52225423048d565073c0dfb0184a351')
        self.assertEqual(sha(folder/'summary.json'),'ce6586c78a66f45e216481d30e0ea2739d89f0a074024276b6503665eb8842ab')
        self.assertEqual(sha(ROOT/'scripts/analysis/phase4_field_bite_window_score.py'),'6a79885260c417477941085dcf055a96a4bd50aea244aa2bfdd290898a2d3b1d')
        rows = read(folder/'scores.json')
        summary = audit.summarize(rows,batch)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
            optical=sha(HOME/'phase4_field_bite_replay_v2/lock.json'),physical=sha(root/'lock.json'),
            scores=sha(folder/'scores.json'),scorer=sha(Path(audit.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertEqual(read(exp.SPEC)['retry'],sha(HOME/exp.failed.ID/'field/summary.json'))
        self.assertEqual(summary['paired'],4)
        self.assertEqual(summary['safe'],4)
        self.assertFalse(summary['complete_cuts'] or summary['qualification'] or summary['authority'])
        self.assertEqual(summary['closures'],8+summary['third'])
        self.assertEqual(summary['attempts'],3)
        for n,row in rows.items():
            self.assertEqual(row['outcome'],read(root/'outcomes.json')[n])
            self.assertEqual(bool(row['stroke']),row['scenario']!='view_bias')
            act = row['stroke']
            if act:
                for i,e in enumerate(act['frames']):
                    for suffix in ('','_work'):
                        self.assertIn(n+'/'+e['name']+suffix+'.npz',raw)
                    for key in ('serial','step','work','accepted'):
                        bad = deepcopy(rows)
                        f = bad[n]['stroke']['frames'][i]
                        if key=='work':
                            f[key] = f['digest']
                        elif key=='accepted':
                            f[key] = not f[key]
                        else:
                            f[key] += 1
                        with self.assertRaises(ValueError):
                            audit.summarize(bad,batch)

    def test_no_reuse_or_extra_command(self):
        root = HOME/exp.ID
        rows = read(root/'field/scores.json')
        batch = read(root/'registration.json')
        name = next(n for n,r in rows.items() if r['stroke'])
        for kind in ('serial','closure','step','amount','reserve','grip'):
            bad = deepcopy(rows)
            cycle = bad[name]['stroke']
            if kind=='serial':
                cycle['commands'][0]['serial'] += 1
            if kind=='closure':
                cycle['closed'] = not cycle['closed']
            if kind=='step':
                cycle['commands'][0]['start'] -= 1
            if kind=='amount':
                cycle['reserve']['forward_mm'] = cycle['reserve']['cap_mm']+.1
            if kind=='reserve':
                cycle['reserve']['token'] = [1,13]
            if kind=='grip':
                bad[name]['support'][audit.ARMS[0]]['retained'] = 2
            with self.assertRaises(ValueError):
                audit.summarize(bad,batch)
