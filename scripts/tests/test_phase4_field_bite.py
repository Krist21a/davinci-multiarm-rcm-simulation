"""Archive the three failed dispatches separately from the camera refusal."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_field_bite_v1 as exp
import phase4_field_bite_audit as audit
from run_phase4_field_bite_v1 import ROOT,HOME,live,sha,read


class ArrivalDispatchRecord(unittest.TestCase):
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
        self.assertEqual(sha(check),'29da6693e5107fc38eb8562c4953c848d2845fe5862731b4a50424e673222290')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'77ee194e30bcb28c2334f50daaefbbc2ea172d4dfdfe2a28d410a5ea499b4a8b')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        for name in ('audit','continuation','chain','field'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(folder/'start.json')
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)
        self.assertEqual(sha(root/'remote/lock.json'),'97515b237844a91582a37b755a8e967ba6ed90aaca22931760b9a43814aa0095')

        self.assertEqual(sha(folder/'summary.json'),'3d6795f33f7ed5d013bc4463782a90db54ecb69436532eb641ab8e77f7fe9f64')
        start = read(root/'remote/start.json')
        self.assertEqual(start['field'],sha(folder/'lock.json'))
        self.assertEqual(start['physical'],sha(root/'lock.json'))
        self.assertEqual(sha(root/'remote/start.json'),read(root/'remote/lock.json')['start'])
        for k,pin in start['inputs'].items():
            self.assertEqual(sha(ROOT/k),pin,k)
        rows = read(folder/'scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            remote=sha(root/'remote/lock.json'),physical=sha(root/'lock.json'),
            scores=sha(folder/'scores.json'),scorer=sha(Path(audit.__file__))))
        self.assertFalse(report['third'] or report['off_axis'] or report['qualification'] or report['authority'])
        self.assertEqual(report['closures'],8)
        self.assertEqual(report['exact_two'],4)
        self.assertEqual(report['safe'],4)
        self.assertEqual(report['dispatch'],3)
        self.assertEqual(report['optical'],1)
        self.assertEqual(report['paired'],4)
        self.assertEqual(report['steps'],1470)
        for n,row in rows.items():
            self.assertEqual(row['outcome'],read(root/'outcomes.json')[n])
            self.assertEqual(row['stop']['kind']=='optical',row['stop']['field']['scenario']=='view_bias')
            for k in (*exp.transfer.NAMES,*exp.transfer.stage.SHOTS):
                self.assertNotIn(n+'/'+k+'.npz',raw)

    def test_dispatch_cannot_count_as_observation(self):
        rows = read(HOME/exp.ID/'field/scores.json')
        slot = next(n for n,r in rows.items() if r['stop']['kind']=='dispatch')
        for name,value in [('reason','optical failure'),('serial',21),('steps',372),('frames',1)]:
            altered = deepcopy(rows)
            altered[slot]['stop'][name] = value
            with self.assertRaises(ValueError):
                audit.summarize(altered)
        altered = deepcopy(rows)
        altered[slot]['paired']['identical'] -= 1
        with self.assertRaises(ValueError):
            audit.summarize(altered)
