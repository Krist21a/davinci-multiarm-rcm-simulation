"""All second strokes reached the registered hold. Keep the remaining optical refusal."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v10 as exp


class ReserveOutcome(unittest.TestCase):
    def test_sealed_rehearsal(self):
        p = exp.HOME/exp.ID
        batch = exp.read(p/'registration.json')
        self.assertEqual(batch,exp.inputs())
        self.assertEqual(exp.read(p/'lock.json')['registration.json'],exp.sha(p/'registration.json'))
        for step in ('audit','continuation','chain','recovery'):
            self.assertEqual(exp.read(p/step/'lock.json')['start'],exp.sha(p/step/'start.json'))
        root = p/'recovery'
        rows = exp.read(root/'scores.json')
        report = exp.read(root/'summary.json')
        self.assertEqual(exp.sha(root/'summary.json'),'e76ce2d9311e24848729f25baea66332d9c9afdb20279d675e4946129b20b12e')
        self.assertEqual(report,dict(exp.summarize(rows,batch),physical=exp.sha(p/'lock.json'),
            lock=exp.sha(root/'lock.json'),scores=exp.sha(root/'scores.json'),
            scorer=exp.sha(Path(exp.audit.__file__)),parent=exp.sha(Path(exp.audit.chain.__file__))))
        self.assertEqual([x['verified'] for x in rows.values()],[True,False,True,True])
        self.assertEqual([x['closures'] for x in rows.values()],[2,2,2,2])
        self.assertFalse(report['passed'] or report['qualification'] or report['complete_cuts'])
        self.assertEqual((report['transverse_requests'],report['incorrect_requests']),(6,0))
        self.assertEqual((report['safe'],report['off_axis'],report['observations']),(4,0,13))
        for k in (1,3):
            rec = rows['probe_%d_0'%k]['recovery']
            self.assertEqual(rec['movement']['physical_pairs'],63)
            self.assertEqual(rec['requested_mm'],1.5)
            for s in rec['shots'][:3]:
                self.assertEqual(s['hd']['action'],'missing')
                self.assertEqual(s['transverse']['action'],'would_pull')
                self.assertTrue(s['physical']['span']['agrees'])
        stop = rows['probe_1_0']['recovery']['shots'][-1]
        self.assertFalse(stop['consumed'])
        self.assertEqual(stop['hd']['action'],'overstretch_veto')
        self.assertEqual(stop['physical']['span']['action'],'in_band')
        self.assertTrue(stop['physical']['outer_stable'])
        for s in rows['probe_3_0']['recovery']['shots'][-2:]:
            self.assertEqual(s['hd']['action'],s['transverse']['action'])
            self.assertEqual(s['hd']['action'],'in_band')
            self.assertTrue(s['physical']['span']['agrees'] and s['physical']['outer_stable'])
