"""Audit both stops, including the one unchanged and the one shortened recovery."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v11 as exp


class DampedOutcome(unittest.TestCase):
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
        self.assertEqual(exp.sha(root/'summary.json'),'0666a4d80a1b0c0c6ce46b692c50b12bdd46a6d0957c5fa1e7bd69317e35e056')
        self.assertEqual(report,dict(exp.summarize(rows,batch),physical=exp.sha(p/'lock.json'),
            lock=exp.sha(root/'lock.json'),scores=exp.sha(root/'scores.json'),
            scorer=exp.sha(Path(exp.audit.__file__)),parent=exp.sha(Path(exp.audit.chain.__file__))))
        self.assertEqual([x['verified'] for x in rows.values()],[True,False,True,False])
        self.assertEqual([x['closures'] for x in rows.values()],[2,2,2,2])
        self.assertFalse(report['passed'] or report['qualification'] or report['complete_cuts'])
        self.assertEqual((report['transverse_requests'],report['incorrect_requests']),(6,0))
        self.assertEqual((report['safe'],report['off_axis'],report['observations']),(4,0,13))
        self.assertEqual(len(report['shorter']),1)
        change = report['shorter'][0]
        self.assertEqual((change['slot'],change['tick']),('probe_1_0',464))
        self.assertAlmostEqual(change['nominal_mm'],.3)
        self.assertAlmostEqual(change['requested_mm'],.8/3.)
        self.assertEqual(sum(r['support']['steps'] for r in rows.values()),1675)
        for k,count,amount in ((1,62,1.2+.8/3.),(3,63,1.5)):
            rec = rows['probe_%d_0'%k]['recovery']
            self.assertEqual(rec['movement']['physical_pairs'],count)
            self.assertAlmostEqual(rec['requested_mm'],amount)
            for step in rec['shots'][:3]:
                self.assertEqual(step['hd']['action'],'missing')
                self.assertEqual(step['transverse']['action'],'would_pull')
                self.assertTrue(step['physical']['span']['agrees'])
            stop = rec['shots'][-1]
            self.assertFalse(stop['consumed'])
            self.assertEqual(stop['hd']['action'],'overstretch_veto')
            self.assertEqual(stop['transverse']['action'],'in_band')
            self.assertEqual(stop['physical']['span']['action'],'in_band')
            self.assertTrue(stop['physical']['outer_stable'])
        self.assertEqual(rows['probe_3_0']['recovery']['shots'][-2]['decision']['transition'],
                         'CONFIRM_SECOND_READ')
