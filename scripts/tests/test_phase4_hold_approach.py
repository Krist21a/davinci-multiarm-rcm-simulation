"""Check closed-approach auxiliary images independently of the guarded control chain."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import run_phase4_hold_approach as live
from run_phase4_hold_approach import HOME,sha,read
import phase4_hold_approach_audit as audit
import phase4_hold_chords as chords


class HoldStop(unittest.TestCase):
    def setUp(self):
        self.data = {}
        for name in live.SLOTS:
            rows = {}
            for i,tag in enumerate(live.ROLES):
                rows[tag] = dict(ms=20.,acquisition_ms=100.,sum_ms=120.,good=True,action='in_band',
                                 error=.12,mad=.15,rows=[4,5,6],counted=i>0,digest=name+tag,
                                 staging_available=False)
            self.data[name] = dict(rows=rows,first_break=None,complete=True,control_ms=20.)

    def summary(self):
        return audit.summarize(live,self.data,dict(passed=True))

    def test_first_refusal_is_terminal_but_later_diagnostics_stay_visible(self):
        self.assertTrue(self.summary()['passed'])
        seq = self.data[live.SLOTS[0]]
        seq.update(first_break='near',complete=False)
        seq['rows']['near'].update(action='would_pull',good=False,error=.121)
        with self.assertRaisesRegex(ValueError,'credited after refusal'):
            self.summary()
        for tag in live.ROLES[3:]:
            seq['rows'][tag]['counted'] = False
        current = self.summary()
        self.assertEqual((current['isolated'],current['followups'],current['complete']),(23,19,3))
        self.assertFalse(current['passed'] or current['online_hold'] or current['authority'])

    def test_short_history_stays_in_denominator(self):
        seq = self.data[live.SLOTS[0]]
        seq['rows'].pop('park')
        seq['complete'] = False
        self.assertEqual(self.summary()['shots'],31)
        self.assertFalse(self.summary()['passed'])
        seq['rows'].pop('arrival')
        with self.assertRaises(ValueError):
            self.summary()

    def test_bounds_and_reused_evidence(self):
        first = self.data[live.SLOTS[0]]
        row = first['rows']['adjusted']
        for key,bad in (('error',-.12001),('mad',.151),('rows',[4,5]),
                        ('digest',first['rows']['near']['digest']),('sum_ms',30.)):
            before = row[key]
            row[key] = bad
            with self.assertRaises(ValueError):
                self.summary()
            row[key] = before
        first['control_ms'] = 200.01
        self.assertFalse(self.summary()['passed'])
        self.assertFalse(audit.summarize(live,self.data,dict(passed=False))['passed'])

class ApproachEvidence(unittest.TestCase):
    def test_hold_images_and_motion_are_independently_bound(self):
        folder = HOME/live.ID
        batch = read(folder/'registration.json')
        lock = read(folder/'lock.json')
        motion = read(folder/'audit/summary.json')
        grades = read(folder/'audit/scores.json')
        plan,seal,report,summary = [read(folder/'hold'/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(batch['passive_hold'],read(live.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],batch['passive_hold']['seed_base'])
        for k,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),pin,k)
        self.assertEqual(lock['registration.json'],sha(folder/'registration.json'))
        self.assertEqual(motion['start'],plan['registration'])
        self.assertEqual(motion['start'],lock['registration.json'])
        self.assertEqual(sha(folder/'lock.json'),plan['lock'])
        self.assertEqual(motion['lock'],plan['lock'])
        self.assertEqual(sha(folder/'audit/summary.json'),summary['motion_summary'])
        self.assertEqual(sha(folder/'audit/scores.json'),motion['scores'])
        self.assertEqual(sha(folder/'hold/lock.json'),summary['lock'])
        self.assertEqual(sha(folder/'hold/start.json'),seal['start'])
        self.assertEqual(sha(folder/'hold/scores.json'),summary['scores'])
        self.assertEqual(list(seal['files']),[n+'.json' for n in live.SLOTS])
        for k,v in audit.control.summarize(grades).items():
            self.assertEqual(motion[k],v,k)
        for k,v in audit.summarize(live,report,motion).items():
            self.assertEqual(summary[k],v,k)
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['online_hold'])
        self.assertFalse(motion['closures'] or motion['advance_authority'] or motion['cut_authority'])
        self.assertEqual(summary['lock'],'15a2e31f909aef4b0f1f47346d04eb71a961feea7d3367f9b3b78b99f0e0d531')
        self.assertEqual(sha(folder/'hold/summary.json'),'bd99944270df48468ca92c1927149b29b7f47325d8915924ecb8bee17ad0d2c7')
        self.assertTrue(motion['passed'])
        self.assertFalse(summary['passed'])
        self.assertEqual((motion['shots'],motion['static_passed'],motion['support_steps']),(36,8,828))
        self.assertEqual((summary['arrival'],summary['followups'],summary['isolated'],summary['complete']),(3,3,8,0))
        self.assertEqual([v['first_break'] for v in report.values()],['near','arrival','near','near'])
        for name,run in report.items():
            # The simulation clock is already running before the monitored preload starts.
            reference = run['rows']['reference']
            for tag,r in run['rows'].items():
                self.assertIn(name+'/hold_'+tag+'.npz',lock)
                self.assertIn(tag,grades[name]['observations'])
                self.assertEqual(r['steps'],batch['passive_hold']['steps'][live.ROLES.index(tag)])
                self.assertAlmostEqual((r['steps']-reference['steps'])*.05,r['stamp']-reference['stamp'])
                self.assertEqual(r['lifted'],sum(r['by_column']))
                if tag in ('near','verify','adjusted','settled'):
                    self.assertEqual(r['action'],'missing')
                    self.assertEqual(r['by_column'][1:],[0,0,0])
        self.assertEqual(len([k for k in lock if '/hold_' in k]),summary['shots'])

class MaterialCheck(unittest.TestCase):
    def test_spans_use_only_the_measured_rows_and_preserve_sign(self):
        xyz = np.zeros((14,24,3))
        xyz[:,:,0] = np.arange(24)*.001
        changed = xyz.copy()
        changed[4:7,14,0] -= .0002
        changed[7,14,0] += .0005
        a = chords.delta(xyz,changed,[4,5,6],[1,14])
        self.assertAlmostEqual(a['mm'],.2)
        self.assertEqual(a['action'],'would_pull')
        self.assertEqual(chords.delta(changed,xyz,[4,5,6],[1,14])['action'],'overstretch_veto')
        self.assertEqual(chords.delta(xyz,changed,[4,5,6],[1,22])['action'],'in_band')
        self.assertEqual(chords.action([-.2,-.2,.2,.2])['action'],'dispersion')
        self.assertEqual(chords.action([.12]*4)['action'],'in_band')
        for rows,pair in [([4,4,5],[1,14]),([4,5],[1,14]),([4,5,6],[9,14])]:
            with self.assertRaises(ValueError):
                chords.delta(xyz,changed,rows,pair)

    def test_visible_and_hidden_measurements(self):
        xyz = np.zeros((14,24,3))
        xyz[:,:,2] = .13
        meta = dict(cam_R=np.eye(3),cam_t=np.zeros(3))
        for depth,key in ((.13,'consistent'),(.12,'foreground'),(.14,'behind'),(0.,'missing')):
            result = chords.project(xyz,meta,np.full((960,1280),depth))
            self.assertEqual(result[key],[4]*4)
        xyz[:,:,0] = 1.
        self.assertEqual(chords.project(xyz,meta,np.full((960,1280),.13))['outside'],[4]*4)

    def test_mechanical_diagnostic_matches_registered_shutters(self):
        folder = HOME/chords.ID
        plan,rows,stats = [read(folder/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(folder/'start.json'),stats['start'])
        self.assertEqual(sha(folder/'scores.json'),stats['scores'])
        for k,d in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),d,k)
        self.assertEqual(plan['motion'],sha(HOME/live.ID/'lock.json'))
        self.assertEqual(plan['observer'],sha(HOME/live.ID/'hold/lock.json'))
        prior = read(HOME/live.ID/'hold/scores.json')
        for name,record in rows.items():
            self.assertEqual(list(record),list(prior[name]['rows']))
            for tag,row in record.items():
                totals = np.asarray(list(row['ray_counts'].values())).sum(0)
                self.assertEqual(totals.tolist(),[4]*4)
                if tag in live.ROLES[2:]:
                    self.assertEqual(row['optical'],prior[name]['rows'][tag]['action'])
                    self.assertEqual(row['optical_mm'],prior[name]['rows'][tag]['error'])
        for k,v in chords.summarize(rows).items():
            self.assertEqual(v,stats[k])
        self.assertEqual(sha(folder/'summary.json'),'3d888b15f0dfcbedf5722139ef660e8c45c4ec92e705971a049542c835cd9bd9')
        self.assertEqual([stats[k] for k in ('all_spans','material_in_band','followups','matched')],[72,72,24,8])
        self.assertFalse(stats['passed'] or stats['authority'])
        for record in rows.values():
            for tag in ('near','verify','adjusted','settled'):
                self.assertEqual(record[tag]['ray_counts']['consistent'],[4,4,4,0])
                self.assertEqual(record[tag]['ray_counts']['foreground'],[0,0,0,4])


if __name__=='__main__':
    unittest.main()
