"""Bilateral arm movement, repeated physical states and the distinction from a full cut."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k)
                for k in ('task','analysis','tests','vision','learn','build')]
import phase4_stationary_balance as balance
import phase4_dual_confirmation_audit as dual
from phase4_stationary_balance import paired,read,sha,HOME,SLOTS,study


class Motion(unittest.TestCase):
    def test_pair_changes_are_inward_positive(self):
        tcp = np.zeros((3,2,3,4))
        u = np.array([0.,1.,0.])
        tcp[0,:,1,3] = [0.,.004]
        tcp[1,:,1,3] = [.0004,.0036]
        tcp[2,:,1,3] = [.0002,.0042]
        np.testing.assert_allclose(balance.displacement(tcp,u,1,2),[.4,.4])
        np.testing.assert_allclose(balance.displacement(tcp,u,1,3),[.2,-.2])
        with self.assertRaisesRegex(ValueError,'invalid bilateral'):
            balance.displacement(tcp,u,1,1)
        tcp[2,1,1,3] = np.nan
        with self.assertRaisesRegex(ValueError,'nonfinite motion'):
            balance.displacement(tcp,u,1,3)

    def test_paired_images_are_not_independent_material_conditions(self):
        x = dict(views=['a','b'],history='repeated',arms=[.2,-.2],moved=[True,True],
                 quiet_change=True,chords=True,reference=False,consistent=dict(local=True,width=True,joint=False))
        y = dict(x,views=['new','image'])
        r = balance.metrics([x,y])
        self.assertEqual((r['n'],r['unique_material'],r['unique_pairs']),(2,1,2))
        self.assertEqual((r['excluded_by_arms'],r['single_moving']),(2,0))
        self.assertEqual(r['methods']['local']['false'],2)
        self.assertEqual(r['methods']['joint']['false'],0)
        with self.assertRaisesRegex(ValueError,'changed bilateral'):
            balance.metrics([dict(x,reference=True)])

    def test_archive_failed_attempts_separately(self):
        root = HOME/study.LIVE
        error = read(root/'interruption.json')
        self.assertFalse(error['eligible'])
        self.assertFalse((root/'lock.json').exists())
        for f in ('registration.json','outcomes.json'):
            self.assertEqual(sha(root/f),error['files'][f])
        self.assertEqual(list(read(root/'outcomes.json').values()),['rejected']*2+['infrastructure_error']*2)
        self.assertTrue(all(x['exited'] and x['ports_free'] for x in error['rows'].values()))
        self.assertEqual(sha(paired.PROTOCOL),paired.PIN)
        self.assertEqual(read(paired.PROTOCOL)['interruption'],sha(root/'interruption.json'))

    def test_optical_and_mechanical_seals_and_noncompletions(self):
        p = HOME/paired.LIVE
        q = p/'dual'
        f = HOME/study.ID
        g = HOME/balance.ID
        main,local,arms = [read(folder/'summary.json') for folder in (q,f,g)]
        for folder,report in ((q,main),(f,local),(g,arms)):
            self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(sha(q/'summary.json'),local['paired'])
        self.assertEqual(sha(f/'summary.json'),arms['stationary'])
        self.assertEqual(sha(g/'start.json'),arms['start'])
        self.assertEqual(sha(g/'checked.json'),arms['checked'])
        self.assertEqual(sha(q/'lock.json'),main['lock'])
        self.assertEqual(sha(p/'lock.json'),read(q/'start.json')['physical'])
        self.assertEqual(sha(p/'recovery/summary.json'),main['recovery_pin'])
        self.assertEqual(sha(f/'lock.json'),paired.HISTORY)
        self.assertEqual(sha(f/'paired/lock.json'),local['fresh'])
        self.assertEqual(read(f/'paired/start.json')['protocol'],paired.PIN)
        for m in (q,f,f/'paired'):
            self.assertEqual(read(m/'lock.json')['start'],sha(m/'start.json'))
        records = read(q/'scores.json')
        for fn,report,rows in [(dual.summarize,main,records),
                              (paired.summarize,local,read(f/'scores.json')),
                              (balance.summarize,arms,read(g/'scores.json'))]:
            computed = fn(rows)
            self.assertEqual(computed,{k:report[k] for k in computed})
            self.assertFalse(report['qualification'])
            self.assertEqual(report['independent_trials'],0)
        self.assertEqual(main['attempts'],4)
        self.assertEqual(arms['current']['n'],local['live']['n'])
        self.assertEqual(arms['current']['normal'],local['live']['normal'])
        self.assertEqual(arms['history']['n'],104)
        self.assertEqual(main['matched'],4)
        self.assertFalse(main['complete'])
        self.assertEqual(main['verified'],0)
        self.assertEqual(main['paired_confirmations'],2)
        for case in ('missing','duplicate','displaced','unconfirmed','motion'):
            data = deepcopy(records)
            row = data[SLOTS[2]]
            reads = [x for x in row['rows'] if 'accepted' in x]
            if case=='missing':
                data.pop(SLOTS[-1])
            if case=='duplicate':
                reads[-1]['images'] = list(reads[-2]['images'])
            if case=='displaced':
                reads[-1]['tick'] += 1
            if case=='unconfirmed':
                reads[-1]['accepted'] = False
            if case=='motion':
                reads[-1]['events'] += 1
            with self.subTest(case=case),self.assertRaises(ValueError):
                dual.summarize(data)
