"""A real first closure is required before any offline right-profile comparison."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('analysis','task','vision','tests')]
import phase4_open_contact_audit as audit
from phase4_open_contact_audit import capture,engine,sha,read


class OpenContact(unittest.TestCase):
    def test_entry_schedule_is_bound_to_apertures_and_step_times(self):
        events = [dict(t=i*.05,angles=q,tags=[f'a{j}_q{round(v*1.e6)}' for j,v in enumerate(q)],
                       contacts=[[],[]]) for i,q in enumerate(capture.profile())]
        poses = np.tile(np.eye(3,4),(32,2,1,1))
        engine.validate(events,poses)
        for j,k,v in [(3,'contacts',[[1],[]]),(10,'t',.475),(21,'tags',events[0]['tags']),
                      (16,'angles',[.075,.075])]:
            bad = deepcopy(events)
            bad[j][k] = v
            with self.assertRaises(ValueError):
                engine.validate(bad,poses)
        self.assertNotIn('S.contacts',engine.adapter())
        self.assertIn('invalidateAperture(i)',engine.adapter())

    def test_depth_is_approached_laterally_from_open(self):
        poses = np.tile(np.eye(3,4),(engine.PRE,2,1,1))
        u,v = np.eye(3)[:2]
        new = engine.offset(poses,u,v,[3.,3.5125])
        np.testing.assert_array_equal(poses[:,0],new[:,0])
        np.testing.assert_allclose(new[:,1,1,3],.0003)
        np.testing.assert_allclose(new[:8,1,0,3],np.repeat([-.0001,-.0002,-.0003,-.0004],2))
        np.testing.assert_allclose(new[8:,1,0,3],-.0004)
        with self.assertRaisesRegex(ValueError,'translation'):
            engine.offset(poses,u,v,[3.21,3.2125])

    def test_contact_geometry_and_terminal_monitor(self):
        contact = dict(node=10,lower=-.0001,upper=.0001,local_xyz=[.001,0.,.001])
        self.assertTrue(engine.contacts_match([contact],[contact]))
        for changed in [dict(node=11),dict(lower=-.00011),dict(local_xyz=[.001,0.,.002])]:
            self.assertFalse(engine.contacts_match([contact],[dict(contact,**changed)]))
        self.assertFalse(engine.contacts_match([contact],[]))

    def test_prescribed_topology_and_strain(self):
        xyz = np.zeros((14,24,3))
        xyz[:,12,0] = np.arange(14)*.001+.001
        rest = np.full(14,.001)
        for tick,expected in ((195,7.),(196,8.5),(299,8.5),(300,9.5)):
            self.assertAlmostEqual(engine.strain(xyz,rest,tick),expected)

    def test_four_fresh_histories(self):
        root = audit.HOME/audit.ID
        self.assertEqual(sha(root/'summary.json'),'5305d85701faf21863ba459d2f8588f5ae520f7e46112ce704ae5ccbd370b766')
        self.assertEqual(sha(root/'lock.json'),audit.RAW)
        self.assertEqual(audit.plan(),read(root/'review.json'))
        self.assertEqual(read(root/'outcomes.json'),dict.fromkeys(audit.SLOTS,'completed'))
        pins = read(root/'lock.json')
        for f in ('outcomes.json','registration.json'):
            self.assertEqual(pins[f],sha(root/f))
        rows = read(root/'scores.json')
        s = read(root/'summary.json')
        self.assertEqual(s,dict(audit.summarize(rows),review=sha(root/'review.json'),
            scores=sha(root/'scores.json'),baseline=s['baseline'],raw=audit.RAW))
        self.assertEqual((s['live_released'],s['measured_steps'],s['matched_contacts']),(4,632,1264))
        self.assertFalse(s['qualification'] or s['new_cuts'] or s['authority'])
        for k,v in [('contacts',315),('max_node_mm',.0005),('max_slip_error_mm',.001)]:
            bad = deepcopy(rows)
            bad[audit.SLOTS[0]]['replay']['verification'][k] = v
            with self.assertRaisesRegex(ValueError,'preload history'):
                audit.summarize(bad)
