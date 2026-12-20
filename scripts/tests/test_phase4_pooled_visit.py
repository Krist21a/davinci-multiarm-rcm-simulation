"""Recompute the visit-specific report and reject changes to camera and support history."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_pooled_visit_audit as visits
import phase4_fourth_return_transfer as transfer
import phase4_fourth_aperture_check as aperture
from phase4_fourth_return_transfer import run,HOME,ROOT,read,sha,POST,PARK

PIN = 'fca31091e8b8d99632b9ff371e8347b9743bc92c9c1ece31ca3aea5b0431313d'


class VisitTests(unittest.TestCase):
    def test_intervening_review_changes_the_correct_pose_reference(self):
        one,two = [dict(cam_t=[0.,0.,q]) for q in (1.,1.+1.e-15)]
        def pair(start,end,stamp):
            return dict(accepted=True,stamp=stamp,returned=end,work={'tick':28},
                        guards=[dict(actual=start),dict(actual=end)],sensor=4,render_targets={'wide':5})
        d = dict(third=pair(None,one,20.),fourth=pair(one,two,31.),station_audit=two,
                 before_fourth=one,third_park=dict(stamp=31.),second_park=dict(steps=353,stamp=20.),
                 cycles={'2':dict(work={'tick':28})})
        visits.visits(d)
        for k,v in [('station_audit',one),('before_fourth',two),('third_park',dict(stamp=32.))]:
            with self.assertRaises(ValueError):
                visits.visits(dict(d,**{k:v}))
        with self.assertRaises(ValueError):
            visits.visits(dict(d,fourth=dict(d['fourth'],sensor=3)))

    def test_exact_archived_pairing_and_independent_material_verification(self):
        folder = HOME/run.ID
        path = folder/'dual'
        self.assertEqual(sha(path/'summary.json'),PIN)
        r = read(path/'summary.json')
        self.assertEqual(r['optical'],visits.OPTICAL)
        self.assertEqual(r['recovery_pin'],visits.PHYSICAL_SCORE)
        self.assertEqual(r['recovery_pin'],sha(folder/'recovery/summary.json'))
        self.assertEqual(sha(folder/'lock.json'),transfer.RAW)
        self.assertEqual(read(folder/'recovery/summary.json')['physical'],transfer.RAW)
        for k in ('dual','recovery'):
            report = read(folder/k/'summary.json')
            self.assertEqual(report['lock'],sha(folder/k/'lock.json'))
            self.assertEqual(report['scores'],sha(folder/k/'scores.json'))
        for key,h in r['visit_audit'].items():
            self.assertEqual(sha(ROOT/key),h)
        rows = read(path/'scores.json')
        calculated = visits.summarize(rows)
        self.assertEqual(dict(calculated,lock=r['lock'],scores=r['scores'],recovery_pin=r['recovery_pin']),r)
        self.assertTrue(r['return_progress'])
        self.assertEqual((r['steps'],r['return_steps'],r['return_images']),(2153,2121,222))
        self.assertEqual((r['return_verified'],r['return_errors'],r['return_retained']),(2,0,2))
        self.assertEqual((r['fourth'],r['verified'],r['off_axis'],r['return_within_200_ms']),(0,0,0,0))
        self.assertEqual([x['steps'] for x in rows.values()],[464,483,603,603])
        for change in ('time','image','material','agreement','prefix'):
            bad = deepcopy(rows)
            row = bad['probe_2_0']
            q = row['pooled'][PARK]
            if change=='time':
                q['tick'] -= 1
            elif change=='image':
                q['images'] = row['pooled'][POST]['images']
            elif change=='material':
                q['loaded_normal'] = False
            elif change=='agreement':
                q['stationary'] = False
            else:
                row['prefix']['pooled']['flags']['shadow'] = False
            with self.assertRaises(ValueError):
                visits.summarize(bad)

    def test_joint_refusal_with_local_depth_but_no_visible_aperture(self):
        p = HOME/transfer.ID
        s = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'0730730ff208f40b96d5e0850772ccb70a486091b4932a82ce4df23562a79e78')
        self.assertEqual(s['dual'],PIN)
        self.assertEqual(s['scores'],sha(p/'scores.json'))
        self.assertEqual(s['lock'],sha(p/'lock.json'))
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        for path,h in read(p/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/path),h)
        rows = read(p/'scores.json')
        self.assertEqual(dict(transfer.summarize(rows),dual=PIN,scores=s['scores'],lock=s['lock']),s)
        self.assertEqual((s['reached'],s['distinct_pairs'],s['states'],s['positive']),(2,2,1,0))
        for r in list(rows.values())[2:]:
            self.assertTrue(r['local']['accepted'])
            self.assertTrue(all(t['accepted'] for t in r['checks'].values()))
            self.assertEqual(r['visible'],[0,4,4,0])
            self.assertFalse(r['wide']['bank']['available'] or r['wide']['accepted'] or r['accepted'])
            self.assertTrue(all(q['action']=='in_band' for q in r['actual'].values()))
        rows['probe_3_0']['accepted'] = True
        with self.assertRaises(ValueError):
            transfer.summarize(rows)

    def test_metal_cannot_supply_a_readable_slit(self):
        rows = {g+'/'+n:{k:{b:dict(masked=7,nearest_mm=[0.]*7,readable=0) for b in ('near','middle')}
                for k in (PARK,aperture.NEXT)} for g in aperture.GROUPS for n in aperture.SLOTS
                if g!=run.ID or n in aperture.SLOTS[2:]}
        self.assertEqual(aperture.summarize(rows)[PARK]['masked'],84)
        next(iter(rows.values()))[PARK]['near']['readable'] = 1
        with self.assertRaises(ValueError):
            aperture.summarize(rows)
