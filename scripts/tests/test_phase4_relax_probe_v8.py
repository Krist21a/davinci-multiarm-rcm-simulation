"""Passive ramp imaging preserves protected motion, shutter order and historical V7 evidence."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v8 as exp

observe,review = exp.passive,exp.waypoints


def measurement(rows,delta):
    return dict(action='would_pull' if delta>.12 else 'in_band',usable=True,pair=[1,14],
                rows=rows,ref_mm=[11.]*len(rows),cur_mm=[11.-delta]*len(rows))


class WaypointStudy(unittest.TestCase):
    def test_same_baseline_distinct_noise(self):
        prior = exp.previous.inputs()
        batch = exp.inputs()
        self.assertEqual(batch['closed_stage']['seed_base'],4241204)
        for k in ('station','probes','joint','controllers','cases','shutter','explicit_ranges'):
            self.assertEqual(prior[k],batch[k])
        self.assertIs(exp.Trial.load,exp.previous.Trial.load)
        self.assertIs(exp.Trial.close_once,exp.previous.Trial.close_once)
        self.assertIs(exp.optics,exp.previous.optics)
        self.assertEqual([v.scenario for v in exp.live.conditions(batch).values()],['nominal','relax_large']*2)

    def test_passive_only_on_proven_relaxation(self):
        end = SimpleNamespace(tick=365)
        obj = object.__new__(observe.Ramp)
        obj.trial = object()
        obj.events = [dict(accepted=True,readback=True,end=365) for _ in range(2)]
        with patch.object(exp.live.Ramp,'_pair',return_value=end),patch.object(observe,'waypoint') as capture:
            self.assertIs(obj._pair(.0001,None),end)
            capture.assert_not_called()
            self.assertIs(obj._pair(-.0003,None),end)
            capture.assert_called_once_with(obj.trial,end)
            obj.events[1]['readback'] = False
            with self.assertRaisesRegex(ValueError,'readback'):
                obj._pair(-.0003,None)
            self.assertEqual(capture.call_count,1)

    def test_camera_budget_and_order(self):
        tags = ['waypoint_'+str(i+1) for i in range(5)]
        keys = ['recovery_'+str(i+5) for i in range(3)]
        d = dict(waypoints=tags,recovery=dict(observed=keys),**{k:{} for k in tags+keys})
        self.assertEqual(review.sequence(d),(tags,keys))
        for corrupt in (dict(d,waypoints=tags[:-1]),dict(d,recovery=dict(observed=keys[::-1])),
                        dict(d,recovery_8={}),dict(d,recovery=dict(observed=['recovery_0']))):
            with self.assertRaisesRegex(ValueError,'camera sequence'):
                review.sequence(corrupt)
        obj = object.__new__(observe.Trial)
        obj.data = d
        with patch.object(exp.previous.Trial,'measure_recovery',return_value=dict(transition='COMPLETE')) as read:
            obj.measure_recovery(0,None)
            read.assert_called_once_with(5,None)
            with self.assertRaisesRegex(ValueError,'budget'):
                obj.measure_recovery(3,None)
            read.return_value = dict(transition='RECOVER_TENSION')
            with self.assertRaisesRegex(ValueError,'no view'):
                obj.measure_recovery(2,None)

    def test_identical_rows_and_lost_link(self):
        first = measurement([4,5,6,7],.01)
        step = measurement([4,5,7],.25)
        result = review.cumulative([first,step,step])
        self.assertEqual((result['action'],result['rows']),('would_pull',[4,5,7]))
        self.assertAlmostEqual(result['e_out_mm'],.51)
        for broken in (measurement([5,6,7],.25),dict(action='missing'),dict(action='dispersion'),
                       measurement([4,5,6,7],4.)):
            bad = review.cumulative([first,step,broken,step])
            self.assertEqual((bad['action'],bad['rows'],bad['usable']),('missing',[],False))

    def test_sealed_rehearsal_and_failed_tracking(self):
        p = exp.HOME/exp.ID
        q = p/'recovery'
        self.assertEqual(exp.sha(q/'summary.json'),'5e7f1b82533bd6b6ccd0723f3c844e004974d3e2cccee3a0d550eb8cec50788b')
        self.assertEqual(exp.sha(p/'lock.json'),'0ca19c77e76340e097636f0ea234a11ab5a3a91a2023a49ec5eba18565ef5c86')
        self.assertEqual(exp.sha(q/'lock.json'),'b64b60fe16043078524530945d4c5c8962ac44a0c05653b8672b74de11c35085')
        batch = exp.read(p/'registration.json')
        self.assertEqual(exp.inputs(),batch)
        for k in ('audit','continuation','chain','recovery'):
            self.assertEqual(exp.read(p/k/'lock.json')['start'],exp.sha(p/k/'start.json'))
        rows = exp.read(q/'scores.json')
        s = exp.read(q/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows,batch),physical=exp.sha(p/'lock.json'),
            lock=exp.sha(q/'lock.json'),scores=exp.sha(q/'scores.json'),
            scorer=exp.sha(Path(exp.audit.__file__)),parent=exp.sha(Path(exp.audit.chain.__file__))))
        self.assertEqual([r['closures'] for r in rows.values()],[1,0,2,2])
        self.assertEqual(sum(v['support']['steps'] for v in rows.values()),1245)
        self.assertEqual((s['safe'],s['exact_five'],s['off_axis'],s['injected'],s['active_requests']),(4,2,0,1,0))
        self.assertEqual((s['confirmed_controls'],s['confirmed_active'],s['waypoint_count']),(1,0,5))
        self.assertFalse(s['passed'] or s['qualification'])
        self.assertTrue(all(v['matched']==0 for v in s['waypoint_results'].values()))
        r = rows['probe_3_0']['recovery']
        self.assertEqual(r['movement']['physical_pairs'],30)
        w = list(r['ramp_views'].values())
        self.assertEqual([v['tick'] for v in w],[365,377,389,401,413,414])
        self.assertEqual(w[0]['direct']['action'],'in_band')
        self.assertTrue(all(v['actual_action']=='would_pull' for v in w))
        self.assertTrue(all(v['integrated']['action']=='missing' for v in w[1:]))
