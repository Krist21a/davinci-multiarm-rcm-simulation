"""The new WORK fit does not replace the primary reader or change any review gate."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_span_live as live
from run_phase4_span_live import observer,grade,read,sha


class FittedLive(unittest.TestCase):
    def test_same_reader_for_live_and_blind_replay_no_leak(self):
        original = live.entry.wall.channel
        prior_out = live.prior.OUT
        def check(*args):
            self.assertIs(live.entry.wall.channel,observer.channel)
            self.assertIs(live.entry.wall,live.observer.wall)
            self.assertIs(live.gate,live.prior.gate)
            self.assertIs(live.sensor,live.prior.sensor)
            raise RuntimeError('injected')
        with patch.object(live.prior,'worker',check),patch.object(grade,'predict',check):
            for action in (live.worker,live.predict):
                with self.assertRaisesRegex(RuntimeError,'injected'):
                    action(None,None)
                self.assertIs(live.entry.wall.channel,original)
                self.assertEqual(live.prior.OUT,prior_out)

    def test_render_times_not_subtracted(self):
        segments = dict(main_ms=dict(outbound=35.,returning=34.,expose=115.),wall=330.)
        def frame(render):
            return dict(shutter=dict(seconds=dict(prepare=.003,render=render,read=.004,
                                                  transfer=.002,finish=.001)))
        record = dict(frames=dict(wide=frame(.04),narrow=frame(.05)))
        with patch.object(live,'TIMING',return_value=segments):
            stats = live.timing(record,'pair')
            self.assertEqual(stats['wall'],330.)
            self.assertEqual(stats['render_ms'],90.)
            self.assertEqual(stats['render_and_motion_ms'],159.)
            for bad in (-.01,True,float('inf'),float('nan')):
                copy = deepcopy(record)
                copy['frames']['wide'] = frame(bad)
                with self.assertRaises(ValueError):
                    live.timing(copy,'pair')
            del record['frames']['narrow']['shutter']['seconds']['read']
            with self.assertRaises(ValueError):
                live.timing(record,'pair')

    def test_frozen_suite(self):
        path = live.HOME/live.ID
        batch = read(path/'registration.json')
        raw = read(path/'lock.json')
        report = path/'audit'
        plan = read(report/'start.json')
        scores = read(report/'scores.json')
        stats = read(report/'summary.json')
        cfg = read(live.SPEC)
        self.assertEqual(live.PIN,sha(live.SPEC))
        self.assertEqual(batch['binding'],cfg)
        self.assertEqual(plan['protocol'],cfg)
        self.assertEqual(cfg['source_protocol'],sha(live.prior.SPEC))
        self.assertEqual(cfg['original_observer'],sha(live.BASE/'audit/summary.json'))
        self.assertEqual(cfg['fitted_sequence'],sha(live.FIT/'summary.json'))
        for k,v in read(live.prior.SPEC).items():
            if k not in ('id','seed_base'):
                self.assertEqual(cfg[k],v,k)
        self.assertEqual(plan['sources'],batch['acquisition_sources'])
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        self.assertEqual(list(scores),live.SLOTS)
        self.assertEqual(raw['registration.json'],sha(path/'registration.json'))
        self.assertEqual(raw['outcomes.json'],sha(path/'outcomes.json'))
        self.assertEqual(sha(path/'lock.json'),plan['lock'])
        self.assertEqual(sha(path/'lock.json'),stats['physical'])
        self.assertEqual(sha(report/'lock.json'),stats['lock'])
        self.assertEqual(sha(report/'start.json'),read(report/'lock.json')['start'])
        self.assertEqual(sha(report/'scores.json'),stats['scores'])
        for k,v in grade.surface.summarize(scores).items():
            self.assertEqual(stats[k],v,k)
        self.assertEqual(grade.statistics(scores,read(live.CLOCKS/'summary.json')),stats['pipeline'])
        self.assertFalse(stats['qualification'] or stats['new_families'] or stats['advance_authority']
                         or stats['cut_authority'])
        for trial in scores.values():
            for _,key in grade.ROLES:
                if trial[key]:
                    t = trial[key]['timing']
                    main = t['main_ms']
                    self.assertAlmostEqual(sum(main.values()),t['wall'])
                    self.assertAlmostEqual(t['render_ms'],sum(s['render'] for s in t['shutter_ms'].values()))
                    self.assertAlmostEqual(t['render_and_motion_ms'],
                                           t['render_ms']+main['outbound']+main['returning'])
        self.assertEqual(sha(report/'summary.json'),
                         '4c31ae6a8d5cc768d380f0373a3acc94e7b5857bca49df2d810a74f306c786fc')
        self.assertEqual(stats['closed_prefix']['support_steps'],996)
        for k in ('shots','timely','accurate','replayed'):
            self.assertEqual(stats['closed_prefix'][k],32)
        self.assertEqual(stats['verified_bites'],4)
        self.assertTrue(stats['bite_passed'])
        self.assertEqual(stats['parked_verified'],8)
        self.assertEqual(stats['retraced'],12)
        self.assertEqual(stats['second_matched'],4)
        self.assertEqual(stats['second_accepted'],0)
        self.assertEqual(stats['pipeline']['timely'],0)
        self.assertFalse(stats['passed'] or stats['review_passed'])
        for trial in scores.values():
            self.assertEqual(trial['closures'],1)
            self.assertTrue(trial['bite']['exact_three'])
            self.assertEqual(trial['bite']['edges']['newly_dead_edges'],6)
            self.assertEqual(trial['second']['wide'],'UNKNOWN')
            self.assertEqual(trial['second']['narrow'],'BELOW')
            self.assertFalse(trial['second']['accepted'])
            self.assertEqual(trial['support']['steps'],249)
            for arm in ('psm1','psm3'):
                grip = trial['support'][arm]
                self.assertGreaterEqual(grip['retained'],3)
                self.assertGreaterEqual(grip['min_deep_nodes'],2)
                self.assertGreaterEqual(grip['deepest_mm'],2.5)
            for event in trial['observations'].values():
                self.assertLessEqual(event['drift']['worst_mm'],.40)


if __name__=='__main__':
    unittest.main()
