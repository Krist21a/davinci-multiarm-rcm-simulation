"""The fitted WORK reader may change a depth only. Historical stops remain unconsumed."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_span_sequence as replay
from phase4_span_sequence import observer,read,sha


class SpanSequence(unittest.TestCase):
    def setUp(self):
        rays = np.zeros((2,6,3))
        rays[0,:,0] = -.052
        rays[1,:,0] = .052
        rays[:,:,1] = np.linspace(-.04,.04,6)
        rays[:,:,2] = 1.
        self.original = dict(observed=True,jaw='closed',borders=(rays*.13).tolist())
        self.fit = dict(quality=[dict(n=91,scatter_mm=.12,change_mm=.1) for _ in range(12)],
                        borders=(rays*.1301).tolist())
        self.control = dict(self.original,bound=True,digest='a'*64)
        self.packet = dict(ms=0.,late=False,result=dict(control=self.original,digest='a'*64,
                           bound=True,span=self.fit,estimate=None,quality=None))

    def test_replacement_is_ray_locked(self):
        original = deepcopy(self.control)
        result = observer.replace_borders(self.control,self.fit)
        self.assertEqual(original,self.control)
        self.assertEqual(result,dict(original,borders=self.fit['borders']))
        for updates in ({'bound':False},{'observed':False},{'digest':None},{'jaw':'open'},{'state':'far'}):
            with self.assertRaises(ValueError):
                observer.replace_borders(dict(original,**updates),self.fit)
        for bad in (None,dict(self.fit,quality=self.fit['quality'][1:]),
                    dict(self.fit,borders=self.fit['borders'][0])):
            with self.assertRaises(ValueError):
                observer.replace_borders(self.control,bad)
        for value in (np.nan,.000001):
            bad = deepcopy(self.fit)
            bad['borders'][1][4][0] += value
            with self.assertRaises(ValueError):
                observer.replace_borders(self.control,bad)
        for updates in ({'n':71},{'n':113},{'n':True},{'scatter_mm':1.5},{'change_mm':.2}):
            bad = deepcopy(self.fit)
            bad['quality'][11].update(updates)
            with self.assertRaises(ValueError):
                observer.replace_borders(self.control,bad)
        bad = deepcopy(self.fit)
        bad['borders'] = (np.asarray(original['borders'])*(.130351/.130)).tolist()
        for q in bad['quality']:
            q['change_mm'] = .351
        with self.assertRaises(ValueError):
            observer.replace_borders(self.control,bad)

    def test_bad_packet_stops_reader_until_reset(self):
        camera = Mock()
        reader = observer.Reader(camera)
        with self.assertRaises(ValueError):
            reader.read(None)
        row = self.packet['result']
        for bad in (dict(self.packet,ms=200.1),dict(self.packet,ms=None),
                    dict(self.packet,late=True),dict(self.packet,result=dict(row,span=None)),
                    dict(self.packet,result=dict(row,bound=False)),
                    dict(self.packet,result=dict(row,digest='short'))):
            camera.read.return_value = bad
            reader.reset()
            self.assertFalse(reader.read(None)['result']['bound'])
            count = camera.read.call_count
            with self.assertRaises(ValueError):
                reader.read(None)
            self.assertEqual(camera.read.call_count,count)
        camera.read.return_value = self.packet
        reader.reset()
        self.assertEqual(reader.read(None)['result'],dict(self.control,borders=self.fit['borders']))

    def test_only_drift_excluded(self):
        before = dict(goal_q=[1.,2.],drift={'worst_mm':.30},tip=[.1,.2,.3])
        after = dict(before,drift={'worst_mm':.25})
        self.assertTrue(replay.same_geometry(before,after))
        self.assertFalse(replay.same_geometry(before,dict(after,goal_q=[1.,2.0000001])))
        after.pop('drift')
        self.assertFalse(replay.same_geometry(before,after))

    def test_seven_archives_controls_and_unissued_observation(self):
        root = replay.HOME/replay.ID
        plan,lock,report,scores = (read(root/(k+'.json')) for k in ('start','lock','summary','scores'))
        self.assertEqual(sha(root/'summary.json'),
                         '9aec781f8170dbbf3c89a638a66d1c46531c584fb2420daef37d1c11571566d3')
        self.assertEqual(sha(root/'lock.json'),report['lock'])
        self.assertEqual(sha(root/'scores.json'),report['scores'])
        self.assertEqual(sha(root/'start.json'),lock['start'])
        self.assertEqual(plan['previous'],sha(replay.PRIOR/'summary.json'))
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        for k,v in replay.summary(scores).items():
            self.assertEqual(report[k],v,k)
        self.assertTrue(report['passed'])
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        self.assertEqual([report[k] for k in ('frames','same','commands','holds','aligned','unissued','negatives')],
                         [223,222,111,111,27,1,140])
        for name,group in scores.items():
            for slot,series in group.items():
                events = series['events']
                stopped = name==replay.live.ID and slot=='probe_0_0'
                self.assertEqual(list(events),replay.study.TAGS[:7 if stopped else 8])
                self.assertEqual(series['aligned'],not stopped)
                self.assertTrue(all(series['controls'].values()))
                for tag,e in events.items():
                    issue = not (stopped and tag=='adjusted')
                    self.assertTrue(e['matched'] and 0.<=e['ms']<=200.)
                    self.assertEqual(e['original'],issue)
                    self.assertEqual(e['consumed'],issue)
                    self.assertEqual(e['held'],not issue)
                    self.assertEqual(e['command'],issue and tag in replay.STAGE.stage.MOVES)
        first = scores[replay.live.ID]['probe_0_0']
        first['events']['adjusted']['held'] = False
        self.assertFalse(replay.summary(scores)['passed'])
        first['events']['adjusted']['held'] = True
        first['controls']['late'] = False
        self.assertFalse(replay.summary(scores)['passed'])
        scores.popitem()
        with self.assertRaises(ValueError):
            replay.summary(scores)


if __name__=='__main__':
    unittest.main()
