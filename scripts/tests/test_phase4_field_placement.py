"""A turned ECM must keep the original support and direction reference."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_placement_study as live
from phase4_field_placement_study import HOME,ROOT,source,study,read,sha,TAGS

PIN = '816a0488654f0187210a23966eb8b227e7e730ab2a5171116811184fc81d3b1b'
D = HOME/live.ID
P = HOME/source.ID


class RotatedPlacement(unittest.TestCase):
    def setUp(self):
        data = read(D/'scores.json')
        self.rows,self.reviews = data['rows'],data['reviews']
        self.prior = read(P/'scores.json')['rows']
        self.actual = read(P/'summary.json')['results']

    def test_immutable_predictions(self):
        self.assertEqual(sha(D/'summary.json'),PIN)
        start = read(D/'start.json')
        self.assertEqual(start['parent'],sha(P/'lock.json'))
        self.assertEqual(start['physical'],read(P/'start.json')['physical'])
        for path,pin in start['inputs'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        text = json.dumps(dict(rows=self.rows),indent=2,allow_nan=False)+'\n'
        self.assertEqual(read(D/'lock.json'),dict(start=sha(D/'start.json'),
                                                  predictions=sha256(text.encode()).hexdigest()))
        report = live.summarize(self.rows,self.reviews,self.prior,self.actual)
        self.assertEqual(read(D/'summary.json'),dict(report,parent=sha(P/'summary.json'),
            lock=sha(D/'lock.json'),scores=sha(D/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials']
                         or report['active_recovery'] or report['complete_cuts'])
        for k,mode in report['results'].items():
            self.assertEqual(mode['verified']+mode['false_plan'],mode['proposed'])
            for key in ('original_hold','same_pose_hold','delayed_hold'):
                self.assertLessEqual(mode[key],mode['verified'])
        for n,row in self.rows.items():
            if row is None:
                continue
            self.assertEqual(list(row['outcomes']),list(live.METHODS[1:]))
            for k in TAGS:
                frames = [v['frames'][k]['result'] for v in row['outcomes'].values()]
                self.assertEqual(len({x['digest'] for x in frames}),3)
                self.assertEqual(frames[-1]['digest'],self.prior[n]['close']['rows'][k]['digest'])
            for test in row['outcomes'].values():
                if test['plan'] is not None:
                    pose = test['plan']['candidates'][-1]
                    self.assertEqual(pose['sources'][0],self.prior[n]['remote']['choice']['selected']['reference'])
                    self.assertEqual(pose['sources'][1:],[v['digest'] for v in test['rows'].values()])
                    self.assertEqual(pose['fitted'],'direction')
                    self.assertLessEqual(pose['closed_mm'],.4)
                    self.assertGreaterEqual(pose['clearance_mm'],.4)

    def test_delayed_reading_keeps_vetoes(self):
        n = next(k for k,r in self.rows.items() if r and r['reverse'])
        for key in ('missing','primary','reverse'):
            bad = deepcopy(self.rows)
            target = bad[n]
            if key=='missing':
                target['missing'] = False
            elif key=='primary':
                target['primary']['measurement']['action'] = 'would_pull'
            else:
                target['reverse']['adjacent'].reverse()
            with self.assertRaises(ValueError):
                live.summarize(bad,self.reviews,self.prior,self.actual)
        close = self.prior[n]['close']['rows']
        pair = dict.fromkeys(TAGS)
        good = dict(timing=dict(functional=True))
        self.assertIsNone(study.reverse(close,good,None,pair,None,None))
        for key in ('q','steps','stamp','digest'):
            bad = deepcopy(close)
            bad[TAGS[-1]][key] = [1.]*6 if key=='q' else bad[TAGS[0]][key]
            with self.assertRaises(ValueError):
                study.reverse(bad,good,None,pair,None,None)

    def test_snapshot_requirements(self):
        n = next(k for k,r in self.rows.items() if r and r['outcomes']['native']['plan'])
        adverse = deepcopy(self.reviews)
        adverse[n]['paths']['native'][1]['room_mm'] = .30
        report = live.summarize(self.rows,adverse,self.prior,self.actual)
        self.assertNotIn('native',report['episodes'][n]['verified'])
        self.assertGreater(report['results']['native']['false_plan'],0)
        adverse[n]['paths']['native'].pop()
        with self.assertRaises(ValueError):
            live.summarize(self.rows,adverse,self.prior,self.actual)

    def test_only_measured_full_frame(self):
        raw = np.zeros(live.wall.window.FULL,dtype=np.uint8)
        with self.assertRaises(ValueError):
            live.native.native(raw)
        raw.flags.writeable = False
        self.assertIs(live.native.native(raw),raw)
        with self.assertRaises(ValueError):
            live.native.native(raw[:-1])
