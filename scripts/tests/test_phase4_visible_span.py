"""Check the archived research receipts without raw images or motion."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_visible_span as audit

PIN = 'f08ec9d78120a6dd8b20a3095bb6fb80d366d8143d1d444092c3d4565e5c6294'
BASE = audit.HOME/audit.ID


def digest(obj):
    return sha256((json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()).hexdigest()


class ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = audit.read(BASE/'start.json')
        cls.data = audit.read(BASE/'scores.json')
        cls.summary = audit.read(BASE/'summary.json')
        cls.lock = audit.read(BASE/'lock.json')

    def test_chain(self):
        self.assertEqual(audit.sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.summary['scores'],audit.sha(BASE/'scores.json'))
        self.assertEqual(self.summary['lock'],audit.sha(BASE/'lock.json'))
        self.assertEqual(self.lock['start'],audit.sha(BASE/'start.json'))
        for f,s in self.cfg['inputs'].items():
            self.assertEqual(audit.sha(audit.ROOT/f),s,f)
        for obj in (self.cfg,self.summary):
            self.assertFalse(obj['authority'] or obj['qualification'] or obj['independent_trials'])

    def test_original_decisions_are_reproduced(self):
        schedule = audit.evidence()
        self.assertEqual(self.lock['predictions'],digest(dict(records=schedule)))
        rows = self.data['records']
        self.assertEqual(schedule,[{k:r[k] for k in schedule[0]} for r in rows])
        expected = audit.summarize(rows)
        self.assertEqual(expected,{k:self.summary[k] for k in expected})
        self.assertEqual([expected[k]['last']['None'] for k in ('history','recovered')],[218,24])
        self.assertEqual(expected['history']['methods']['ideal_18']['false_normal'],13)
        self.assertEqual(expected['recovered']['methods']['ideal_19']['false_normal'],6)
        self.assertEqual(expected['recovered']['methods']['local']['unknown'],10)

    def test_common_rows_and_missing_data(self):
        delta = np.tile(.01*np.arange(13,22),(4,1))
        last,values = audit.interpret(delta,[7,7,7,7,7,7,11,0,0,0])
        self.assertEqual(last,18)
        for k in ('linear','uniform'):
            self.assertAlmostEqual(values[k]['mm'],.21)
        last,values = audit.interpret(delta,[3]+[15]*9)
        self.assertIsNone(last)
        self.assertEqual(values['agreement']['label'],'unknown')
        delta[1,2] = np.nan
        with self.assertRaises(ValueError):
            audit.interpret(delta,[15]*10)

    def test_projection_requires_face_and_depth_on_same_pixels(self):
        z = np.full(audit.lens.SHAPE,.13,np.float32)
        rgb = np.zeros((*z.shape,3),np.uint8)
        points = np.zeros((4,10,3))
        points[:,:,2] = .13
        x,y = np.rint(audit.lens.C).astype(int)
        rgb[y-1:y+2,x-1:x+2] = [220,105,123]
        self.assertEqual(audit.visible((rgb,z),points),[15]*10)
        z[y-1:y+1,x-1:x+2] = .09
        self.assertEqual(audit.visible((rgb,z),points),[0]*10)
        points[:,:,0] = -1.
        self.assertEqual(audit.visible((rgb,z),points),[0]*10)
