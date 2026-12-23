"""Check the archived research receipts without raw images or motion."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_tooth_flow_audit as audit
from phase4_tooth_flow_audit import eye

PIN = 'fccb085ae9038bfedd03160a9a8557c26d124b21223c69ad060fa809c5cbab01'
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

    def test_pure_image_records(self):
        rows = self.data['records']
        plans = self.data['plans']
        stripped = [{k:v for k,v in r.items() if k not in ('wide','actual','state')} for r in rows]
        self.assertEqual(self.lock['predictions'],digest(dict(records=stripped,plans=plans)))
        s = audit.summarize(rows,plans)
        self.assertEqual(s,{k:self.summary[k] for k in s})
        self.assertEqual(s['proposals'],4)
        self.assertEqual(s['groups']['all']['states'],43)
        self.assertEqual(s['groups']['all']['methods']['both']['read'],250)
        self.assertLess(s['groups']['transfer']['methods']['both']['max_mm'],.01)
        self.assertGreater(s['groups']['transfer']['methods']['wide']['max_mm'],.05)
        for r in rows:
            pair = [v['mm'] for v in r['observation']['patches'].values()]
            self.assertEqual(r['observation']['mm'],sum(pair)/2.)
            self.assertFalse(r['observation']['authority'])

    def test_no_new_permission_on_failure(self):
        n = list(audit.SLOTS)[1]
        prior = deepcopy(self.data['plans'][n]['original'])
        clean = deepcopy(prior)
        pair = [r['observation'] for r in self.data['records'] if r['slot']==n and r['group']==audit.PARENT]
        p = eye.substitute(prior,pair)
        self.assertEqual(prior,clean)
        self.assertEqual(p['mm'][1],eye.forecast(prior)['mm'][1])
        self.assertFalse(p['authority'])
        for x in (None,np.nan,.12,1.25,1.52):
            self.assertIsNone(eye.substitute(prior,[pair[0],dict(pair[1],mm=x)]))
        self.assertIsNone(eye.substitute(dict(prior,stable=False),pair))
        self.assertIsNone(eye.substitute(None,pair))

    def test_peak_and_missing(self):
        self.assertIsNone(eye.peak(np.ones_like(eye.GRID)))
        self.assertIsNone(eye.peak(eye.GRID*.4))
        self.assertIsNone(eye.peak(np.cos(eye.GRID*10.)))
        self.assertAlmostEqual(eye.peak(1-(eye.GRID+.305)**2)['mm'],-.305)
        self.assertIsNone(eye.measure(None,None,[-1,0,0])['mm'])
        with self.assertRaises(ValueError):
            eye.measure(None,None,[np.nan,0,0])

    def test_rigid_projection_has_sign_and_scale(self):
        rng = np.random.default_rng(13)
        gray = rng.normal(size=(144,360))
        mask = np.ones_like(gray,dtype=bool)
        mask[[0,-1]] = False
        depth = np.full_like(gray,.13)
        shift = 21
        a = 310,mask,gray,depth
        b = 310+shift,mask,np.roll(gray,shift,axis=1),depth
        result = eye.measure(a,b,[-1.,0.,0.])
        self.assertAlmostEqual(result['mm'],shift*130./eye.F,delta=.01)
        self.assertIsNone(eye.measure(a,(b[0],~mask,b[2],depth),[-1.,0.,0.])['mm'])
