"""Recheck the full-width diagnostic in isolation from actuator code and large image data."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_reacquire_width as width
from phase4_reacquire_width import ROOT,HOME,SLOTS,read,sha,AUDIT,decisions,summarize

BASE = HOME/width.ID
PIN = 'dd8486e3b7b216c98f0422ebd6800a2a27ac2f64e72f0166feba61ce336cac46'


class WidthTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(BASE/'start.json')
        cls.rows = read(BASE/'scores.json')
        cls.summary = read(BASE/'summary.json')
        cls.images = read(AUDIT/'scores.json')

    def test_frozen_diagnostic(self):
        self.assertEqual(sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.cfg['audit'],sha(AUDIT/'summary.json'))
        self.assertEqual(self.cfg['optical'],sha(AUDIT/'lock.json'))
        for f,h in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        data = json.dumps({n:r['observation'] for n,r in self.rows.items()},allow_nan=False,indent=2)+'\n'
        self.assertEqual(read(BASE/'lock.json'),dict(start=sha(BASE/'start.json'),
            predictions=sha256(data.encode()).hexdigest()))
        self.assertEqual(self.summary,dict(summarize(self.rows,self.cfg),lock=sha(BASE/'lock.json'),
                         scores=sha(BASE/'scores.json')))
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])

    def test_image_identity_loaded_spans_and_veto(self):
        for n,r in self.rows.items():
            record = self.images[n]
            self.assertEqual(r['observation']['ids'],record['observation']['paired'])
            self.assertEqual(r['local'],record['observation']['observed'][0]['normal'])
            for t,y in zip(('483','484'),r['reference'],strict=True):
                spans = record['spans'][t]
                self.assertEqual(y['full_mm'],spans['full']['mm'])
                self.assertEqual(y['normal'],all(x['action']=='in_band' for x in spans.values()))
        for k,s in self.summary['methods'].items():
            self.assertEqual(s['correct']+s['abstain']+s['wrong'],4)
            if k in width.SOURCES:
                self.assertEqual((s['correct'],s['false_quiet'],s['unsafe_with_local']),(3,1,1))
            else:
                self.assertEqual((s['abstain'],s['with_local']),(4,0))

    def test_same_reference_repeated_images_and_missing_sides(self):
        raw = self.rows[SLOTS[0]]['observation']
        ids,channels = raw['ids'],raw['channels']
        with self.assertRaises(ValueError):
            decisions(ids[:-2]+ids[-4:-2],channels,self.cfg)
        with self.assertRaises(ValueError):
            decisions(ids,channels,dict(self.cfg,limits=[-.04,.02]))
        for k in width.SOURCES:
            z = deepcopy(channels)
            z[-1][k]['sides'][1] = None
            with self.assertRaises(ValueError):
                decisions(ids,z,self.cfg)
            z[-1][k]['mm'] = None
            self.assertEqual(decisions(ids,z,self.cfg)['votes'][k],'unresolved')
        altered = deepcopy(self.rows)
        altered[SLOTS[0]]['observation']['forecast']['authority'] = True
        with self.assertRaises(ValueError):
            summarize(altered,self.cfg)


if __name__=='__main__':
    unittest.main()
