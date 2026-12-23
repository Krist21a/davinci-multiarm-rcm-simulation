"""Verify unmarked two-bite study receipts without a simulator or the raw frame archive."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_tooth_request_audit as audit
from phase4_tooth_request_audit import channel,reader,HOME,ROOT,SLOTS,read,sha

PIN = '053bbb01d96e810df6fdc71b0a289c19f8c048d6d9fded97cda593f159a68979'
BASE = HOME/audit.ID


def digest(obj):
    return sha256((json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()).hexdigest()


def events(sample):
    # Reconstruct the effective transverse fallback in the missing-HD test cases.
    out = []
    for row in sample['holds']:
        m = row['transverse']
        current = dict(facts=dict(pairs={'1-14':len(m['rows'])}),measurement=m,
                       transverse=dict(ids=row['images'],result=dict(guarded=m)))
        out.append(dict(ids=row['ids'],reply=dict(current=current)))
    return out


class ToothRequestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(BASE/'start.json')
        cls.data = read(BASE/'scores.json')
        cls.summary = read(BASE/'summary.json')

    def test_sources_and_scores(self):
        self.assertEqual(sha(BASE/'summary.json'),PIN)
        self.assertEqual(sha(reader.SPEC),reader.PIN)
        for f,h in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(read(BASE/'lock.json'),dict(start=sha(BASE/'start.json'),predictions=digest(self.data['rows'])))
        s = audit.summarize(self.data['rows'],self.data['physical'])
        self.assertEqual(self.summary,dict(s,scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')))
        self.assertFalse(self.cfg['authority'] or self.cfg['qualification'] or s['independent_trials'])

    def test_unchanged_measurements_and_masks(self):
        gains,radii = reader.calibration()
        for n,row in self.data['rows'].items():
            for k,d in row.items():
                obs = d['visual']
                self.assertEqual(obs['wide'],reader.direction.forecast(obs['samples'],gains))
                self.assertEqual(obs['estimate'],reader.native.substitute(obs['wide'],obs['patches']))
                self.assertEqual(obs['intervals'],[reader.bounds.screen(reader.direction.measure(x['channels']),radii)
                                                   for x in obs['samples']])
                self.assertFalse(d['decision']['authority'])
                if k=='initial':
                    self.assertTrue(all(h['mode']=='transverse' for h in d['holds']))
                    e = events(d)
                    self.assertEqual(channel.first_request(obs,e,e[0]['ids'][0]),d['decision'])
                    self.assertTrue(all(0.<x<=.6 for x in d['decision']['first_mm']))
                    for field,index in (('left_hd',5),('right_wide',6)):
                        masked = d['masks'][field]
                        self.assertIsNone(masked['estimate'])
                        self.assertEqual([i for i,(a,b) in enumerate(zip(obs['images'],masked['images'],strict=True))
                                          if a!=b],[index])
                else:
                    self.assertIsNone(d['decision']['first_mm'])

    def test_missing_support_repeated_or_unpaired_exposure(self):
        sample = self.data['rows']['probe_0_0']['initial']
        visual,e = sample['visual'],deepcopy(events(sample))
        anchor = e[0]['ids'][0]
        with self.assertRaises(ValueError):
            channel.first_request(visual,[e[0]]*2,anchor)
        with self.assertRaises(ValueError):
            channel.first_request(visual,e[::-1],anchor)
        with self.assertRaises(ValueError):
            channel.first_request(dict(visual,estimate=None),e,anchor)
        e[-1]['reply']['current']['measurement']['usable'] = False
        try:
            self.assertIsNone(channel.first_request(visual,e,anchor)['first_mm'])
        finally:
            e[-1]['reply']['current']['measurement']['usable'] = True

    def test_reader_rejects_unexpected_arrays(self):
        class Payload:
            files = [*reader.KEYS,'position']
        with self.assertRaises(ValueError):
            reader.evaluate(Payload())
