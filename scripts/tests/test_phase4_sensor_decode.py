"""Depth boundary, orientation and mapping ownership for the faster camera decoder."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import phase4_sensor_decode_replay as bench
from phase4_sensor_decode_replay import packet,direct,read,sha


class Decoding(unittest.TestCase):
    def test_ownership_duplicate_and_modified_header(self):
        for fault in ('normal','response','swap','changed'):
            with patch.object(direct.local,'SIZES',((8,7),)):
                page = direct.Borrowed(8,7)
            try:
                with self.assertRaises(ValueError):
                    page.receive()
                key,nonce = page.request()
                if fault=='response':
                    with self.assertRaises(ValueError):
                        page.receive()
                    with self.assertRaises(ValueError):
                        page.request()
                    continue
                page.mapping.buf[:64] = (nonce+key).encode()
                raw = page.receive()
                self.assertTrue(all(p.readonly for p in raw))
                with self.assertRaises(ValueError):
                    page.request()
                with self.assertRaises(ValueError):
                    page.receive()
                if fault=='normal':
                    page.release(raw)
                    with self.assertRaises(ValueError):
                        len(raw[0])
                    page.request()
                else:
                    if fault=='changed':
                        page.mapping.buf[0] ^= 1
                    with self.assertRaises(ValueError):
                        page.release(raw[::-1] if fault=='swap' else raw)
                    with self.assertRaises(ValueError):
                        page.request()
            finally:
                page.close()

    def test_original_depth_semantics_for_all_channels(self):
        h,w = 19,31
        rng = np.random.default_rng(395)
        colors = rng.integers(0,256,(h,w,3),dtype=np.uint8)
        z = rng.uniform(.05,.25,(h,w)).astype(np.float32)
        z[0,:10] = [0.,-0.,-1.,np.nan,np.inf,-np.inf,.30,.30-1.e-6,
                    np.nextafter(np.float32(.30-1.e-6),np.float32(0.)),.0001]
        noise = rng.standard_normal(z.shape,dtype=np.float32)
        noise[0] = -1000.
        noise[-1] = 0.
        noise[-1,9] = -1.
        for role in bench.VIEWS:
            conf = {role:(w,h,70)}
            with (patch.dict(bench.VIEWS,conf),patch.dict(packet.VIEWS,conf),
                  patch.dict(bench.camera.VIEWS,conf),bench.ThreadPoolExecutor(1) as pool):
                for order in (bench.MODES,bench.MODES[::-1]):
                    row = bench.matched(pool,role,(colors,z),noise,order)
                    self.assertEqual(list(row['results']),list(order))
                    self.assertTrue(all(m['same'] for m in row['results'].values()))

    def test_reject_writable_truncated_and_empty(self):
        h,w = 4,6
        rgb = memoryview(bytes(3*h*w))
        depth = memoryview(bytes(4*h*w))
        with patch.dict(packet.VIEWS,wide=(w,h,70)),bench.ThreadPoolExecutor(1) as pool:
            for raw in ((rgb[1:],depth),(rgb,depth[1:]),(memoryview(bytearray(rgb)),depth)):
                with self.assertRaises(ValueError):
                    direct.convert(pool,'wide',raw,bench.Draw(np.ones((h,w),np.float32)))
            draw = bench.Draw(np.ones((h,w),np.float32))
            parts = direct.convert(pool,'wide',(rgb,depth),draw)
            with self.assertRaises(ValueError):
                direct.finish('wide',parts)
            with self.assertRaises(ValueError):
                direct.convert(pool,'wide',(rgb,depth),draw)


class ArchivedDecoding(unittest.TestCase):
    def test_every_original_input_once_and_times_recomputed(self):
        p = bench.HOME/bench.ID
        start,lock,scores,report = [read(p/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(start['prior'],sha(bench.PRIOR/'observer/summary.json'))
        self.assertEqual(start['lock'],sha(bench.PRIOR/'lock.json'))
        self.assertEqual(start['items'],[list(q) for q in bench.schedule()])
        self.assertEqual(sha(p/'start.json'),lock['start'])
        self.assertEqual(list(lock['files']),[n+'.json' for n in bench.SLOTS])
        self.assertEqual(sha(p/'lock.json'),report['lock'])
        self.assertEqual(sha(p/'scores.json'),report['scores'])
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        result = bench.summarize(scores)
        for k,v in result.items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(len(scores),68)
        self.assertFalse(report['online'] or report['authority'] or report['qualification'] or report['new_families'])
        bad = deepcopy(scores)
        first = next(iter(bad.values()))
        first['results']['borrowed']['token'] = '0'*64
        self.assertFalse(bench.summarize(bad)['passed'])
        first['results']['ordinary']['ns'][2] = -1
        with self.assertRaises(ValueError):
            bench.summarize(bad)
        with self.assertRaises(ValueError):
            bench.summarize(dict(reversed(scores.items())))


if __name__=='__main__':
    unittest.main()
