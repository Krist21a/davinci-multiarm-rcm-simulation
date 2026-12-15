"""No new live simulator or qualification data required."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis')]
import run_phase4_noise_work as live
from run_phase4_noise_work import camera,storage,read,sha,SLOTS,KEYS,COUNT


class NoiseArchive(unittest.TestCase):
    def test_new_seeds_and_unchanged_mechanics(self):
        cfg = read(live.SPEC)
        self.assertEqual(live.PIN,sha(live.SPEC))
        self.assertEqual(cfg['draws'],16)
        self.assertEqual(sorted(i for s in SLOTS for i in live.seeds(s)),list(range(4149600,4149632)))
        self.assertEqual(cfg['trend_plan'],sha(live.trend.SPEC))
        self.assertEqual(cfg['previous'],sha(live.CONTROL/'summary.json'))
        parent = read(live.mapped.SPEC)
        for k in ('slots','levels_um','hold_ticks','follow_ticks','mechanics','resources','limit_mm',
                  'dt_s','large_mm','approach_ticks','latency_ticks','source_proof','qualification_plan'):
            self.assertEqual(cfg[k],parent[k],k)

    def test_recover_every_bit_including_noise_dependent_visibility(self):
        shape = (30,40)
        packet = camera.packet
        digest = camera.entry.pixel_digest
        rng = np.random.default_rng(512)
        seeds = list(range(300,300+COUNT))
        expected = [np.random.default_rng(seed) for seed in seeds]
        encoder,decoder = [storage.Plan(seeds,KEYS) for _ in range(2)]
        masks = set()
        with TemporaryDirectory() as folder, patch.dict(packet.VIEWS,work=(40,30,36)):
            for key in KEYS:
                distance = rng.choice([0.,.0002,.07,.2998,.30],size=shape).astype('<f4')
                data = rng.bytes(30*40*3),distance.tobytes()
                truths = [packet.sensor_arrays('work',*data,gen) for gen in expected]
                path = Path(folder)/key
                rows = encoder.save(path,key,truths[0],data,packet.sensor_arrays,digest)
                outputs = decoder.read(path,key,truths[0],rows,digest)
                for x,y in zip(outputs,truths,strict=True):
                    masks.add(x[2].tobytes())
                    for one,two in zip(x,y,strict=True):
                        self.assertEqual(one.dtype,two.dtype)
                        self.assertEqual(one.tobytes(),two.tobytes())
            self.assertEqual(len(masks),COUNT*len(KEYS))
            with self.assertRaises(ValueError):
                decoder.begin(KEYS[0])

    def test_reject_mutation_wrong_key_and_trailing_payload(self):
        a = np.zeros((8,8),np.float32)
        rgb = np.ones((8,8,3),np.uint8)
        anchor = rgb,a,a>0
        other = rgb,a+.112,np.ones_like(a,bool)
        data = storage.encode(anchor,other,a,a)
        for body,h in ((data,'f'*64),(data+b'x',sha256(data+b'x').hexdigest()),
                       (data[:-1],sha256(data[:-1]).hexdigest())):
            with self.assertRaises(ValueError):
                storage.decode(anchor,body,h,a,a)
        with self.assertRaises(ValueError):
            storage.Plan([1,2],KEYS).begin(KEYS[1])
        with self.assertRaises(ValueError):
            storage.Plan([1,1],KEYS)
        with self.assertRaises(ValueError):
            storage.encode(anchor,(rgb+1,*other[1:]),a,a)


if __name__ == '__main__':
    unittest.main()
