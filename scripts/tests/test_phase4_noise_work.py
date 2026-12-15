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


class NoiseWindows(unittest.TestCase):
    @staticmethod
    def example():
        images = ['image'+str(i) for i in range(3)]
        stamps = [1.9,7.2,8.]
        stage = dict(ok=True,error_mm=.01)
        records = [dict(compatible=True,ok=True,stamp=t,pixels=p,stage=stage)
                   for p,t in zip(images,stamps,strict=True)]
        forecast = dict(images=images,stamps=stamps,elapsed_ns=1,compatible=True,
                        offset_mm=[0.,0.,.01],jump_mm=.02)
        return dict(observations=records,proposal=forecast,stage=stage,jump_mm=.02,
                    drift_mm=[0.]+[.04]*31,fixed_mm=[.01]+[.03]*31,trend_mm=[.01]+[.04]*31)

    def test_prefix_threshold_recovery_and_overrun(self):
        import phase4_noise_score as score
        x = self.example()
        x['fixed_mm'][16] = .05
        active = score.eligibility(x)
        self.assertEqual(active,(True,True))
        self.assertTrue(score.window(x,active,15)['fixed'])
        for end in (16,21,31):
            row = score.window(x,active,end)
            self.assertFalse(row['fixed'])
            self.assertTrue(row['gain'])
            self.assertEqual(row['fixed_mm'],.05)
        row = score.window(x,active,32)
        self.assertTrue(row['overrun'])
        self.assertFalse(row['trend'] or row['fixed'])
        self.assertIsNone(row['trend_mm'])

    def test_two_frames_for_fixed_three_for_trend(self):
        import phase4_noise_score as score
        x = self.example()
        x['observations'][0]['ok'] = False
        self.assertEqual(score.eligibility(x),(True,False))
        self.assertTrue(score.window(x,score.eligibility(x),31)['loss'])
        x['observations'][0]['ok'] = True
        x['proposal']['jump_mm'] = .05
        self.assertEqual(score.eligibility(x),(True,False))
        x['proposal']['jump_mm'] = .01
        x['proposal']['offset_mm'] = [.05,0.,0.]
        self.assertEqual(score.eligibility(x),(True,False))
        x['jump_mm'] = .05
        self.assertEqual(score.eligibility(x),(False,False))

    def test_unbound_history_or_impossible_trace(self):
        import phase4_noise_score as score
        for field,value in [('fixed_mm',.1),('trend_mm',float('nan')),('drift_mm',-.001)]:
            x = self.example()
            x[field][-1] = value
            with self.assertRaises(ValueError):
                score.eligibility(x)
        for field in ('images','stamps'):
            x = self.example()
            x['proposal'][field].reverse()
            with self.assertRaises(ValueError):
                score.eligibility(x)

    def test_solve_times_do_not_substitute_for_a_host_measurement(self):
        import phase4_noise_score as score
        x = score.clocks([100_000_000,100_000_001,200_000_000,200_000_001])
        self.assertEqual((x['within_100'],x['within_200']),(1,3))
        with self.assertRaises(ValueError):
            score.clocks([1,0])


if __name__ == '__main__':
    unittest.main()
