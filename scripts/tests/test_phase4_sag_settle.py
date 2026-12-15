"""Check stationary sampling and preserve the exact original sensor stream."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','tests')]
import run_phase4_sag_settle as live
from run_phase4_sag_settle import camera, read, sha
from test_phase4_work_exposure import Sim


class Acquisition(unittest.TestCase):
    def test_registered_hold(self):
        cfg = read(live.SPEC)
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(cfg['previous'],sha(live.prior.HOME/'audit/summary.json'))
        self.assertEqual(cfg['hold_ticks'],[38,144,160])
        self.assertEqual(cfg['approach_ticks']+cfg['latency_ticks'],cfg['follow_ticks'])
        self.assertEqual(cfg['hold_ticks'][-1]+cfg['follow_ticks'],191)
        self.assertEqual(len(live.sweep(0,1000))+len(live.sweep(1000,0)),160)

    def test_noise_and_packets_identical_across_complete_sequence(self):
        for seed in (4149550,4149551):
            left,right = [np.random.default_rng(seed) for _ in range(2)]
            sim = Sim()
            with patch.dict(camera.packet.VIEWS,work=(40,30,36)):
                for i in range(9):
                    clock = live.OverlappedClock(sim)
                    stamp,arrays = clock.acquire(1,left)
                    ts,other = camera.packet.acquire(Sim(),1,'work',right)
                    self.assertEqual((stamp,sim.size,sim.angle,sim.rendered),(ts,[4,3],.5,i+1))
                    for a,b in zip(arrays,other,strict=True):
                        np.testing.assert_array_equal(a,b,strict=True)
                    self.assertEqual(left.bit_generator.state,right.bit_generator.state)

    def test_noise_cannot_be_reused_or_redirected(self):
        with patch.dict(camera.packet.VIEWS,work=(40,30,36)), ThreadPoolExecutor(max_workers=1) as pool:
            draw = live.NoiseDraw(pool,np.random.default_rng(91))
            with self.assertRaises(ValueError):
                draw.standard_normal((40,30),np.float32)
            with self.assertRaises(ValueError):
                draw.standard_normal((30,40),np.float64)
            draw.standard_normal((30,40),np.float32)
            with self.assertRaises(ValueError):
                draw.standard_normal((30,40),np.float32)

    def test_failed_sensor_keeps_lens_and_waits_for_worker(self):
        sim = Sim()
        original = camera.packet.sensor_arrays
        rng = np.random.default_rng(912)
        ref = np.random.default_rng(912)
        ref.standard_normal((30,40),dtype=np.float32)
        with patch.dict(camera.packet.VIEWS,work=(40,30,36)), patch.object(
                sim,'getVisionSensorImg',side_effect=RuntimeError('failed transfer')):
            with self.assertRaisesRegex(RuntimeError,'failed transfer'):
                live.OverlappedClock(sim).acquire(1,rng)
        self.assertEqual((sim.size,sim.angle),([4,3],.5))
        self.assertIs(camera.packet.sensor_arrays,original)
        self.assertEqual(rng.bit_generator.state,ref.bit_generator.state)


if __name__ == '__main__':
    unittest.main()
