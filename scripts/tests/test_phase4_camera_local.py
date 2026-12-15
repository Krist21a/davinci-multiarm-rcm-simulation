"""Exercise full-frame transfer semantics without loading a simulator or a camera library."""
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_camera_local as bench
from run_phase4_camera_local import local,read,sha


class Transfer(unittest.TestCase):
    def test_requires_new_response_and_returns_private_bytes(self):
        with patch.object(local,'SIZES',((4,3),)):
            page = local.Buffer(4,3)
        try:
            key,nonce = page.request()
            with self.assertRaises(ValueError):
                page.request()
            data = page.mapping.buf
            self.assertEqual(bytes(data[:64]),(key+nonce).encode())
            data[64:] = bytes(range(84))
            data[:64] = (nonce+key).encode()
            rgb,z = page.receive()
            self.assertEqual((rgb,z),(bytes(range(36)),bytes(range(36,84))))
            data[64:] = b'x'*84
            self.assertEqual(rgb,bytes(range(36)))
            with self.assertRaises(ValueError):
                page.receive()
            page.request()
            data[:64] = (nonce+key).encode()
            with self.assertRaises(ValueError):
                page.receive()
        finally:
            page.close()

    def test_wrong_stamp_or_number_latches_failure(self):
        for response in [(2.,1),(1.,2),(1.,1)]:
            sim = SimpleNamespace(callScriptFunction=lambda *args:response)
            camera = local.Camera(sim,8)
            with patch.object(local,'SIZES',((3,2),)):
                try:
                    with self.assertRaises(ValueError):
                        camera.fetch(3,1.,3,2)
                    self.assertTrue(camera.failed)
                    with self.assertRaises(ValueError):
                        camera.fetch(3,1.,3,2)
                    self.assertEqual(camera.sequence,1)
                finally:
                    camera.close()
                self.assertFalse(camera.buffers)
        with self.assertRaises(ValueError):
            local.Buffer(1440,1920)

    def test_interrupted_render_restores_original_setting(self):
        class Sim:
            value = False
            def getSimulationTime(self):
                return 1.
            def getBoolProperty(self,s,key):
                return self.value
            def setBoolProperty(self,s,key,value):
                self.value = value
            def setObjectPosition(self,*args):
                pass
            def step(self):
                pass
        sim = Sim()
        def fault(*args):
            sim.value = True
            raise RuntimeError('render')
        with patch.object(bench,'sample',fault), self.assertRaisesRegex(RuntimeError,'render'):
            bench.pair(sim,{},1,2,'work',0)
        self.assertFalse(sim.value)


class RenderComparison(unittest.TestCase):
    def data(self):
        rows = []
        for i in range(20):
            idx = i//2
            modes = bench.MODES if idx%2 == 0 else bench.MODES[::-1]
            group = {}
            for n,mode in enumerate(modes):
                def hashes(kind):
                    return dict.fromkeys(bench.METHODS,sha256(f'{i}-{kind}'.encode()).hexdigest())
                ns = dict(render=500 if mode == 'omit' else 600,loopback=700,mapped=400)
                group[mode] = dict(mode=mode,order=bench.order(idx,n),ns=ns,
                                   serial=dict.fromkeys(bench.METHODS,2*i+n+1),
                                   native=hashes('native'),noisy=hashes('noisy'))
            rows.append(dict(role=['work','review'][i%2],index=idx,seed=4149580+i,initial=False,
                             depth_range_m=.165,stamp=.05*(i+1),measurements=group))
        return rows

    def test_order_and_separate_gates(self):
        data = self.data()
        result = bench.summarize(data)
        self.assertTrue(result['passed'])
        self.assertEqual((result['positions'],result['renders'],result['transfers']),(20,40,80))
        for mode in bench.MODES:
            for offset in (0,1):
                first = [r['measurements'][mode]['order'][0] for r in data[offset::2]]
                self.assertEqual(first.count('mapped'),5)
        for i,row in enumerate(data[0:6:2]):
            row['measurements']['omit']['ns']['render'] = 600
            report = bench.summarize(data)
            self.assertEqual(report['passed'],i < 2)
            self.assertTrue(report['roles']['work']['combined']['passed'])
        data = self.data()
        for i,row in enumerate(data[1:11:2]):
            row['measurements']['statistics']['ns']['mapped'] = 700
            self.assertEqual(bench.summarize(data)['passed'],i < 4)

    def test_stale_pixels_clock_or_sequence_rejected(self):
        for field in ['native','noisy','stamp','serial','ns','order','missing']:
            data = self.data()
            m = data[2]['measurements']['omit']
            if field == 'stamp':
                data[2]['stamp'] = data[1]['stamp']
            elif field == 'missing':
                data.pop()
            elif field == 'order':
                m['order'] = m['order'][::-1]
            else:
                m[field]['mapped'] = 0 if field in ('ns','serial') else 'f'*64
            with self.subTest(field=field), self.assertRaises(ValueError):
                bench.summarize(data)


class Receipts(unittest.TestCase):
    def test_paired_static_renders_and_build_binding(self):
        folder = bench.HOME
        summary = read(folder/'summary.json')
        start = read(folder/'start.json')
        build = read(folder/'build/summary.json')
        settings = read(folder/'build/start.json')
        pairs = read(folder/'pairs.json')
        self.assertEqual(sha(folder/'summary.json'),'9a7903ecb06b0dcc34c7abbc26e58367d127d62082d77c16ed330fa85567ddee')
        self.assertEqual(sha(folder/'pairs.json'),summary['pairs'])
        self.assertEqual(sha(folder/'start.json'),summary['start'])
        self.assertEqual(sha(folder/'build/summary.json'),start['build'])
        self.assertEqual(sha(folder/'build/start.json'),build['start'])
        self.assertEqual(start['build'],bench.BINARY)
        self.assertEqual(build['binary'],start['module'])
        self.assertEqual(settings['protocol'],sha(bench.SPEC))
        self.assertEqual(settings['sources'],bench.build.sources())
        self.assertEqual(start['protocol'],read(bench.SPEC))
        for path,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        for case,(w,h) in zip(build['cases'],local.SIZES,strict=True):
            self.assertEqual(case,dict(width=w,height=h,bytes=7*w*h,exact=True,rejected=4))
        self.assertTrue(summary['instance']['exited'] and summary['instance']['ports_free'])
        self.assertTrue(summary['camera_only'])
        for k in ('real_time_claim','online_control','qualification'):
            self.assertFalse(summary[k])
        for key,value in bench.summarize(pairs).items():
            self.assertEqual(summary[key],value,key)

    def test_timing_counts_are_for_sensor_only(self):
        report = read(bench.HOME/'summary.json')
        self.assertTrue(report['passed'])
        for name,n in (('work',9),('review',10)):
            stats = report['roles'][name]
            self.assertEqual(stats['render']['faster'],n)
            self.assertEqual(stats['transfer']['faster'],20)
            self.assertEqual(stats['combined']['faster'],10)
            self.assertEqual(stats['combined']['after']['within_100ms'],10)
            self.assertFalse(report['real_time_claim'])
        first = report['roles']['work']['combined']['before']
        self.assertGreater(first['first_ms'],700.)
        self.assertEqual(first['first_ms'],first['maximum_ms'])


if __name__ == '__main__':
    unittest.main()
